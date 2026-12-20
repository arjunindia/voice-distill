"""ASR helpers (faster-whisper or Cohere Transcribe 2) — lazy imports, GPU on Kaggle."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ASRResult:
    text: str
    language: str | None
    avg_logprob: float | None
    words: list[dict[str, Any]] = field(default_factory=list)


def word_timing_stats(words: list[dict[str, Any]] | None, pause_min_s: float = 0.15) -> dict[str, Any] | None:
    """Pause / rate statistics from word timestamps.

    ``words`` is a list of ``{"text", "start", "end"}`` (seconds). Gaps between
    consecutive words of at least ``pause_min_s`` count as pauses.
    """
    if not words:
        return None
    starts = [float(w["start"]) for w in words if w.get("start") is not None]
    ends = [float(w["end"]) for w in words if w.get("end") is not None]
    if len(starts) < 2 or len(ends) < 2:
        return None
    span = max(ends) - min(starts)
    if span <= 0:
        return None
    speech = sum(max(0.0, float(w["end"]) - float(w["start"])) for w in words)
    pauses = [max(0.0, s2 - e1) for e1, s2 in zip(ends[:-1], starts[1:])]
    pauses = [p for p in pauses if p >= pause_min_s]
    return {
        "n_words": len(words),
        "span_s": round(span, 3),
        "speech_s": round(speech, 3),
        "speech_ratio": round(min(speech / span, 1.0), 4),
        "pause_count": len(pauses),
        "pause_total_s": round(sum(pauses), 3),
        "pause_mean_s": round(sum(pauses) / len(pauses), 3) if pauses else 0.0,
        "pause_max_s": round(max(pauses), 3) if pauses else 0.0,
        "wps": round(len(words) / span, 3),
    }


def _ct2_device(device: str) -> tuple[str, int]:
    """CTranslate2 wants ``device='cuda'`` plus ``device_index``, not ``'cuda:0'``."""
    d = (device or "cpu").strip().lower()
    if d.startswith("cuda"):
        parts = d.split(":")
        idx = int(parts[1]) if len(parts) > 1 and parts[1] else 0
        return "cuda", idx
    return "cpu", 0


class WhisperASR:
    def __init__(self, model_name: str = "large-v3-turbo", device: str = "cuda",
                 compute_type: str = "float16", language: str = "en", beam_size: int = 5,
                 word_timestamps: bool = True):
        from faster_whisper import WhisperModel

        self.language = language
        self.beam_size = int(beam_size)
        self.word_timestamps = bool(word_timestamps)
        ct_device, ct_index = _ct2_device(device)
        self.model = WhisperModel(model_name, device=ct_device, device_index=ct_index,
                                  compute_type=compute_type)

    def transcribe(self, path: str) -> ASRResult:
        segments, info = self.model.transcribe(
            path,
            language=self.language,
            beam_size=self.beam_size,
            best_of=self.beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
            word_timestamps=self.word_timestamps,
        )
        parts = []
        logprobs = []
        words: list[dict[str, Any]] = []
        for seg in segments:
            parts.append(seg.text.strip())
            if getattr(seg, "avg_logprob", None) is not None:
                logprobs.append(float(seg.avg_logprob))
            for w in getattr(seg, "words", None) or []:
                words.append({
                    "text": w.word,
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "prob": round(float(w.probability), 3) if getattr(w, "probability", None) is not None else None,
                })
        text = " ".join(p for p in parts if p).strip()
        lp = sum(logprobs) / len(logprobs) if logprobs else None
        return ASRResult(text=text, language=getattr(info, "language", None), avg_logprob=lp, words=words)


class CohereASR:
    """Cohere Transcribe 2 (Apache-2.0) via transformers >= 5.27.

    Gives higher accuracy than large-v3-turbo plus native 10 ms word timestamps
    from the same encoder pass. ``nano`` (450M, ~1 GB) is the T4/disk-friendly
    default; ``CohereLabs/cohere-transcribe-2.0`` (2B, ~4.3 GB) is more accurate.
    """

    def __init__(self, model_id: str = "CohereLabs/cohere-transcribe-2.0-nano",
                 device: str = "cuda:0", language: str = "en", num_beams: int | None = None):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.torch = torch
        self.language = language
        self.num_beams = num_beams
        self.processor = AutoProcessor.from_pretrained(model_id)
        kwargs: dict[str, Any] = {"device_map": device}
        if device == "cpu":
            kwargs = {"device_map": "cpu", "dtype": torch.float32}
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, **kwargs)
        self.model.eval()

    def transcribe(self, path: str) -> ASRResult:
        torch = self.torch
        inputs = self.processor.apply_transcription_request(path, language=self.language)
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        gen_kwargs: dict[str, Any] = {"return_alignment_logits": True}
        if self.num_beams:
            gen_kwargs["num_beams"] = int(self.num_beams)
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        chunk_index = inputs.get("audio_chunk_index")
        transcripts = self.processor.decode(
            outputs.sequences, skip_special_tokens=True, audio_chunk_index=chunk_index
        )
        text = transcripts[0] if transcripts else ""
        words: list[dict[str, Any]] = []
        try:
            aligned = self.processor.align_word_timestamps(
                transcripts,
                outputs.alignment_logits,
                inputs["attention_mask"],
                language=self.language,
                audio_chunk_index=chunk_index,
            )
            first = aligned[0] if isinstance(aligned, list) else aligned
            for c in first.get("chunks", []):
                t = c.get("timestamp") or (None, None)
                words.append({"text": c.get("text", ""), "start": round(float(t[0]), 3), "end": round(float(t[1]), 3)})
        except Exception:  # timestamps are best-effort; keep the transcript
            words = []
        return ASRResult(text=text, language=self.language, avg_logprob=None, words=words)
