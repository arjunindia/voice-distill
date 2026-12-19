#!/usr/bin/env python3
"""Score generated clips: ASR WER + word timestamps, speaker similarity, UTMOS, F0/energy.

Run on the GPU machine after generation. Reads a manifest, the generation
status sidecars (``out/status/<teacher>/<id>.json``) and raw audio, then writes
one score sidecar per clip to ``out/scores/<clip_id>.json`` (resumable) plus a
compact contour file ``out/contours/<clip_id>.npz`` (F0/energy over time).

  python scripts/score_clips.py --manifest manifests/voxcpm2_v1.jsonl --out out

Heavy models are lazy and optional:
  ASR       --asr-backend whisper: faster-whisper large-v3-turbo (pip install faster-whisper)
            --asr-backend cohere:  Cohere Transcribe 2 (transformers>=5.27, Apache-2.0)
  speaker   ECAPA-TDNN via SpeechBrain       (pip install speechbrain)
  F0        librosa YIN                      (pip install librosa)
  UTMOS     optional --utmos (torch.hub tarepan/SpeechMOS)

Word timestamps (10 ms with Cohere, DTW-based with Whisper) are stored in the
score sidecar together with pause/rate statistics. Contours are float16 arrays
at ~100 fps for F0 and 50 fps for energy (a few KB per clip), so they are cheap
enough for Kaggle's 20 GB working disk; disable with --no-contours.

For a CPU-only smoke test without any model downloads use:
  --skip-asr --skip-spk --skip-f0
Scores produced that way lack ASR/similarity; export_corpus.py will reject
them unless --allow-missing-metrics is passed (debug only).
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vdlib.audio import (  # noqa: E402
    energy_contour,
    energy_stats,
    f0_contour,
    f0_stats,
    fade,
    load_audio,
    resample,
    save_npz_atomic,
    signal_stats,
    trim_silence,
)
from vdlib.asr import word_timing_stats  # noqa: E402
from vdlib.common import (  # noqa: E402
    PROJECT_ROOT,
    ReferenceBook,
    load_config,
    read_json_optional,
    read_jsonl,
    shard_select,
    write_json_atomic,
)
from vdlib.spk import EcapaEncoder, centroid, cosine  # noqa: E402
from vdlib.textnorm import wer as wer_score  # noqa: E402

CANON_SR = 44100
SPK_SR = 16000


def _build_target_embeddings(refbook: ReferenceBook, encoder: EcapaEncoder) -> tuple[np.ndarray, np.ndarray]:
    clips = refbook.index.get("clips", [])
    if not clips:
        raise SystemExit("reference index has no clips; run scripts/prepare_reference.py first")
    embs: list[np.ndarray] = []
    for c in clips:
        wav, _ = load_audio(str(refbook.get(c["clip_id"])["path"]), sr=SPK_SR)
        embs.append(encoder.embed_waveform(wav))
    primary_wav, _ = load_audio(str(refbook.get("primary")["path"]), sr=SPK_SR)
    primary_emb = encoder.embed_waveform(primary_wav)
    return centroid(embs), primary_emb


class UtmosScorer:
    """Optional UTMOS strong (torch.hub tarepan/SpeechMOS). Never fatal."""

    def __init__(self, device: str):
        self.available = False
        self.error: str | None = None
        self.torch = None
        self.model = None
        try:
            import torch

            model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
            self.device = torch.device(device)
            self.model = model.to(self.device).eval()
            self.torch = torch
            self.available = True
        except Exception as e:  # noqa: BLE001 - optional metric
            self.error = f"{type(e).__name__}: {e}"

    def score(self, wav16k: np.ndarray) -> float:
        assert self.model is not None and self.torch is not None
        torch = self.torch
        with torch.inference_mode():
            t = torch.from_numpy(np.asarray(wav16k, dtype=np.float32)).unsqueeze(0).to(self.device)
            out = self.model(t, SPK_SR)
        return round(float(np.asarray(out.detach().float().cpu()).reshape(-1)[0]), 4)


def _score_audio(
    row: dict[str, Any],
    raw_path: Path,
    *,
    asr: Any,
    encoder: EcapaEncoder | None,
    target_centroid: np.ndarray | None,
    primary_emb: np.ndarray | None,
    utmos: UtmosScorer | None,
    f0_enabled: bool,
    asr_model: str,
    asr_backend: str,
    contour_path: Path | None,
    contour_rel: str | None,
    trim_threshold_dbfs: float,
    trim_pad_ms: float,
    fade_ms: float,
) -> dict[str, Any]:
    """Pure(ish) scoring of one raw clip; heavy models are passed in."""
    x, native_sr = load_audio(str(raw_path), sr=None)
    if x.size == 0:
        raise RuntimeError("decoded audio is empty")
    raw_signal = signal_stats(x, native_sr, silence_dbfs=trim_threshold_dbfs)
    x44 = resample(x, native_sr, CANON_SR) if native_sr != CANON_SR else x
    xt = trim_silence(x44, CANON_SR, threshold_dbfs=trim_threshold_dbfs, pad_ms=trim_pad_ms)
    xt = fade(xt, CANON_SR, ms=fade_ms).astype(np.float32, copy=False)
    sig = signal_stats(xt, CANON_SR, silence_dbfs=trim_threshold_dbfs)
    energy = energy_stats(xt, CANON_SR, silence_dbfs=trim_threshold_dbfs)
    f0 = f0_stats(xt, CANON_SR, silence_dbfs=trim_threshold_dbfs) if f0_enabled else None

    asr_block: dict[str, Any] | None = None
    if asr is not None:
        res = asr.transcribe(str(raw_path))
        w, errors, n_ref = wer_score(str(row["text"]), res.text)
        asr_block = {
            "text": res.text,
            "wer": round(float(w), 4),
            "errors": int(errors),
            "n_ref_words": int(n_ref),
            "avg_logprob": None if res.avg_logprob is None else round(float(res.avg_logprob), 4),
            "model": asr_model,
            "backend": asr_backend,
            "words": res.words,
            "timing": word_timing_stats(res.words),
        }

    need_wav16 = encoder is not None or (utmos is not None and utmos.available)
    wav16 = resample(xt, CANON_SR, SPK_SR).astype(np.float32, copy=False) if need_wav16 else None

    sim_block: dict[str, Any] | None = None
    if encoder is not None and wav16 is not None:
        assert target_centroid is not None and primary_emb is not None
        emb = encoder.embed_waveform(wav16)
        sim_block = {
            "centroid": round(cosine(emb, target_centroid), 4),
            "primary": round(cosine(emb, primary_emb), 4),
            "encoder": "speechbrain/spkrec-ecapa-voxceleb",
        }

    utmos_val: float | None = None
    utmos_err: str | None = None
    if utmos is not None and utmos.available and wav16 is not None:
        try:
            utmos_val = utmos.score(wav16)
        except Exception as e:  # noqa: BLE001
            utmos_err = f"{type(e).__name__}: {e}"

    # Compact frame-level contours for later prosody analysis (Kaggle-disk friendly).
    if contour_path is not None:
        arrays: dict[str, np.ndarray] = dict(energy_contour(xt, CANON_SR))
        f0c = f0_contour(xt, CANON_SR, silence_dbfs=trim_threshold_dbfs) if f0_enabled else None
        if f0c is not None:
            arrays.update(f0c)
        save_npz_atomic(contour_path, **arrays)

    return {
        "native_sr": int(native_sr),
        "signal": sig,
        "raw_signal": raw_signal,
        "asr": asr_block,
        "similarity": sim_block,
        "f0": f0,
        "energy": energy,
        "utmos": utmos_val,
        "utmos_error": utmos_err,
        "contours": contour_rel,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="teacher manifest (voxcpm2_v1.jsonl or echo_v1.jsonl)")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "out"))
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "corpus_v1.yaml"))
    ap.add_argument("--device", default="cuda", help="ASR/ECAPA device, e.g. cuda, cuda:0, cpu")
    ap.add_argument("--asr-backend", default="whisper", choices=["whisper", "cohere", "none"],
                    help="whisper (faster-whisper) | cohere (Cohere Transcribe 2) | none")
    ap.add_argument("--asr-model", default=None,
                    help="ASR model id (default: large-v3-turbo for whisper, "
                         "CohereLabs/cohere-transcribe-2.0-nano for cohere)")
    ap.add_argument("--compute-type", default="float16", help="faster-whisper compute type (float16 | int8_float16 | float32)")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--ecapa-source", default="speechbrain/spkrec-ecapa-voxceleb")
    ap.add_argument("--skip-asr", action="store_true", help="alias for --asr-backend none")
    ap.add_argument("--skip-spk", action="store_true", help="do not run speaker similarity (debug / no speechbrain)")
    ap.add_argument("--skip-f0", action="store_true", help="do not run F0 statistics (debug / no librosa)")
    ap.add_argument("--no-contours", action="store_true",
                    help="do not write out/contours/<clip_id>.npz (F0/energy tracks)")
    ap.add_argument("--utmos", action="store_true", help="also compute UTMOS via torch.hub (downloads a model; optional)")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="max clips scored in this run")
    ap.add_argument("--overwrite", action="store_true", help="rescore clips that already have a score sidecar")
    ap.add_argument("--retry-failed", action="store_true", help="retry clips whose previous scoring failed")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    filt = cfg.get("filter", {}) or {}
    threshold = float(filt.get("trim_threshold_dbfs", -45.0))
    pad_ms = float(filt.get("trim_pad_ms", 50.0))
    fade_ms = float(filt.get("fade_ms", 10.0))

    rows = read_jsonl(args.manifest)
    if not rows:
        raise SystemExit(f"manifest is empty: {args.manifest}")
    out_dir = Path(args.out)
    scores_dir = out_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    selected = shard_select(rows, args.shard_index, args.num_shards)
    pending: list[tuple[dict[str, Any], Path, str]] = []
    skipped_ok = skipped_failed = waiting = 0
    for row in selected:
        cid = row["clip_id"]
        teacher = row["teacher"]
        gen = read_json_optional(out_dir / "status" / teacher / f"{cid}.json")
        raw_rel = (gen or {}).get("raw_path") or f"raw/{teacher}/{cid}.flac"
        raw_path = out_dir / raw_rel
        if not gen or gen.get("status") != "ok" or not raw_path.exists():
            waiting += 1
            continue
        sc = None if args.overwrite else read_json_optional(scores_dir / f"{cid}.json")
        if sc and not args.overwrite:
            if sc.get("status") == "ok":
                skipped_ok += 1
                continue
            if sc.get("status") == "failed" and not args.retry_failed:
                skipped_failed += 1
                continue
        pending.append((row, raw_path, raw_rel))
    if args.limit is not None:
        pending = pending[: max(0, int(args.limit))]

    print(
        f"[score] manifest={Path(args.manifest).name} shard={args.shard_index}/{args.num_shards} "
        f"selected={len(selected)} pending={len(pending)} waiting_for_generation={waiting} "
        f"skipped_ok={skipped_ok} skipped_failed={skipped_failed}",
        flush=True,
    )
    if args.dry_run or not pending:
        return

    # --- load heavy models once (fail fast if explicitly requested and unavailable) ---
    device = args.device if (args.device == "cpu" or ":" in args.device) else f"{args.device}:0"
    asr = None
    asr_backend = "none" if args.skip_asr else args.asr_backend
    asr_model = args.asr_model or (
        "large-v3-turbo" if asr_backend == "whisper"
        else "CohereLabs/cohere-transcribe-2.0-nano" if asr_backend == "cohere" else ""
    )
    if asr_backend == "whisper":
        try:
            from vdlib.asr import WhisperASR

            print(f"[score] loading ASR {asr_model} ({args.compute_type}) on {args.device}...", flush=True)
            asr = WhisperASR(asr_model, device=args.device, compute_type=args.compute_type,
                             language="en", beam_size=args.beam_size, word_timestamps=True)
        except Exception as e:  # pragma: no cover - GPU-only path
            raise SystemExit(
                f"failed to load faster-whisper ASR ({type(e).__name__}: {e}). Install faster-whisper or pass --skip-asr."
            ) from e
    elif asr_backend == "cohere":
        try:
            from vdlib.asr import CohereASR

            print(f"[score] loading ASR {asr_model} on {device}...", flush=True)
            asr = CohereASR(asr_model, device=device, language="en",
                            num_beams=args.beam_size if args.beam_size > 1 else None)
        except Exception as e:  # pragma: no cover - GPU-only path
            raise SystemExit(
                f"failed to load Cohere Transcribe 2 ({type(e).__name__}: {e}). "
                "Install transformers>=5.27 (Python 3.11+), or pass --asr-backend whisper / --skip-asr."
            ) from e

    encoder = None
    target_centroid = primary_emb = None
    if not args.skip_spk:
        try:
            from vdlib.spk import EcapaEncoder

            print(f"[score] loading ECAPA speaker encoder on {device}...", flush=True)
            encoder = EcapaEncoder(device=device, source=args.ecapa_source)
            refbook = ReferenceBook(PROJECT_ROOT, cfg.get("reference_dir", "reference"))
            target_centroid, primary_emb = _build_target_embeddings(refbook, encoder)
        except SystemExit:
            raise
        except Exception as e:  # pragma: no cover - GPU-only path
            raise SystemExit(
                f"failed to load ECAPA speaker encoder ({type(e).__name__}: {e}). "
                "Install speechbrain or pass --skip-spk."
            ) from e
        print(f"[score] target embeddings built from {len(refbook.index.get('clips', []))} reference clip(s)", flush=True)

    f0_enabled = not args.skip_f0
    if f0_enabled:
        try:
            import librosa  # noqa: F401
        except Exception as e:  # noqa: BLE001
            print(f"[score] WARNING: librosa unavailable ({type(e).__name__}: {e}); skipping F0 stats", flush=True)
            f0_enabled = False

    utmos = None
    if args.utmos:
        utmos = UtmosScorer(args.device)
        if utmos.available:
            print("[score] UTMOS strong loaded", flush=True)
        else:
            print(f"[score] WARNING: UTMOS unavailable ({utmos.error}); continuing without it", flush=True)

    t_start = time.time()
    n_ok = n_fail = 0
    for i, (row, raw_path, raw_rel) in enumerate(pending, 1):
        cid = row["clip_id"]
        t0 = time.time()
        score_path = scores_dir / f"{cid}.json"
        contour_rel = None if args.no_contours else f"contours/{cid}.npz"
        contour_path = out_dir / contour_rel if contour_rel else None
        try:
            res = _score_audio(
                row, raw_path, asr=asr, encoder=encoder, target_centroid=target_centroid,
                primary_emb=primary_emb, utmos=utmos, f0_enabled=f0_enabled, asr_model=asr_model,
                asr_backend=asr_backend, contour_path=contour_path, contour_rel=contour_rel,
                trim_threshold_dbfs=threshold, trim_pad_ms=pad_ms, fade_ms=fade_ms,
            )
            rec: dict[str, Any] = {
                "clip_id": cid,
                "teacher": row.get("teacher"),
                "status": "ok",
                "raw_path": raw_rel,
                "scoring": {
                    "trim_threshold_dbfs": threshold,
                    "trim_pad_ms": pad_ms,
                    "fade_ms": fade_ms,
                    "asr": None if asr is None else asr_model,
                    "asr_backend": asr_backend,
                    "speaker": None if encoder is None else args.ecapa_source,
                    "f0": "librosa.yin" if f0_enabled else None,
                    "contours": bool(contour_path is not None),
                    "utmos": bool(utmos is not None and utmos.available),
                },
                "scored_at": int(time.time()),
                "elapsed_s": round(time.time() - t0, 3),
            }
            rec.update(res)
            write_json_atomic(score_path, rec)
            n_ok += 1
            tag = f"dur={res['signal']['duration_s']}s"
            if res.get("asr"):
                tag += f" wer={res['asr']['wer']}"
            if res.get("similarity"):
                tag += f" sim={res['similarity']['centroid']}"
            if i == 1 or i % 10 == 0 or i == len(pending):
                elapsed = time.time() - t_start
                eta = (len(pending) - i) * elapsed / max(i, 1)
                print(f"[score] {i}/{len(pending)} ok={n_ok} fail={n_fail} elapsed={elapsed:.0f}s eta={eta:.0f}s {cid} {tag}", flush=True)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001 - one bad clip must not kill the batch
            n_fail += 1
            rec = {
                "clip_id": cid,
                "teacher": row.get("teacher"),
                "status": "failed",
                "raw_path": raw_rel,
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(limit=6),
                "scored_at": int(time.time()),
                "elapsed_s": round(time.time() - t0, 3),
            }
            write_json_atomic(score_path, rec)
            print(f"[score] FAIL {cid}: {rec['error']}", flush=True)

    print(
        f"[score] done: ok={n_ok} failed={n_fail} skipped_ok={skipped_ok} skipped_failed={skipped_failed} "
        f"waiting_for_generation={waiting} elapsed={time.time() - t_start:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
