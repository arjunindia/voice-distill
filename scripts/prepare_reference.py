#!/usr/bin/env python3
"""Clean the target-voice reference clips and build the cloning reference pack.

Input
  reference/raw/            audio files (*.wav, *.flac, *.mp3, *.ogg, *.aiff)
                            optional transcript next to a clip: <same stem>.txt

Output (default reference/processed/)
  clips/<clip_id>.flac      44.1 kHz mono 16-bit FLAC, silence-trimmed, faded, peak-normalised
  voicepack.flac            concatenation of clips (primary first), used by Echo-TTS
  index.json                clip metadata, primary clip, voicepack info (read by ReferenceBook)

No GPU / model download is needed; only numpy, soundfile, scipy, PyYAML.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vdlib.audio import (  # noqa: E402
    fade,
    load_audio,
    normalize_peak,
    resample,
    save_flac_atomic,
    signal_stats,
    trim_silence,
)
from vdlib.common import PROJECT_ROOT, load_config, rel_or_abs, write_json_atomic  # noqa: E402

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".aif"}
TARGET_SR = 44100


def _clip_id(stem: str) -> str:
    cid = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._").lower()
    return cid or "clip"


def _read_transcript(raw_dir: Path, audio_path: Path) -> str | None:
    txt = raw_dir / f"{audio_path.stem}.txt"
    if not txt.exists():
        return None
    text = txt.read_text(encoding="utf-8-sig").strip()
    text = re.sub(r"\s+", " ", text)
    return text or None


def _select_primary(clips: list[dict[str, Any]], requested: str | None) -> tuple[dict[str, Any], str]:
    by_id = {c["clip_id"]: c for c in clips}
    if requested is not None:
        want = _clip_id(requested)
        if want not in by_id:
            raise SystemExit(
                f"--primary '{requested}' does not match a processed clip; available: {', '.join(sorted(by_id))}"
            )
        return by_id[want], "explicit"
    # Prefer clips with a transcript (enables VoxCPM2 ultimate cloning);
    # among them, prefer 8-20 s and then duration closest to 10 s (log scale).
    with_txt = [c for c in clips if c.get("transcript")]
    pool = with_txt or list(clips)

    def key(c: dict[str, Any]) -> tuple[int, float, float, str]:
        d = float(c["duration_s"])
        in_band = 8.0 <= d <= 20.0
        distance = abs(math.log(max(d, 0.1) / 10.0))
        return (0 if in_band else 1, distance, -d, c["clip_id"])

    return min(pool, key=key), "auto"


def build_reference(
    raw_dir: Path,
    out_dir: Path,
    *,
    root: Path = PROJECT_ROOT,
    primary: str | None = None,
    voicepack_s: float = 60.0,
    normalize: bool = True,
    trim_threshold_dbfs: float = -45.0,
    trim_pad_ms: float = 50.0,
    fade_ms: float = 10.0,
    normalize_dbfs: float = -1.0,
) -> dict[str, Any]:
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    if not raw_dir.is_dir():
        raise SystemExit(f"raw reference directory not found: {raw_dir}")
    audio_files = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if not audio_files:
        raise SystemExit(
            f"no audio files in {raw_dir}. Put the target-voice clips there "
            f"(supported: {', '.join(sorted(AUDIO_EXTS))}) and rerun."
        )

    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    clips: list[dict[str, Any]] = []
    used_ids: dict[str, str] = {}
    for path in audio_files:
        cid = _clip_id(path.stem)
        if cid in used_ids:
            raise SystemExit(
                f"clip id collision: '{path.name}' and '{used_ids[cid]}' both map to '{cid}'. Rename one."
            )
        used_ids[cid] = path.name
        try:
            x, native_sr = load_audio(str(path), sr=None)
        except Exception as e:  # soundfile / libsndfile error
            raise SystemExit(
                f"{path.name}: cannot decode audio ({type(e).__name__}: {e}). "
                "Convert it to WAV/FLAC (mono, >=16 kHz) and rerun."
            ) from e
        if x.size == 0:
            raise SystemExit(f"{path.name}: decoded to zero samples")
        raw_stats = signal_stats(x, native_sr, silence_dbfs=trim_threshold_dbfs)
        x44 = resample(x, native_sr, TARGET_SR) if native_sr != TARGET_SR else x
        x44 = trim_silence(x44, TARGET_SR, threshold_dbfs=trim_threshold_dbfs, pad_ms=trim_pad_ms)
        x44 = fade(x44, TARGET_SR, ms=fade_ms)
        if normalize:
            x44 = normalize_peak(x44, normalize_dbfs)
        x44 = x44.astype(np.float32, copy=False)
        if x44.size < int(TARGET_SR * 0.3):
            raise SystemExit(
                f"{path.name}: only {x44.size / TARGET_SR:.2f} s of audio after silence trimming; "
                "need at least 0.3 s of speech"
            )
        out_path = clips_dir / f"{cid}.flac"
        save_flac_atomic(out_path, x44, TARGET_SR, subtype="PCM_16")
        proc_stats = signal_stats(x44, TARGET_SR, silence_dbfs=trim_threshold_dbfs)
        transcript = _read_transcript(raw_dir, path)
        clips.append({
            "clip_id": cid,
            "path": rel_or_abs(out_path, root),
            "duration_s": proc_stats["duration_s"],
            "transcript": transcript,
            "transcript_source": f"{path.stem}.txt" if transcript else None,
            "raw_file": path.name,
            "raw_sample_rate": int(native_sr),
            "raw_duration_s": raw_stats["duration_s"],
            "raw_silence_ratio": raw_stats["silence_ratio"],
            "rms_dbfs": proc_stats["rms_dbfs"],
            "peak_dbfs": proc_stats["peak_dbfs"],
            "silence_ratio": proc_stats["silence_ratio"],
            "normalized_peak_dbfs": normalize_dbfs if normalize else None,
            "trim_threshold_dbfs": trim_threshold_dbfs,
            "trim_pad_ms": trim_pad_ms,
            "fade_ms": fade_ms,
        })

    clips.sort(key=lambda c: c["clip_id"])
    primary_clip, primary_selection = _select_primary(clips, primary)

    # Voicepack: primary first, then the rest in id order, whole clips only.
    max_samples = max(1, int(float(voicepack_s) * TARGET_SR))
    gap = np.zeros(int(round(0.25 * TARGET_SR)), dtype=np.float32)
    pieces: list[np.ndarray] = []
    chosen_ids: list[str] = []
    total = 0
    ordered = [primary_clip] + [c for c in clips if c["clip_id"] != primary_clip["clip_id"]]
    for c in ordered:
        x, sr = load_audio(str(Path(root) / c["path"]) if not Path(c["path"]).is_absolute() else c["path"], sr=None)
        if sr != TARGET_SR:
            x = resample(x, sr, TARGET_SR)
        if not chosen_ids:
            if x.size > max_samples:
                x = fade(x[:max_samples].copy(), TARGET_SR, ms=fade_ms)
            pieces.append(x)
            total = x.size
            chosen_ids.append(c["clip_id"])
            continue
        if total + gap.size + x.size <= max_samples:
            pieces.extend([gap, x])
            total += gap.size + x.size
            chosen_ids.append(c["clip_id"])
    voicepack = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    if normalize and voicepack.size:
        voicepack = normalize_peak(voicepack, normalize_dbfs)
    vp_path = out_dir / "voicepack.flac"
    save_flac_atomic(vp_path, voicepack, TARGET_SR, subtype="PCM_16")
    vp_stats = signal_stats(voicepack, TARGET_SR, silence_dbfs=trim_threshold_dbfs)

    index: dict[str, Any] = {
        "version": 1,
        "generated_at": int(time.time()),
        "sample_rate": TARGET_SR,
        "raw_dir": rel_or_abs(raw_dir, root),
        "normalize_peak_dbfs": normalize_dbfs if normalize else None,
        "trim_threshold_dbfs": trim_threshold_dbfs,
        "trim_pad_ms": trim_pad_ms,
        "fade_ms": fade_ms,
        "clips": clips,
        "primary": {
            "clip_id": primary_clip["clip_id"],
            "path": primary_clip["path"],
            "duration_s": primary_clip["duration_s"],
            "transcript": primary_clip.get("transcript"),
            "has_transcript": bool(primary_clip.get("transcript")),
            "selection": primary_selection,
        },
        "voicepack": {
            "path": rel_or_abs(vp_path, root),
            "duration_s": vp_stats["duration_s"],
            "clip_ids": chosen_ids,
            "gap_ms": 250,
            "max_duration_s": float(voicepack_s),
        },
    }
    write_json_atomic(out_dir / "index.json", index)
    return index


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(PROJECT_ROOT / "reference" / "raw"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "reference" / "processed"))
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "corpus_v1.yaml"))
    ap.add_argument("--primary", default=None, help="clip id (or raw filename stem) to use as primary reference")
    ap.add_argument("--voicepack-seconds", type=float, default=60.0, help="max voicepack duration (default 60 s)")
    ap.add_argument("--no-normalize", action="store_true", help="do not peak-normalise processed clips to -1 dBFS")
    ap.add_argument("--root", default=str(PROJECT_ROOT), help=argparse.SUPPRESS)
    args = ap.parse_args()

    cfg = load_config(args.config)
    filt = cfg.get("filter", {}) or {}
    index = build_reference(
        Path(args.raw_dir),
        Path(args.out_dir),
        root=Path(args.root),
        primary=args.primary,
        voicepack_s=args.voicepack_seconds,
        normalize=not args.no_normalize,
        trim_threshold_dbfs=float(filt.get("trim_threshold_dbfs", -45.0)),
        trim_pad_ms=float(filt.get("trim_pad_ms", 50.0)),
        fade_ms=float(filt.get("fade_ms", 10.0)),
    )

    clips = index["clips"]
    total = sum(c["duration_s"] for c in clips)
    primary = index["primary"]
    vp = index["voicepack"]
    print(f"Processed {len(clips)} clip(s), {total:.1f} s total:")
    for c in clips:
        t = "transcript" if c.get("transcript") else "no transcript"
        print(f"  {c['clip_id']:<24} {c['duration_s']:6.2f} s  raw {c['raw_sample_rate']} Hz  [{t}]")
    print(f"Primary: {primary['clip_id']} ({primary['duration_s']:.2f} s, {primary['selection']})")
    print(f"Voicepack: {vp['clip_ids']} -> {vp['duration_s']:.2f} s (cap {vp['max_duration_s']:.0f} s)")
    print(f"Index: {Path(args.out_dir) / 'index.json'}")
    if not primary.get("has_transcript"):
        print("NOTE: primary clip has no transcript -> VoxCPM2 ultimate cloning is unavailable; use --mode reference.")
    if not any(c.get("transcript") for c in clips):
        print("NOTE: no <stem>.txt transcripts found. Reference-only cloning will be used everywhere.")
    if total < 12.0:
        print("WARNING: less than 12 s of reference audio; cloning fidelity may be weak. 30-120 s is recommended.")


if __name__ == "__main__":
    main()
