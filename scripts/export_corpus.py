#!/usr/bin/env python3
"""Assemble the canonical 44.1 kHz corpus from generation + score sidecars.

Reads
  manifests (voxcpm2_v1.jsonl, echo_v1.jsonl)
  out/status/<teacher>/<clip_id>.json       generation sidecars
  out/scores/<clip_id>.json                 scoring sidecars
  out/raw/<teacher>/<clip_id>.flac          native-rate raw audio

Writes (under --out)
  <name>.jsonl               passed clips (canonical metadata; default corpus_v1.jsonl)
  rejected_<name>.jsonl      clips that failed QC, with reasons and metrics
  <name>.summary.json        machine-readable statistics + funnel
  CORPUS_CARD.md             human-readable corpus card
  canonical/<clip_id>.flac   44.1 kHz mono 16-bit FLAC (only if corpus.canonical says 44100)

CPU-only; no heavy model imports. Safe to rerun after tuning thresholds in
configs/corpus_v1.yaml (it re-evaluates every scored clip from sidecars).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vdlib.audio import fade, load_audio, resample, save_flac_atomic, signal_stats, trim_silence  # noqa: E402
from vdlib.common import (  # noqa: E402
    PROJECT_ROOT,
    load_config,
    read_json_optional,
    read_jsonl,
    write_json_atomic,
    write_jsonl_atomic,
)
from vdlib.qc import evaluate_checks, render_corpus_card, summarize_corpus  # noqa: E402

_LICENSE = {
    "voxcpm2": "Apache-2.0 (VoxCPM2 output)",
    "echo": "CC-BY-NC-SA-4.0 (Echo-TTS output)",
}


def _metrics(sc: dict[str, Any], duration_s: float) -> dict[str, Any]:
    sig = sc.get("signal") or {}
    asr = sc.get("asr") or {}
    sim = sc.get("similarity") or {}
    f0 = sc.get("f0") or {}
    en = sc.get("energy") or {}
    timing = asr.get("timing") or {}
    n_ref = asr.get("n_ref_words")
    return {
        "wer": asr.get("wer"),
        "asr_text": asr.get("text"),
        "asr_avg_logprob": asr.get("avg_logprob"),
        "asr_errors": asr.get("errors"),
        "asr_backend": asr.get("backend"),
        "n_ref_words": n_ref,
        "spk_sim": sim.get("centroid"),
        "spk_sim_primary": sim.get("primary"),
        "utmos": sc.get("utmos"),
        "f0_median_hz": f0.get("f0_median_hz"),
        "f0_std_st": f0.get("f0_std_st"),
        "f0_range_st": f0.get("f0_range_st"),
        "f0_p10_hz": f0.get("f0_p10_hz"),
        "f0_p90_hz": f0.get("f0_p90_hz"),
        "f0_voiced_fraction": f0.get("voiced_fraction"),
        "energy_std_db": en.get("energy_std_db"),
        "energy_p10_p90_db": en.get("energy_p10_p90_db"),
        "rms_dbfs": sig.get("rms_dbfs"),
        "peak_dbfs": sig.get("peak_dbfs"),
        "silence_ratio": sig.get("silence_ratio"),
        "clipped_fraction": sig.get("clipped_fraction"),
        "raw_duration_s": (sc.get("raw_signal") or {}).get("duration_s"),
        "native_sr": sc.get("native_sr"),
        "speech_rate_wps": round(float(n_ref) / duration_s, 3) if n_ref and duration_s > 0 else None,
        "asr_wps": timing.get("wps"),
        "speech_ratio": timing.get("speech_ratio"),
        "pause_count": timing.get("pause_count"),
        "pause_total_s": timing.get("pause_total_s"),
        "pause_max_s": timing.get("pause_max_s"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--manifests", nargs="+",
        default=[str(PROJECT_ROOT / "manifests" / "voxcpm2_v1.jsonl"), str(PROJECT_ROOT / "manifests" / "echo_v1.jsonl")],
    )
    ap.add_argument("--out", default=str(PROJECT_ROOT / "out"))
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "corpus_v1.yaml"))
    ap.add_argument("--canonical-dir", default=None, help="subdirectory of --out for canonical FLACs (default: config)")
    ap.add_argument("--allow-missing-metrics", action="store_true",
                    help="DEBUG ONLY: do not fail clips whose WER/similarity metrics are missing")
    ap.add_argument("--reuse-audio", action="store_true",
                    help="keep existing non-empty canonical FLACs instead of rewriting them")
    ap.add_argument("--prune-canonical", action="store_true",
                    help="delete *.flac in the canonical dir that are not referenced by passed clips")
    args = ap.parse_args()

    cfg = load_config(args.config)
    name = str(cfg.get("name", "corpus_v1"))
    filt = cfg.get("filter", {}) or {}
    canon = cfg.get("canonical", {}) or {}
    target_sr = int(canon.get("sample_rate", 44100))
    if target_sr != 44100:
        raise SystemExit("This pipeline is written for canonical.sample_rate = 44100 (speaker/f0 models assume it).")
    subtype = str(canon.get("subtype", "PCM_16"))
    threshold = float(filt.get("trim_threshold_dbfs", -45.0))
    pad_ms = float(filt.get("trim_pad_ms", 50.0))
    fade_ms = float(filt.get("fade_ms", 10.0))
    canon_dir_name = args.canonical_dir or str(filt.get("canonical_dir", "canonical"))
    if Path(canon_dir_name).is_absolute():
        raise SystemExit("--canonical-dir must be relative to --out (the corpus JSONL stores relative paths)")
    out_dir = Path(args.out)
    canon_dir = out_dir / canon_dir_name

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in args.manifests:
        mp = Path(m)
        if not mp.exists():
            raise SystemExit(f"manifest not found: {mp}")
        for r in read_jsonl(mp):
            cid = r.get("clip_id")
            if not cid:
                raise SystemExit(f"{mp}: row without clip_id")
            if cid in seen:
                raise SystemExit(f"duplicate clip_id across manifests: {cid}")
            seen.add(cid)
            rows.append(r)
    if not rows:
        raise SystemExit("no manifest rows")

    funnel = {
        "manifest_clips": 0, "gen_ok": 0, "gen_pending": 0, "gen_failed": 0,
        "score_ok": 0, "score_pending": 0, "score_failed": 0,
        "rejected_by_filter": 0, "passed": 0,
    }
    passed: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    t_start = time.time()

    for row in rows:
        funnel["manifest_clips"] += 1
        cid = str(row["clip_id"])
        teacher = str(row.get("teacher", ""))
        if not teacher:
            raise SystemExit(f"{cid}: manifest row has no teacher")
        gen = read_json_optional(out_dir / "status" / teacher / f"{cid}.json")
        raw_rel = (gen or {}).get("raw_path") or f"raw/{teacher}/{cid}.flac"
        raw_path = out_dir / raw_rel
        if not gen or gen.get("status") != "ok":
            funnel["gen_failed" if (gen and gen.get("status") == "failed") else "gen_pending"] += 1
            continue
        if not raw_path.exists():
            funnel["gen_pending"] += 1
            continue
        funnel["gen_ok"] += 1

        sc = read_json_optional(out_dir / "scores" / f"{cid}.json")
        if not sc or sc.get("status") != "ok":
            funnel["score_failed" if (sc and sc.get("status") == "failed") else "score_pending"] += 1
            continue
        funnel["score_ok"] += 1

        ev = evaluate_checks(row, gen, sc, filt, allow_missing_metrics=args.allow_missing_metrics)
        sig = sc.get("signal") or {}
        if not ev["passed"]:
            funnel["rejected_by_filter"] += 1
            rejected.append({
                "id": cid, "teacher": teacher, "pid": row.get("pid"), "split": row.get("split"),
                "category": row.get("category"), "style": row.get("style"),
                "text": row.get("text"), "duration_s": sig.get("duration_s"),
                "reasons": ev["reasons"], "missing_metrics": ev["missing"], "checks": ev["checks"],
                "metrics": _metrics(sc, float(sig.get("duration_s") or 0.0)),
                "reference": gen.get("reference"),
            })
            continue

        # --- canonical audio: resample -> trim -> fade -> 16-bit FLAC ---
        canonical_rel = Path(canon_dir_name) / f"{cid}.flac"
        canonical_path = out_dir / canonical_rel
        wrote = False
        if not (args.reuse_audio and canonical_path.exists() and canonical_path.stat().st_size > 0):
            x, sr = load_audio(str(raw_path), sr=None)
            x44 = resample(x, sr, target_sr) if sr != target_sr else x
            xt = trim_silence(x44, target_sr, threshold_dbfs=threshold, pad_ms=pad_ms)
            xt = fade(xt, target_sr, ms=fade_ms)
            save_flac_atomic(canonical_path, xt, target_sr, subtype=subtype)
            vec = np.clip(xt, -1.0, 1.0).astype(np.float32)
            wrote = True
        else:
            vec, fs = load_audio(str(canonical_path), sr=None)
            if fs != target_sr:
                vec = resample(vec, fs, target_sr)
        astats = signal_stats(vec, target_sr, silence_dbfs=threshold)
        duration_s = float(astats["duration_s"])
        metrics = _metrics(sc, duration_s)
        # Canonical audio measurements take precedence for the basic signal fields.
        for k in ("duration_s", "rms_dbfs", "peak_dbfs", "clipped_fraction", "silence_ratio"):
            if k in astats:
                metrics[k] = astats[k]

        out_row: dict[str, Any] = {
            "id": cid,
            "teacher": teacher,
            "split": row.get("split", "train"),
            "category": row.get("category"),
            "pid": row.get("pid"),
            "text": row.get("text"),
            "teacher_input": row.get("teacher_input"),
            "style": row.get("style"),
            "style_prefix": row.get("style_prefix"),
            "seed": row.get("seed"),
            "params": row.get("params") or {},
            "audio": canonical_rel.as_posix(),
            "contours": sc.get("contours"),
            "sample_rate": target_sr,
            "channels": 1,
            "encoding": f"FLAC/{subtype}",
            "samples": int(vec.size),
            "duration_s": duration_s,
            "metrics": metrics,
            "reference": gen.get("reference"),
            "generation": {
                "actual_seed": gen.get("actual_seed", row.get("seed")),
                "elapsed_s": gen.get("elapsed_s"),
                "generated_at": gen.get("generated_at"),
                "raw_audio": gen.get("raw_path", raw_rel),
                "native_sr": gen.get("native_sr"),
            },
            "checks": ev["checks"],
            "license": _LICENSE.get(teacher, "unknown"),
        }
        if "echo_normalized_text" in gen:
            out_row["generation"]["echo_normalized_text"] = gen["echo_normalized_text"]
        passed.append(out_row)
        funnel["passed"] += 1
        if wrote and (len(passed) <= 3 or len(passed) % 200 == 0):
            print(f"[export] canonicalised {len(passed)} passed clips (last {cid}, {duration_s:.2f}s)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / f"{name}.jsonl"
    rejected_path = out_dir / f"rejected_{name}.jsonl"
    summary_path = out_dir / f"{name}.summary.json"
    card_path = out_dir / "CORPUS_CARD.md"
    write_jsonl_atomic(corpus_path, passed)
    write_jsonl_atomic(rejected_path, rejected)

    summary = summarize_corpus(passed, rejected, cfg, funnel)
    summary["manifests"] = [Path(m).name for m in args.manifests]
    summary["created_at"] = int(time.time())
    summary["allow_missing_metrics"] = bool(args.allow_missing_metrics)
    write_json_atomic(summary_path, summary)
    card_path.write_text(
        render_corpus_card(summary, cfg, generated_on=time.strftime("%Y-%m-%d", time.gmtime())),
        encoding="utf-8",
    )

    if args.prune_canonical and canon_dir.exists():
        keep = {Path(r["audio"]).name for r in passed}
        removed = 0
        for f in canon_dir.glob("*.flac"):
            if f.name not in keep:
                f.unlink()
                removed += 1
        print(f"[export] pruned {removed} orphan canonical file(s)", flush=True)

    print(f"[export] manifest={funnel['manifest_clips']} gen_ok={funnel['gen_ok']} gen_pending={funnel['gen_pending']} "
          f"gen_failed={funnel['gen_failed']} score_ok={funnel['score_ok']} score_pending={funnel['score_pending']} "
          f"score_failed={funnel['score_failed']} rejected={funnel['rejected_by_filter']} passed={funnel['passed']}")
    print(f"[export] hours={summary['hours']:.2f} (voxcpm2={summary['hours_by_teacher'].get('voxcpm2', 0.0):.2f}, "
          f"echo={summary['hours_by_teacher'].get('echo', 0.0):.2f}) elapsed={time.time() - t_start:.0f}s")
    print(f"[export] wrote {corpus_path}")
    print(f"[export] wrote {rejected_path}")
    print(f"[export] wrote {summary_path}")
    print(f"[export] wrote {card_path}")


if __name__ == "__main__":
    main()
