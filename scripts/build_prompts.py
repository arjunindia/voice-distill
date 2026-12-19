#!/usr/bin/env python3
"""Build deterministic teacher prompt manifests from the prompt bank.

Inputs
  prompts/bank/*.tsv   one base prompt per line: pid | category | text [| echo_text]
  prompts/probes.tsv   calibration probes: probe_id | category | text | style
  configs/corpus_v1.yaml

Outputs (in --out, default manifests/)
  voxcpm2_v1.jsonl            VoxCPM2 bulk manifest
  echo_v1.jsonl               Echo expressive-slice manifest
  calibration_probes.jsonl    raw calibration probe descriptions
  calibration_voxcpm2.jsonl   probes expanded for generate_voxcpm2.py
  calibration_echo.jsonl      probes expanded for generate_echo.py
  summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _rows(path: Path) -> list[list[str]]:
    out: list[list[str]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3:
                raise ValueError(f"{path}:{lineno}: expected at least 3 '|'-separated fields")
            out.append(parts)
    return out


def load_bank(bank_dir: Path) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in sorted(bank_dir.glob("*.tsv")):
        for parts in _rows(path):
            pid, cat, text = parts[0], parts[1], parts[2]
            echo_text = parts[3] if len(parts) > 3 and parts[3] else None
            if pid in seen:
                raise ValueError(f"duplicate prompt id: {pid}")
            if not text:
                raise ValueError(f"{pid}: empty text")
            if len(text.encode("utf-8")) > 700:
                raise ValueError(f"{pid}: text too long ({len(text.encode('utf-8'))} bytes)")
            if echo_text and len(("[S1] " + echo_text).encode("utf-8")) > 760:
                raise ValueError(f"{pid}: echo_text too long")
            seen.add(pid)
            prompts.append({"pid": pid, "category": cat, "text": text, "echo_text": echo_text})
    if not prompts:
        raise SystemExit(f"no prompts found in {bank_dir}")
    return prompts


def assign_splits(prompts: list[dict[str, Any]], val_fraction: float) -> dict[str, str]:
    """Hold out base prompts (not clips) so val text is unseen during training."""
    by_cat: dict[str, list[str]] = defaultdict(list)
    for p in prompts:
        by_cat[p["category"]].append(p["pid"])
    val: set[str] = set()
    step = max(2, round(1.0 / max(val_fraction, 1e-6)))
    for cat, pids in by_cat.items():
        pids = sorted(pids)
        chosen = pids[step - 1::step]
        if not chosen and len(pids) >= 6:
            chosen = [pids[-1]]
        val.update(chosen)
    return {p["pid"]: ("val" if p["pid"] in val else "train") for p in prompts}


def choose_styles(pid: str, allowed: list[str], k: int) -> list[str]:
    """Deterministically pick up to k styles from the category's allowed list."""
    if not allowed:
        return ["neutral"]
    k = min(k, len(allowed))
    start = zlib.crc32(pid.encode("utf-8")) % len(allowed)
    return [allowed[(start + i) % len(allowed)] for i in range(k)]


def build_manifests(cfg: dict[str, Any], bank: list[dict[str, Any]], probes: list[list[str]]):
    styles: dict[str, str] = cfg["styles"]
    cat_styles: dict[str, list[str]] = cfg["category_styles"]
    echo_cats = set(cfg["echo_categories"])
    val_fraction = float(cfg["pilot"]["val_fraction"])
    split_of = assign_splits(bank, val_fraction)

    v2_cfg = cfg["generation"]["voxcpm2"]
    ec_cfg = cfg["generation"]["echo"]
    k_styles = int(cfg["pilot"]["voxcpm2"]["styles_per_prompt"])
    k_v2_seeds = int(cfg["pilot"]["voxcpm2"]["seeds_per_style"])
    k_ec_seeds = int(cfg["pilot"]["echo"]["seeds_per_prompt"])

    v2: list[dict[str, Any]] = []
    for p in bank:
        cat = p["category"]
        if cat not in cat_styles:
            raise KeyError(f"{p['pid']}: category '{cat}' has no category_styles entry")
        for style in choose_styles(p["pid"], cat_styles[cat], k_styles):
            if style not in styles:
                raise KeyError(f"unknown style '{style}'")
            prefix = styles[style]
            for seed in range(k_v2_seeds):
                v2.append({
                    "clip_id": f"v2-{p['pid']}-{style}-s{seed}",
                    "teacher": "voxcpm2",
                    "pid": p["pid"],
                    "split": split_of[p["pid"]],
                    "category": cat,
                    "style": style,
                    "style_prefix": prefix,
                    "text": p["text"],
                    "teacher_input": f"{prefix}{p['text']}" if prefix else p["text"],
                    "seed": seed,
                    "params": {
                        "cfg_value": v2_cfg["cfg_value"],
                        "inference_timesteps": v2_cfg["inference_timesteps"],
                        "retry_badcase": bool(v2_cfg.get("retry_badcase", True)),
                    },
                })

    ec: list[dict[str, Any]] = []
    for p in bank:
        if p["category"] not in echo_cats:
            continue
        text = p["echo_text"] or p["text"]
        for seed in range(k_ec_seeds):
            ec.append({
                "clip_id": f"ec-{p['pid']}-s{seed}",
                "teacher": "echo",
                "pid": p["pid"],
                "split": split_of[p["pid"]],
                "category": p["category"],
                "style": None,
                "style_prefix": None,
                "text": text,
                "teacher_input": f"[S1] {text}",
                "seed": seed,
                "params": {
                    "num_steps": ec_cfg["num_steps"],
                    "cfg_scale_text": ec_cfg["cfg_scale_text"],
                    "cfg_scale_speaker": ec_cfg["cfg_scale_speaker"],
                    "cfg_min_t": ec_cfg["cfg_min_t"],
                    "cfg_max_t": ec_cfg["cfg_max_t"],
                    "truncation_factor": ec_cfg["truncation_factor"],
                    "rescale_k": ec_cfg["rescale_k"],
                    "rescale_sigma": ec_cfg["rescale_sigma"],
                    "sequence_length": ec_cfg["sequence_length"],
                    "speaker_kv_scale": ec_cfg["speaker_kv_scale"],
                },
            })

    calibration: list[dict[str, Any]] = []
    for parts in probes:
        pid, cat, text, style = parts[0], parts[1], parts[2], parts[3]
        if style not in styles:
            raise KeyError(f"probe {pid}: unknown style '{style}'")
        prefix = styles[style]
        calibration.append({
            "probe_id": pid,
            "category": cat,
            "style": style,
            "seed": 0,
            "text": text,
            "voxcpm2_input": f"{prefix}{text}" if prefix else text,
            "echo_input": f"[S1] {text}",
        })
    return v2, ec, calibration


def expand_calibration(cfg: dict[str, Any], calibration: list[dict[str, Any]]):
    """Turn the 20 probes into per-teacher clip rows the generators can consume."""
    styles: dict[str, str] = cfg["styles"]
    v2_cfg = cfg["generation"]["voxcpm2"]
    ec_cfg = cfg["generation"]["echo"]
    v2: list[dict[str, Any]] = []
    ec: list[dict[str, Any]] = []
    for c in calibration:
        pid = c["probe_id"]
        prefix = styles[c["style"]]
        v2.append({
            "clip_id": f"cal-v2-{pid}",
            "teacher": "voxcpm2",
            "pid": pid,
            "split": "val",
            "category": c["category"],
            "style": c["style"],
            "style_prefix": prefix or None,
            "text": c["text"],
            "teacher_input": c["voxcpm2_input"],
            "seed": c["seed"],
            "params": {
                "cfg_value": v2_cfg["cfg_value"],
                "inference_timesteps": v2_cfg["inference_timesteps"],
                "retry_badcase": bool(v2_cfg.get("retry_badcase", True)),
            },
        })
        ec.append({
            "clip_id": f"cal-ec-{pid}",
            "teacher": "echo",
            "pid": pid,
            "split": "val",
            "category": c["category"],
            "style": None,
            "style_prefix": None,
            "text": c["text"],
            "teacher_input": c["echo_input"],
            "seed": c["seed"],
            "params": {
                "num_steps": ec_cfg["num_steps"],
                "cfg_scale_text": ec_cfg["cfg_scale_text"],
                "cfg_scale_speaker": ec_cfg["cfg_scale_speaker"],
                "cfg_min_t": ec_cfg["cfg_min_t"],
                "cfg_max_t": ec_cfg["cfg_max_t"],
                "truncation_factor": ec_cfg["truncation_factor"],
                "rescale_k": ec_cfg["rescale_k"],
                "rescale_sigma": ec_cfg["rescale_sigma"],
                "sequence_length": ec_cfg["sequence_length"],
                "speaker_kv_scale": ec_cfg["speaker_kv_scale"],
            },
        })
    return v2, ec


def _count(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(r[key] for r in rows).items(), key=lambda kv: str(kv[0])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "corpus_v1.yaml"))
    ap.add_argument("--bank", default=str(ROOT / "prompts" / "bank"))
    ap.add_argument("--probes", default=str(ROOT / "prompts" / "probes.tsv"))
    ap.add_argument("--out", default=str(ROOT / "manifests"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    bank = load_bank(Path(args.bank))
    probes = _rows(Path(args.probes)) if Path(args.probes).exists() else []
    v2, ec, calibration = build_manifests(cfg, bank, probes)
    cal_v2, cal_ec = expand_calibration(cfg, calibration)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    outputs = (
        ("voxcpm2_v1.jsonl", v2),
        ("echo_v1.jsonl", ec),
        ("calibration_probes.jsonl", calibration),
        ("calibration_voxcpm2.jsonl", cal_v2),
        ("calibration_echo.jsonl", cal_ec),
    )
    for name, rows in outputs:
        with (out / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "config": cfg.get("name"),
        "bank_prompts": len(bank),
        "bank_by_category": _count(bank, "category"),
        "voxcpm2_clips": len(v2),
        "voxcpm2_train_clips": sum(1 for r in v2 if r["split"] == "train"),
        "voxcpm2_val_clips": sum(1 for r in v2 if r["split"] == "val"),
        "voxcpm2_by_category": _count(v2, "category"),
        "voxcpm2_by_style": _count(v2, "style"),
        "echo_clips": len(ec),
        "echo_train_clips": sum(1 for r in ec if r["split"] == "train"),
        "echo_val_clips": sum(1 for r in ec if r["split"] == "val"),
        "echo_by_category": _count(ec, "category"),
        "calibration_probes": len(calibration),
        "calibration_voxcpm2_clips": len(cal_v2),
        "calibration_echo_clips": len(cal_ec),
        "unique_voxcpm2_texts": len({r["teacher_input"] for r in v2}),
        "unique_echo_texts": len({r["teacher_input"] for r in ec}),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
