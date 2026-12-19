#!/usr/bin/env python3
"""Generate the VoxCPM2 bulk manifest (GPU, resumable, shardable).

Run on a CUDA machine (Kaggle T4) with ``voxcpm`` installed:

  python scripts/generate_voxcpm2.py \
      --manifest manifests/voxcpm2_v1.jsonl \
      --out out --reference primary --mode reference

References
  primary | voicepack | <processed clip id>   (from reference/processed/index.json)
Modes
  reference  reference_wav_path=clip       (works with any reference, incl. voicepack)
  ultimate   same clip as reference + continuation prompt + transcript
             (requires the reference clip to have a transcript; best similarity)

Each clip is written atomically to out/raw/voxcpm2/<clip_id>.flac (native
48 kHz, 16-bit FLAC) and out/status/voxcpm2/<clip_id>.json. Re-running skips
clips already marked ok, so the batch can be resumed across Kaggle sessions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vdlib.audio import save_flac_atomic  # noqa: E402
from vdlib.common import (  # noqa: E402
    PROJECT_ROOT,
    ReferenceBook,
    load_config,
    package_version,
    read_jsonl,
)
from vdlib.gencommon import run_generation  # noqa: E402
from vdlib.textnorm import normalize_teacher_text  # noqa: E402

TEACHER = "voxcpm2"


def _empty_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_reference(refbook: ReferenceBook, ref_name: str, mode: str) -> tuple[dict[str, Any], str, str | None]:
    try:
        entry = refbook.get(ref_name)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from e
    mode = mode.strip().lower()
    if mode not in ("reference", "ultimate"):
        raise SystemExit(f"unknown mode '{mode}' (expected 'reference' or 'ultimate')")
    transcript = entry.get("transcript")
    if mode == "ultimate" and (not transcript or ref_name == "voicepack"):
        clip = entry.get("clip_id", ref_name)
        raise SystemExit(
            f"ultimate cloning needs a single reference clip with an exact transcript; '{ref_name}' "
            f"resolved to '{clip}', which has none. Add reference/raw/<raw-stem>.txt next to the clip, "
            "rerun scripts/prepare_reference.py, or use --mode reference."
        )
    return entry, mode, transcript if mode == "ultimate" else None


def _opt(value, p: dict[str, Any], key: str, default: Any) -> Any:
    if value is not None:
        return value
    return p.get(key, default)


def _accepts_seed(model: Any) -> bool:
    """voxcpm 2.0.3 has no ``seed`` argument (added later); detect it."""
    import inspect

    fn = getattr(model, "_generate", None) or getattr(model, "generate", None)
    try:
        return "seed" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(PROJECT_ROOT / "manifests" / "voxcpm2_v1.jsonl"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "out"))
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "corpus_v1.yaml"))
    ap.add_argument("--reference", default=None, help="primary | voicepack | <clip id> (default: config)")
    ap.add_argument("--mode", default=None, choices=["reference", "ultimate"], help="cloning mode (default: config)")
    ap.add_argument("--device", default=None, help="cuda | cuda:0 | cpu (default: auto)")
    ap.add_argument("--base-seed", type=int, default=None, help="teacher seed = base + clip seed (default: config)")
    ap.add_argument("--no-optimize", action="store_true", help="disable torch.compile in VoxCPM.from_pretrained")
    ap.add_argument("--cfg-value", type=float, default=None)
    ap.add_argument("--timesteps", type=int, default=None, help="inference_timesteps (default: manifest/config)")
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--retry-badcase", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="max clips attempted in this run (after skip/resume)")
    ap.add_argument("--overwrite", action="store_true", help="regenerate clips that already have ok status")
    ap.add_argument("--retry-failed", action="store_true", help="retry clips whose previous attempt failed")
    ap.add_argument("--dry-run", action="store_true", help="print pending counts and exit without loading the model")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config(args.config)
    gen_cfg = cfg["generation"][TEACHER]
    rows = read_jsonl(args.manifest)
    if not rows:
        raise SystemExit(f"manifest is empty: {args.manifest}")

    refbook = ReferenceBook(PROJECT_ROOT, cfg.get("reference_dir", "reference"))
    ref_name = args.reference or gen_cfg["reference"]
    mode = (args.mode or gen_cfg["mode"]).lower()
    entry, mode, prompt_text = _resolve_reference(refbook, ref_name, mode)
    ref_record = refbook.ref_record(ref_name, mode, transcript_used=(mode == "ultimate"))
    base_seed = int(cfg.get("seed", 0) if args.base_seed is None else args.base_seed)

    out_dir = Path(args.out)
    common = dict(
        rows=rows,
        teacher=TEACHER,
        out_dir=out_dir,
        overwrite=args.overwrite,
        retry_failed=args.retry_failed,
        limit=args.limit,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        log_every=args.log_every,
    )

    # Dry run: also lets us exit without loading the model when nothing is pending.
    probe = run_generation(synthesize=None, dry_run=True, **common)  # type: ignore[arg-type]
    if args.dry_run or probe["pending"] == 0:
        return

    model_id = gen_cfg.get("model_id", "openbmb/VoxCPM2")
    print(
        f"[{TEACHER}] loading {model_id} (optimize={not args.no_optimize}, device={args.device or 'auto'})...",
        flush=True,
    )
    try:
        from voxcpm import VoxCPM
    except Exception as e:  # pragma: no cover - GPU-only import
        raise SystemExit(
            f"cannot import voxcpm ({type(e).__name__}: {e}). Install it on the GPU machine first "
            "(see kaggle/README.md)."
        ) from e
    try:
        model = VoxCPM.from_pretrained(
            model_id,
            load_denoiser=False,
            optimize=not args.no_optimize,
            device=args.device,
        )
    except Exception as e:  # pragma: no cover - GPU-only path
        raise SystemExit(f"failed to load VoxCPM2 ({model_id}): {type(e).__name__}: {e}") from e
    sample_rate = int(getattr(model.tts_model, "sample_rate", 48000))
    seed_arg = _accepts_seed(model)
    print(
        f"[{TEACHER}] loaded; sample_rate={sample_rate} Hz, reference='{ref_name}' ({entry['clip_id']}), "
        f"mode={mode}, base_seed={base_seed}, seed={'arg' if seed_arg else 'global_rng'}",
        flush=True,
    )

    ref_path = str(entry["path"])

    def synthesize(row: dict[str, Any], raw_path: Path) -> dict[str, Any]:
        p = row.get("params") or {}
        seed = base_seed + int(row.get("seed", 0))
        consumed_text = normalize_teacher_text(row["teacher_input"])
        kwargs: dict[str, Any] = {
            "text": consumed_text,
            "reference_wav_path": ref_path,
            "cfg_value": float(_opt(args.cfg_value, p, "cfg_value", gen_cfg.get("cfg_value", 2.0))),
            "inference_timesteps": int(_opt(args.timesteps, p, "inference_timesteps", gen_cfg.get("inference_timesteps", 10))),
            "max_len": int(_opt(args.max_len, p, "max_len", gen_cfg.get("max_len", 4096))),
            "retry_badcase": bool(_opt(args.retry_badcase, p, "retry_badcase", gen_cfg.get("retry_badcase", True))),
        }
        if seed_arg:
            kwargs["seed"] = seed
        else:
            # Older voxcpm releases seed through the global RNG instead.
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed % (2**32))
        if mode == "ultimate":
            kwargs["prompt_wav_path"] = ref_path
            kwargs["prompt_text"] = prompt_text
        try:
            wav = model.generate(**kwargs)
        except Exception:
            _empty_cache()
            raise
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            raise RuntimeError("VoxCPM2 returned an empty waveform")
        if not np.all(np.isfinite(arr)):
            raise RuntimeError("VoxCPM2 returned non-finite samples")
        save_flac_atomic(raw_path, arr, sample_rate, subtype="PCM_16")
        return {
            "native_sr": sample_rate,
            "duration_s": round(float(arr.size) / sample_rate, 4),
            "actual_seed": seed,
            "seed_applied": "arg" if seed_arg else "global_rng",
            "mode": mode,
            "reference": dict(ref_record),
            "teacher_text_consumed": consumed_text,
            "model_id": model_id,
            "voxcpm_version": package_version("voxcpm"),
            "torch_version": package_version("torch"),
        }

    run_generation(synthesize=synthesize, **common)


if __name__ == "__main__":
    main()
