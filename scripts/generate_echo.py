#!/usr/bin/env python3
"""Generate the Echo-TTS expressive slice (GPU, resumable, shardable).

Prerequisites on the GPU machine (Kaggle T4):
  git clone https://github.com/jordandare/echo-tts third_party/echo-tts
  pip install -r third_party/echo-tts/requirements.txt

Usage:
  python scripts/generate_echo.py --manifest manifests/echo_v1.jsonl --out out \
      --echo-repo third_party/echo-tts

Echo-TTS outputs 44.1 kHz audio (CC-BY-NC-SA-4.0; outputs inherit the license).
The speaker reference is the processed ``voicepack`` (or ``primary`` / any clip
id) built by scripts/prepare_reference.py. Raw audio is written atomically to
out/raw/echo/<clip_id>.flac, with status sidecars in out/status/echo/.
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vdlib.audio import load_audio, save_flac_atomic  # noqa: E402
from vdlib.common import (  # noqa: E402
    PROJECT_ROOT,
    ReferenceBook,
    load_config,
    package_version,
    read_jsonl,
)
from vdlib.gencommon import run_generation  # noqa: E402

TEACHER = "echo"
ECHO_SR = 44100


def _resolve_reference(refbook: ReferenceBook, ref_name: str) -> dict[str, Any]:
    try:
        entry = refbook.get(ref_name)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from e
    if ref_name == "primary" and not entry.get("duration_s"):
        raise SystemExit("primary reference has no duration; rerun scripts/prepare_reference.py")
    return entry


def _import_echo(repo: Path, torch):
    """Import Echo-TTS modules from a local clone of github.com/jordandare/echo-tts."""
    repo = repo.resolve()
    if not (repo / "inference.py").exists():
        raise SystemExit(
            f"Echo-TTS repo not found at {repo}. Clone it first:\n"
            "  git clone https://github.com/jordandare/echo-tts third_party/echo-tts\n"
            "  pip install -r third_party/echo-tts/requirements.txt\n"
            "or pass --echo-repo /path/to/echo-tts."
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        import inference as echo_inference  # type: ignore
    except Exception as e:  # pragma: no cover - GPU-only import
        raise SystemExit(
            f"failed to import Echo-TTS from {repo}: {type(e).__name__}: {e}. "
            "Install its requirements (torch>=2.9.1, torchaudio>=2.9.1, torchcodec>=0.8.1, "
            "huggingface-hub, numpy, safetensors, einops)."
        ) from e
    return echo_inference


def _dtype(torch, name: str):
    table = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in table:
        raise SystemExit(f"unsupported dtype '{name}'")
    return table[name]


def _opt(value: Any, p: dict[str, Any], key: str, default: Any) -> Any:
    if value is not None:
        return value
    return p.get(key, default)


def _opt_float(v: Any) -> float | None:
    return None if v is None else float(v)


def main() -> None:
    default_repo = os.environ.get("ECHO_TTS_REPO") or str(PROJECT_ROOT / "third_party" / "echo-tts")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(PROJECT_ROOT / "manifests" / "echo_v1.jsonl"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "out"))
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "corpus_v1.yaml"))
    ap.add_argument("--echo-repo", default=default_repo, help="local clone of jordandare/echo-tts")
    ap.add_argument("--reference", default=None, help="voicepack | primary | <clip id> (default: config)")
    ap.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda or cuda:0")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"],
                    help="DiT weights dtype (default bfloat16; try float32 if bf16 misbehaves on T4)")
    ap.add_argument("--ae-dtype", default="float32", choices=["bfloat16", "float16", "float32"],
                    help="Fish S1-DAC decoder dtype (default float32; bfloat16 lowers decode VRAM)")
    ap.add_argument("--base-seed", type=int, default=None, help="teacher seed = base + clip seed (default: config)")
    ap.add_argument("--num-steps", type=int, default=None)
    ap.add_argument("--sequence-length", type=int, default=None, help="latent length (max 640 ~ 30 s; 576 lowers VRAM)")
    ap.add_argument("--cfg-scale-text", type=float, default=None)
    ap.add_argument("--cfg-scale-speaker", type=float, default=None)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ec_cfg = cfg["generation"][TEACHER]
    rows = read_jsonl(args.manifest)
    if not rows:
        raise SystemExit(f"manifest is empty: {args.manifest}")

    refbook = ReferenceBook(PROJECT_ROOT, cfg.get("reference_dir", "reference"))
    ref_name = args.reference or ec_cfg["reference"]
    entry = _resolve_reference(refbook, ref_name)
    ref_record = refbook.ref_record(ref_name, "reference", transcript_used=False)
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

    probe = run_generation(synthesize=None, dry_run=True, **common)  # type: ignore[arg-type]
    if args.dry_run or probe["pending"] == 0:
        return

    try:
        import torch  # noqa: F401
    except Exception as e:  # pragma: no cover - GPU-only import
        raise SystemExit(f"PyTorch is not importable ({type(e).__name__}: {e}); Echo-TTS needs a CUDA GPU environment.") from e
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("Echo-TTS requires a CUDA GPU; torch.cuda.is_available() is False.")

    inf = _import_echo(Path(args.echo_repo), torch)

    # Speaker reference: 44.1 kHz mono, peak-normalised to <= 1.0 (matches Echo's load_audio).
    ref_wav, _ = load_audio(str(entry["path"]), sr=ECHO_SR)
    if ref_wav.size == 0:
        raise SystemExit(f"reference audio is empty: {entry['path']}")
    ref_wav = ref_wav / max(float(np.max(np.abs(ref_wav))), 1.0)
    speaker_audio = torch.from_numpy(ref_wav.astype(np.float32)).unsqueeze(0).to(args.device)

    model_id = ec_cfg.get("model_id", "jordand/echo-tts-base")
    ae_id = ec_cfg.get("ae_id", "jordand/fish-s1-dac-min")
    print(
        f"[{TEACHER}] loading {model_id} (dtype={args.dtype}, ae_dtype={args.ae_dtype}, device={args.device})...",
        flush=True,
    )
    try:
        model = inf.load_model_from_hf(
            repo_id=model_id,
            device=args.device,
            dtype=_dtype(torch, args.dtype),
            delete_blockwise_modules=True,
        )
        fish_ae = inf.load_fish_ae_from_hf(
            repo_id=ae_id,
            device=args.device,
            dtype=_dtype(torch, args.ae_dtype),
        )
        pca_state = inf.load_pca_state_from_hf(repo_id=model_id, device=args.device)
    except Exception as e:  # pragma: no cover - GPU-only path
        raise SystemExit(f"failed to load Echo-TTS: {type(e).__name__}: {e}") from e
    print(
        f"[{TEACHER}] loaded; reference='{ref_name}' ({entry['clip_id']}, {ref_wav.size / ECHO_SR:.1f}s), "
        f"base_seed={base_seed}",
        flush=True,
    )

    def _build_sample_fn(p: dict[str, Any]):
        num_steps = int(_opt(args.num_steps, p, "num_steps", ec_cfg.get("num_steps", 40)))
        sequence_length = int(_opt(args.sequence_length, p, "sequence_length", ec_cfg.get("sequence_length", 640)))
        cfg_text = float(_opt(args.cfg_scale_text, p, "cfg_scale_text", ec_cfg.get("cfg_scale_text", 3.0)))
        cfg_spk = float(_opt(args.cfg_scale_speaker, p, "cfg_scale_speaker", ec_cfg.get("cfg_scale_speaker", 8.0)))
        scale = _opt(None, p, "speaker_kv_scale", ec_cfg.get("speaker_kv_scale", None))
        min_t = _opt(None, p, "speaker_kv_min_t", ec_cfg.get("speaker_kv_min_t", None))
        max_layers = _opt(None, p, "speaker_kv_max_layers", ec_cfg.get("speaker_kv_max_layers", None))
        if scale is not None and (min_t is None or max_layers is None):
            raise ValueError("speaker_kv_scale requires speaker_kv_min_t and speaker_kv_max_layers")
        if scale is None:
            min_t, max_layers = None, None
        return partial(
            inf.sample_euler_cfg_independent_guidances,
            num_steps=num_steps,
            cfg_scale_text=cfg_text,
            cfg_scale_speaker=cfg_spk,
            cfg_min_t=float(_opt(None, p, "cfg_min_t", ec_cfg.get("cfg_min_t", 0.5))),
            cfg_max_t=float(_opt(None, p, "cfg_max_t", ec_cfg.get("cfg_max_t", 1.0))),
            truncation_factor=_opt_float(_opt(None, p, "truncation_factor", ec_cfg.get("truncation_factor", 0.8))),
            rescale_k=_opt_float(_opt(None, p, "rescale_k", ec_cfg.get("rescale_k", None))),
            rescale_sigma=_opt_float(_opt(None, p, "rescale_sigma", ec_cfg.get("rescale_sigma", None))),
            speaker_kv_scale=None if scale is None else float(scale),
            speaker_kv_min_t=None if min_t is None else float(min_t),
            speaker_kv_max_layers=None if max_layers is None else int(max_layers),
            sequence_length=sequence_length,
        )

    def synthesize(row: dict[str, Any], raw_path: Path) -> dict[str, Any]:
        p = row.get("params") or {}
        seed = base_seed + int(row.get("seed", 0))
        sample_fn = _build_sample_fn(p)
        try:
            audio_out, normalized_text = inf.sample_pipeline(
                model=model,
                fish_ae=fish_ae,
                pca_state=pca_state,
                sample_fn=sample_fn,
                text_prompt=row["teacher_input"],
                speaker_audio=speaker_audio,
                rng_seed=seed,
                normalize_text=True,
            )
        except Exception:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
        wav = np.asarray(audio_out[0].detach().float().cpu().numpy(), dtype=np.float32).reshape(-1)
        if wav.size == 0:
            raise RuntimeError("Echo-TTS returned an empty waveform")
        if not np.all(np.isfinite(wav)):
            raise RuntimeError("Echo-TTS returned non-finite samples")
        save_flac_atomic(raw_path, wav, ECHO_SR, subtype="PCM_16")
        return {
            "native_sr": ECHO_SR,
            "duration_s": round(float(wav.size) / ECHO_SR, 4),
            "actual_seed": seed,
            "mode": "reference",
            "reference": dict(ref_record),
            "echo_normalized_text": normalized_text,
            "teacher_text_consumed": normalized_text,
            "model_id": model_id,
            "torch_version": package_version("torch"),
            "transformers_version": package_version("transformers"),
        }

    run_generation(synthesize=synthesize, **common)


if __name__ == "__main__":
    main()
