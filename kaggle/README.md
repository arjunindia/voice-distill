# Running the corpus pipeline on Kaggle (T4 x2)

Free Kaggle GPU: **T4 x2 (2x16 GB)**, ~30 GPU-h/week, 12 h sessions, 4 vCPU,
~30 GB RAM, **20 GB `/kaggle/working`**. Sessions are inference-only: do not
train or fine-tune the teachers.

Recommended session: GPU **T4 x2**, internet on, the project attached (upload as a
private dataset or clone from your repo), and your target-voice clips available
in `reference/raw/` (they are tiny; attach them with the project or a private dataset).

The notebook `kaggle/corpus_pilot.ipynb` is self-bootstrapping: when imported into
Kaggle on its own, it clones the project repo into `/kaggle/working/voice-distill`
(or uses an attached copy) before running anything.

## 1. Disk budget (20 GB working disk)

| Item | Approx. size | Where |
|---|---|---|
| VoxCPM2 weights (~2B, bf16) | ~4-5 GB | HF cache (container disk) |
| Echo-TTS + Fish S1-DAC | ~5-6 GB | HF cache (container disk) |
| faster-whisper turbo / Cohere nano | 1.6 GB / 0.9 GB | HF cache |
| ECAPA speaker encoder | ~80 MB | container disk |
| raw teacher FLAC (6 h, native sr) | ~1.2 GB | `/kaggle/working/out` |
| canonical FLAC (6 h, 44.1 kHz) | ~1.0-1.3 GB | `/kaggle/working/out` |
| contours (`out/contours/*.npz`, ~100 fps F0 + 50 fps energy) | ~20-60 MB | `/kaggle/working/out` |
| score/status sidecars + JSONL + summary/card | ~100-200 MB | `/kaggle/working/out` |

Keep model caches out of `/kaggle/working` (the default HF cache in `~/.cache` is on
the container disk). Prune them before saving a version if space is tight:

```sh
rm -rf ~/.cache/huggingface/hub/models--CohereLabs--*
df -h /kaggle/working
```

Only `/kaggle/working` is persisted by "Save & Run All". Zip the corpus metadata
(JSONL + card + summary + sidecars) separately from the audio if you need to
download in parts.

## 2. Install

Kaggle ships PyTorch + CUDA. Generation:

```sh
pip install -q voxcpm
```

Echo-TTS (own clone + requirements; it wants newer torch/torchcodec than some images):

```sh
git clone https://github.com/jordandare/echo-tts third_party/echo-tts
pip install -q -r third_party/echo-tts/requirements.txt
```

Scoring (pick one ASR backend):

```sh
pip install -q faster-whisper speechbrain librosa      # whisper backend
# or, for the more accurate Cohere Transcribe 2 (Apache-2.0, word timestamps):
pip install -q "transformers[torch,audio]>=5.27.0" speechbrain librosa
```

`transformers>=5.27` may conflict with `voxcpm`; run scoring in a separate session
(or install Cohere only after generation is finished). `CohereLabs/cohere-transcribe-2.0-nano`
(450M, ~1 GB) is the T4/disk-friendly option; the 2B model is slightly more accurate.

## 3. Reference pack (once)

```sh
python scripts/prepare_reference.py --primary my_best_clip
```

This writes `reference/processed/` (44.1 kHz clips, `voicepack.flac`, `index.json`).

## 4. Generate VoxCPM2 (bulk)

Two GPUs: run one shard per GPU in two terminals (or `&` both). With
`CUDA_VISIBLE_DEVICES` each process sees one GPU as `cuda:0`.

```sh
# GPU 0
CUDA_VISIBLE_DEVICES=0 python scripts/generate_voxcpm2.py --device cuda:0 \
    --shard-index 0 --num-shards 2 --reference primary --mode reference
# GPU 1
CUDA_VISIBLE_DEVICES=1 python scripts/generate_voxcpm2.py --device cuda:0 \
    --shard-index 1 --num-shards 2 --reference primary --mode reference
```

Tips:
- Start with `--limit 20` to measure s/clip and check quality before the full run.
- Re-run the same command to resume: clips with `out/status/voxcpm2/<id>.json`
  `status: ok` are skipped; `--retry-failed` retries failures, `--overwrite` redoes all.
- 12 h limit: the sidecars make splitting across sessions free.
- T4 has no native bf16. If generation fails or is very slow, try `--no-optimize`
  first; keep `--timesteps 10` and `--cfg-value 2.0`.
- `--mode ultimate` (needs a transcript on the reference clip) gives the best
  similarity; `--mode reference` works with the voicepack too.

## 5. Generate the Echo expressive slice

Echo is slower and heavier; usually run it on one GPU while VoxCPM2 uses the other,
or after the bulk finishes.

```sh
python scripts/generate_echo.py --device cuda:0 --echo-repo third_party/echo-tts \
    --dtype bfloat16 --ae-dtype float32 --shard-index 0 --num-shards 2
```

If VRAM is tight: `--ae-dtype bfloat16 --sequence-length 576` (Echo's low-VRAM
settings). Echo caps outputs at ~30 s, so long prompts are rejected by QC later anyway.

## 6. Score

```sh
# whisper backend (default)
python scripts/score_clips.py --manifest manifests/voxcpm2_v1.jsonl --out out \
    --asr-backend whisper --device cuda:0
python scripts/score_clips.py --manifest manifests/echo_v1.jsonl --out out \
    --asr-backend whisper --device cuda:0

# or Cohere Transcribe 2 (better WER + native 10 ms word timestamps)
python scripts/score_clips.py --manifest manifests/voxcpm2_v1.jsonl --out out \
    --asr-backend cohere --asr-model CohereLabs/cohere-transcribe-2.0-nano --device cuda:0
```

Word timestamps and pause/rate stats are stored in each score sidecar; F0/energy
contours go to `out/contours/<id>.npz` (`--no-contours` disables, `--skip-f0` omits F0).
Shard across GPUs with `--shard-index/--num-shards` if you want both T4s busy.

## 7. Export

CPU only, can run in any session:

```sh
python scripts/export_corpus.py --out out
```

Writes `out/corpus_v1.jsonl`, `out/rejected_corpus_v1.jsonl`,
`out/corpus_v1.summary.json`, `out/CORPUS_CARD.md`, `out/canonical/*.flac`.
Re-run after tuning thresholds in `configs/corpus_v1.yaml`; nothing is regenerated.
`--reuse-audio --prune-canonical` keeps existing canonical files and deletes orphans.

## 8. Calibration

`manifests/calibration_voxcpm2.jsonl` and `calibration_echo.jsonl` contain 20 probe
clips (one per prompt style/edge case). Generate/score them first, listen, and
inspect the summary before committing GPU hours to the full batch.

## Troubleshooting

- **CUDA OOM**: lower `--sequence-length` (Echo), `--ae-dtype bfloat16`, or run one
  teacher per GPU. VoxCPM2 needs ~8 GB, Echo ~8+ GB.
- **bf16 unsupported/slow on T4**: use `--no-optimize`; Echo `--dtype float32` is
  slower but reliable.
- **Session dies**: rerun the same command; resume is per clip.
- **Disk full**: prune HF caches, delete `out/raw` only after export if you don't
  need to re-canonicalise, and keep contours (they are tiny).
- **transformers conflict**: score in a separate session from generation.
- **WER rejections in expressive categories**: expected; review the rejected JSONL
  before raising `max_wer`.
