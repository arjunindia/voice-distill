# voice-distill

Corpus pipeline for distilling a **single, baked-in voice** expressive TTS student
from larger teachers. The corpus is teacher- and architecture-agnostic: text,
audio, control labels, provenance and automatic QC metrics, usable for a codec,
an AR/flow model, style conditioning, or evaluation.

- **Target voice**: samples of one voice (proprietary voice-designer output) in `reference/raw/`.
- **Teachers**: `VoxCPM2` (48 kHz, Apache-2.0) for the bulk, `Echo-TTS`
  (44.1 kHz, CC-BY-NC-SA-4.0 outputs) for the expressive slice.
- **Pilot**: 5-10 h. Default prompt bank: 252 prompts across 11 categories,
  expanded to 5040 VoxCPM2 clips (4 styles x 5 seeds) and 690 Echo clips.
- **Canonical output**: mono 44.1 kHz 16-bit FLAC + JSONL metadata.

## Pipeline

```
prompts/bank/*.tsv ──build_prompts.py──> manifests/*.jsonl
reference/raw/ ────prepare_reference.py──> reference/processed/{clips,voicepack,index.json}
manifests + reference ──generate_voxcpm2.py / generate_echo.py──> out/raw/<teacher>/*.flac
                                                     out/status/<teacher>/*.json   (resume)
out/raw ──────────score_clips.py──────────> out/scores/*.json + out/contours/*.npz
out/{raw,status,scores} ──export_corpus.py──> out/corpus_v1.jsonl
                                             out/rejected_corpus_v1.jsonl
                                             out/corpus_v1.summary.json
                                             out/CORPUS_CARD.md
                                             out/canonical/*.flac
```

Every stage is resumable from per-clip sidecars and shardable (`--shard-index/--num-shards`),
so work can span multiple 12 h Kaggle sessions.

## Local quick start (CPU only)

Needs `uv` (Python 3.11/3.12 is fetched automatically).

```sh
uv sync --extra dev
uv run python scripts/build_prompts.py          # regenerate manifests + summary

# put target-voice clips in reference/raw/ (see reference/README.md), then:
uv run python scripts/prepare_reference.py      # processed clips, voicepack, index.json

uv run python -m pytest -q                      # 40 CPU-only tests
```

Generation and model-based scoring need a GPU; see `kaggle/README.md`.
The local machine never downloads or runs the teachers.

## Corpus record schema (`out/corpus_v1.jsonl`)

One JSON object per passed clip:

| Field | Meaning |
|---|---|
| `id`, `teacher`, `pid`, `split` | clip id, `voxcpm2`/`echo`, source prompt id, `train`/`val` |
| `category`, `style`, `style_prefix` | prompt category and style control (Echo has no style) |
| `text`, `teacher_input` | prompt text and the exact string sent to the teacher |
| `seed`, `params` | manifest seed and sampler parameters |
| `audio`, `sample_rate`, `channels`, `encoding`, `samples`, `duration_s` | canonical 44.1 kHz FLAC |
| `contours` | relative path to `contours/<id>.npz` (F0/energy tracks) |
| `metrics` | WER, ASR text, speaker cosine, UTMOS (optional), F0/energy stats, pauses, RMS, clipping, silence, native sr |
| `reference` | which reference was used (`primary`/`voicepack`/clip id), mode, transcript use |
| `generation` | actual seed, consumed text, model id, versions, timestamps |
| `checks` | per-rule pass/fail (`null` = metric missing) |
| `license` | output license of the teacher |

Rejected clips go to `rejected_corpus_v1.jsonl` with `reasons`, `missing_metrics`,
`checks` and the same metrics, so filter thresholds can be retuned without regenerating.

## Filters (`configs/corpus_v1.yaml`)

Duration 1-20 s, silence ratio <= 0.35, RMS >= -40 dBFS, clipped fraction <= 0.001,
ASR WER <= 0.25, speaker cosine >= 0.55. Missing WER/similarity counts as a failure
(`--allow-missing-metrics` is debug-only). Review rejections in the expressive
categories before tightening: ASR WER penalises requested laughs/breaths.

## Reference clips

`reference/README.md` explains what to provide. `prepare_reference.py` resamples to
44.1 kHz, trims silence, fades, peak-normalises to -1 dBFS, picks a primary clip
(prefers a transcribed 8-20 s clip), and concatenates a `voicepack` (<= 60 s) for
Echo-TTS. A `<stem>.txt` transcript next to a clip enables VoxCPM2 "ultimate" cloning.

## Licensing / responsible use

- VoxCPM2 output: Apache-2.0. Echo-TTS output: CC-BY-NC-SA-4.0 (Fish S1-DAC
  decoder). A student trained on the Echo slice inherits non-commercial /
  share-alike obligations; seek legal advice or train commercially only on the
  VoxCPM2 portion.
- Reference samples are outputs of a proprietary voice service: confirm its terms
  allow building a derived voice model, and keep consent/terms on file.
- All corpus audio is synthetic. Do not use it to impersonate real people.

## Scaling

The pipeline is size-agnostic. After the pilot, add prompts (more categories,
longer turns, dialogue pairs), raise seeds, and re-run; `--shard-index` spreads
generation over GPUs and sessions, and export re-evaluates everything from sidecars.
