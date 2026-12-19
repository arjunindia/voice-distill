# Reference audio for the target voice

Drop the samples of the target voice (the proprietary voice-designer service) in `reference/raw/`.

## What to provide

- Audio files: `*.wav`, `*.flac`, `*.mp3`, `*.ogg` — ideally **native-quality downloads**, not re-encoded or screen-recorded.
- **One voice only**, no music, no background noise, no overlapping speech.
- Prefer **several different utterances** covering neutral plus expressive delivery (if the designer can generate those), and at least one clean clip of **8–20 s**. Total 30–120 s is plenty; short individual clips are fine.
- Optional but valuable: a matching transcript file next to each clip, same basename with `.txt`
  (`sample1.wav` + `sample1.txt`). This unlocks VoxCPM2's "ultimate cloning" mode (reference + exact transcript),
  which calibrates better than reference-only cloning.
- If you have them, the original service's prompt/style settings used for each sample are useful metadata — put them
  in `notes.md` in this folder.

## Then run

```sh
uv run python scripts/prepare_reference.py
```

This writes cleaned 44.1 kHz FLAC copies into `reference/processed/`, trims silence, concatenates a `voicepack`
(reference for Echo-TTS), and creates `reference/processed/index.json`.

Useful flags:

- `--primary <stem>` picks which clip is the primary reference (default: auto, preferring a transcribed 8-20 s clip).
- `--voicepack-seconds 60` caps the Echo voicepack length.
- `--no-normalize` keeps the clips' original level (default peak-normalises to -1 dBFS).

## Rights check (do this once)

The samples come from a proprietary TTS service. Before using them as a cloning reference and training target,
confirm that the service's terms allow using its outputs to build/derive a voice model. If they don't, the fallback
is to pick a voice the teacher can design natively (`VoxCPM2` voice design) — still a single fixed voice, just not
the proprietary one.
