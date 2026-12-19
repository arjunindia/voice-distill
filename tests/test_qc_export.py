from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import silence, tone
from vdlib.audio import save_flac_atomic
from vdlib.common import PROJECT_ROOT, load_config, read_json_optional, read_jsonl, write_json_atomic, write_jsonl_atomic
from vdlib.qc import evaluate_checks

FILTER = {
    "min_duration_s": 1.0,
    "max_duration_s": 20.0,
    "max_silence_ratio": 0.35,
    "min_rms_dbfs": -40.0,
    "max_clipped_fraction": 0.001,
    "max_wer": 0.25,
    "min_similarity": 0.55,
}


def _score(duration=2.0, silence_ratio=0.2, rms=-20.0, clipped=0.0005, wer=0.1, sim=0.7):
    return {
        "signal": {"duration_s": duration, "silence_ratio": silence_ratio, "rms_dbfs": rms, "clipped_fraction": clipped},
        "asr": None if wer is None else {"wer": wer},
        "similarity": None if sim is None else {"centroid": sim},
    }


def test_evaluate_checks_passes_good_clip():
    ev = evaluate_checks({}, {}, _score(), FILTER)
    assert ev["passed"] is True and ev["reasons"] == [] and ev["missing"] == []
    assert all(v is True for v in ev["checks"].values())


def test_evaluate_checks_reports_each_failed_rule():
    ev = evaluate_checks({}, {}, _score(duration=0.5, silence_ratio=0.5, rms=-50.0, clipped=0.01, wer=0.5, sim=0.3), FILTER)
    assert ev["passed"] is False
    assert ev["reasons"] == ["duration_min", "silence_ratio", "rms", "clipping", "wer", "speaker_similarity"]
    assert ev["checks"]["duration_max"] is True  # 0.5 s is only failing the lower bound


def test_evaluate_checks_thresholds_are_inclusive():
    ev = evaluate_checks(
        {}, {},
        _score(duration=1.0, silence_ratio=0.35, rms=-40.0, clipped=0.001, wer=0.25, sim=0.55),
        FILTER,
    )
    assert ev["passed"] is True
    ev = evaluate_checks(
        {}, {},
        _score(duration=20.0, silence_ratio=0.35, rms=-40.0, clipped=0.001, wer=0.25, sim=0.55),
        FILTER,
    )
    assert ev["passed"] is True


def test_evaluate_checks_missing_metrics_fail_unless_debug_flag():
    ev = evaluate_checks({}, {}, _score(wer=None, sim=None), FILTER)
    assert ev["passed"] is False
    assert ev["reasons"] == ["wer_missing", "speaker_similarity_missing"]
    assert ev["missing"] == ["wer", "speaker_similarity"]
    assert ev["checks"]["wer"] is None

    ev = evaluate_checks({}, {}, _score(wer=None, sim=None), FILTER, allow_missing_metrics=True)
    assert ev["passed"] is True and ev["reasons"] == []
    assert ev["missing"] == ["wer", "speaker_similarity"] and ev["checks"]["wer"] is None


# --------------------------------------------------------------------------- #
# End-to-end (CPU-only, no model downloads): generate sidecars -> score
# (--skip-asr --skip-spk --skip-f0) -> export corpus + card.
# --------------------------------------------------------------------------- #

def _manifest_row(cfg, cid, teacher, text, category, style, split="train"):
    prefix = cfg["styles"].get(style, "") if style else ""
    return {
        "clip_id": cid, "teacher": teacher, "pid": f"pid_{cid}", "split": split,
        "category": category, "style": style, "style_prefix": prefix or None,
        "text": text,
        "teacher_input": f"[S1] {text}" if teacher == "echo" else (prefix + text),
        "seed": 1 if teacher == "echo" else 0,
        "params": {"dummy": True},
    }


def _fake_generated(out: Path, teacher: str, cid: str, wav: np.ndarray, sr: int):
    raw_rel = f"raw/{teacher}/{cid}.flac"
    save_flac_atomic(out / raw_rel, wav, sr)
    write_json_atomic(out / "status" / teacher / f"{cid}.json", {
        "clip_id": cid, "teacher": teacher, "status": "ok", "raw_path": raw_rel,
        "native_sr": sr, "duration_s": round(wav.size / sr, 4), "actual_seed": 0,
        "reference": {"name": "primary", "clip_id": "target", "rel_path": "reference/processed/clips/target.flac",
                      "mode": "reference", "transcript_used": False},
        "mode": "reference", "elapsed_s": 1.25, "generated_at": 1700000000,
    })


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    res = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert res.returncode == 0, f"{script} failed\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return res


def test_score_export_end_to_end(tmp_path):
    cfg = load_config()
    config = str(PROJECT_ROOT / "configs" / "corpus_v1.yaml")
    out = tmp_path / "out"
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        _manifest_row(cfg, "v2-good", "voxcpm2", "Hello there, friend!", "anime_banter", "playful"),
        _manifest_row(cfg, "v2-silent", "voxcpm2", "This one is silent.", "casual_chat", None, split="val"),
        _manifest_row(cfg, "ec-good", "echo", "Wait, what? That is impossible!", "eventful_reactions", None),
        _manifest_row(cfg, "v2-pending", "voxcpm2", "Not generated yet.", "game_rpg", "smug", split="val"),
    ]
    write_jsonl_atomic(manifest, rows)

    sr48 = 48000
    _fake_generated(out, "voxcpm2", "v2-good",
                    np.concatenate([silence(sr48, 0.2), tone(sr48, 1.6, amp=0.25), silence(sr48, 0.4)]), sr48)
    _fake_generated(out, "voxcpm2", "v2-silent", tone(sr48, 1.5, amp=0.0001), sr48)
    _fake_generated(out, "echo", "ec-good",
                    np.concatenate([silence(44100, 0.15), tone(44100, 1.2, amp=0.3, freq=180.0), silence(44100, 0.3)]), 44100)

    # --- scoring (no heavy models) ---
    res = _run("score_clips.py", "--manifest", str(manifest), "--out", str(out), "--config", config,
               "--skip-asr", "--skip-spk", "--skip-f0")
    assert "pending=3" in res.stdout and "waiting_for_generation=1" in res.stdout
    for cid in ("v2-good", "v2-silent", "ec-good"):
        sc = read_json_optional(out / "scores" / f"{cid}.json")
        assert sc and sc["status"] == "ok"
        assert sc["asr"] is None and sc["similarity"] is None and sc["f0"] is None
        assert "energy_std_db" in sc["energy"]
    assert read_json_optional(out / "scores" / "v2-pending.json") is None
    good = read_json_optional(out / "scores" / "v2-good.json")
    assert good["native_sr"] == 48000
    assert 1.62 <= good["signal"]["duration_s"] <= 1.8
    assert -15.6 <= good["signal"]["rms_dbfs"] <= -14.5  # 0.25/sqrt(2) ~= -15.05 dBFS
    assert good["raw_signal"]["duration_s"] == pytest.approx(2.2, abs=0.01)
    assert good["contours"] == "contours/v2-good.npz"
    assert good["scoring"]["contours"] is True
    assert good["scoring"]["asr_backend"] == "none"
    contour = np.load(out / "contours" / "v2-good.npz")
    assert {"energy_db", "hop_s", "sample_rate"} <= set(contour.files)
    assert "f0_hz" not in contour.files  # --skip-f0
    assert contour["energy_db"].dtype == np.float16
    assert float(contour["hop_s"]) == pytest.approx(0.02)
    silent = read_json_optional(out / "scores" / "v2-silent.json")
    assert silent["signal"]["rms_dbfs"] < -70.0 and silent["signal"]["silence_ratio"] > 0.9

    # Rescoring is a no-op thanks to sidecar resume.
    res = _run("score_clips.py", "--manifest", str(manifest), "--out", str(out), "--config", config,
               "--skip-asr", "--skip-spk", "--skip-f0")
    assert "pending=0" in res.stdout and "skipped_ok=3" in res.stdout

    # --- strict export: WER/similarity missing => clips are rejected, nothing passes ---
    _run("export_corpus.py", "--manifests", str(manifest), "--out", str(out), "--config", config)
    assert read_jsonl(out / "corpus_v1.jsonl") == []
    rej = read_jsonl(out / "rejected_corpus_v1.jsonl")
    assert len(rej) == 3
    for r in rej:
        assert "wer_missing" in r["reasons"] and "speaker_similarity_missing" in r["reasons"]
    summary = json.loads((out / "corpus_v1.summary.json").read_text(encoding="utf-8"))
    assert summary["funnel"] == {
        "manifest_clips": 4, "gen_ok": 3, "gen_pending": 1, "gen_failed": 0,
        "score_ok": 3, "score_pending": 0, "score_failed": 0,
        "rejected_by_filter": 3, "passed": 0,
    }

    # --- debug export with --allow-missing-metrics: real signal filters still apply ---
    _run("export_corpus.py", "--manifests", str(manifest), "--out", str(out), "--config", config,
         "--allow-missing-metrics")
    corpus = read_jsonl(out / "corpus_v1.jsonl")
    assert [r["id"] for r in corpus] == ["v2-good", "ec-good"]
    rejected = read_jsonl(out / "rejected_corpus_v1.jsonl")
    assert [r["id"] for r in rejected] == ["v2-silent"]
    assert "rms" in rejected[0]["reasons"] and "silence_ratio" in rejected[0]["reasons"]

    for r, raw_sr, dur_lo, dur_hi in ((corpus[0], 48000, 1.62, 1.8), (corpus[1], 44100, 1.25, 1.42)):
        audio_path = out / r["audio"]
        assert r["audio"].startswith("canonical/") and audio_path.exists()
        info = sf.info(str(audio_path))
        assert (info.samplerate, info.channels, info.subtype) == (44100, 1, "PCM_16")
        assert info.frames == r["samples"]
        assert dur_lo <= r["duration_s"] <= dur_hi
        assert abs(r["duration_s"] * 44100 - r["samples"]) <= 2
        assert (r["sample_rate"], r["channels"], r["encoding"]) == (44100, 1, "FLAC/PCM_16")
        assert r["metrics"]["native_sr"] == raw_sr
        assert r["metrics"]["wer"] is None and r["metrics"]["spk_sim"] is None
        assert r["metrics"]["raw_duration_s"] is not None
        assert r["checks"]["wer"] is None and r["checks"]["duration_min"] is True
        assert r["reference"]["name"] == "primary" and r["reference"]["mode"] == "reference"
        assert r["generation"]["raw_audio"] == f"raw/{r['teacher']}/{r['id']}.flac"
        assert r["contours"] == f"contours/{r['id']}.npz"
    assert corpus[0]["license"].startswith("Apache-2.0")
    assert corpus[1]["license"] == "CC-BY-NC-SA-4.0 (Echo-TTS output)"
    assert corpus[0]["teacher_input"] == "(playful, teasing tone)Hello there, friend!"
    assert corpus[1]["teacher_input"].startswith("[S1] ")

    summary = json.loads((out / "corpus_v1.summary.json").read_text(encoding="utf-8"))
    assert summary["clips"] == 2
    assert summary["clips_by_teacher"] == {"echo": 1, "voxcpm2": 1}
    assert summary["clips_by_split"] == {"train": 2}
    assert summary["hours_by_teacher"]["voxcpm2"] == pytest.approx(corpus[0]["duration_s"] / 3600.0, abs=1e-4)
    assert summary["funnel"]["gen_ok"] == 3 and summary["funnel"]["gen_pending"] == 1
    assert summary["funnel"]["score_ok"] == 3 and summary["funnel"]["passed"] == 2
    assert summary["funnel"]["rejected_by_filter"] == 1
    assert summary["reject_reasons"] == {"rms": 1, "silence_ratio": 1}
    assert 0.0 < summary["target_progress"]["total"] < 0.01
    assert summary["metrics"]["rms_dbfs"]["n"] == 2
    assert summary["metrics"]["wer"] is None
    assert summary["unique_texts"] == 2

    card = (out / "CORPUS_CARD.md").read_text(encoding="utf-8")
    for needle in ("# Corpus Card", "## Filtering funnel", "## QC thresholds", "Apache-2.0", "CC-BY-NC-SA",
                   "`corpus_v1.jsonl`", "`rejected_corpus_v1.jsonl`", "voxcpm2", "echo"):
        assert needle in card, f"missing from card: {needle}"

    # --- reuse + prune ---
    orphan = out / "canonical" / "orphan.flac"
    save_flac_atomic(orphan, tone(44100, 0.2), 44100)
    _run("export_corpus.py", "--manifests", str(manifest), "--out", str(out), "--config", config,
         "--allow-missing-metrics", "--reuse-audio", "--prune-canonical")
    assert not orphan.exists()
    assert (out / "canonical" / "v2-good.flac").exists() and (out / "canonical" / "ec-good.flac").exists()
    assert [r["id"] for r in read_jsonl(out / "corpus_v1.jsonl")] == ["v2-good", "ec-good"]
