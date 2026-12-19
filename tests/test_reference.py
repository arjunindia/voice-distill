from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

import prepare_reference
from helpers import silence, tone
from vdlib.common import ReferenceBook


def _write_raw(raw, name, sr, lead, body, trail, freq=220.0, fmt="WAV"):
    raw.mkdir(parents=True, exist_ok=True)
    x = np.concatenate([silence(sr, lead), tone(sr, body, freq=freq, amp=0.4), silence(sr, trail)])
    sf.write(raw / name, x, sr, format=fmt, subtype="PCM_16")


def test_build_reference_cleans_clips_builds_pack_and_index(tmp_path):
    raw = tmp_path / "reference" / "raw"
    out = tmp_path / "reference" / "processed"
    _write_raw(raw, "alpha.wav", 48000, 0.3, 1.5, 0.3, freq=220.0)
    _write_raw(raw, "beta.flac", 44100, 0.25, 2.0, 0.25, freq=330.0, fmt="FLAC")
    (raw / "beta.txt").write_text("  Hello there.\nThis is   the reference clip. \n", encoding="utf-8")

    index = prepare_reference.build_reference(raw, out, root=tmp_path, voicepack_s=10.0)

    assert index["sample_rate"] == 44100
    assert [c["clip_id"] for c in index["clips"]] == ["alpha", "beta"]
    by_id = {c["clip_id"]: c for c in index["clips"]}
    assert by_id["alpha"]["transcript"] is None
    assert by_id["beta"]["transcript"] == "Hello there. This is the reference clip."
    assert by_id["beta"]["transcript_source"] == "beta.txt"
    assert by_id["alpha"]["raw_sample_rate"] == 48000
    assert by_id["beta"]["raw_sample_rate"] == 44100
    assert 1.5 <= by_id["alpha"]["duration_s"] <= 1.72
    assert 2.0 <= by_id["beta"]["duration_s"] <= 2.25

    for cid in ("alpha", "beta"):
        f = out / "clips" / f"{cid}.flac"
        info = sf.info(str(f))
        assert (info.samplerate, info.channels, info.subtype) == (44100, 1, "PCM_16")
        y, fs = sf.read(str(f), dtype="float32")
        assert abs(float(np.max(np.abs(y))) - 0.8913) < 0.01  # -1 dBFS peak

    # Auto primary prefers the clip with a transcript.
    assert index["primary"]["clip_id"] == "beta"
    assert index["primary"]["selection"] == "auto"
    assert index["primary"]["has_transcript"] is True

    # Voicepack starts with the primary clip, then adds other whole clips.
    vp = index["voicepack"]
    assert vp["clip_ids"] == ["beta", "alpha"]
    assert (out / "voicepack.flac").exists()
    assert 3.8 <= vp["duration_s"] <= 4.2
    assert vp["path"] == "reference/processed/voicepack.flac"

    # Index is consumable through ReferenceBook.
    book = ReferenceBook(root=tmp_path)
    assert book.get("primary")["clip_id"] == "beta"
    assert book.get("voicepack")["path"].name == "voicepack.flac"
    assert book.get("alpha")["path"].name == "alpha.flac"
    rec = book.ref_record("primary", "ultimate", transcript_used=True)
    assert rec == {
        "name": "primary", "clip_id": "beta",
        "rel_path": "reference/processed/clips/beta.flac",
        "mode": "ultimate", "transcript_used": True,
    }
    with pytest.raises(ValueError, match="unknown reference"):
        book.get("nope")


def test_explicit_primary_and_voicepack_cap(tmp_path):
    raw = tmp_path / "reference" / "raw"
    out = tmp_path / "reference" / "processed"
    _write_raw(raw, "alpha.wav", 48000, 0.2, 1.5, 0.2)
    _write_raw(raw, "beta.wav", 48000, 0.2, 2.0, 0.2)
    (raw / "beta.txt").write_text("beta transcript", encoding="utf-8")

    index = prepare_reference.build_reference(raw, out, root=tmp_path, primary="alpha", voicepack_s=1.5)

    assert index["primary"]["clip_id"] == "alpha"
    assert index["primary"]["selection"] == "explicit"
    assert index["primary"]["has_transcript"] is False
    vp = index["voicepack"]
    assert vp["clip_ids"] == ["alpha"]
    assert 1.45 <= vp["duration_s"] <= 1.51  # primary truncated to the pack cap


def test_empty_raw_dir_and_id_collision_are_clear_errors(tmp_path):
    raw = tmp_path / "raw_empty"
    raw.mkdir()
    with pytest.raises(SystemExit, match="no audio files"):
        prepare_reference.build_reference(raw, tmp_path / "out", root=tmp_path)

    raw2 = tmp_path / "raw_collision"
    _write_raw(raw2, "foo bar.wav", 44100, 0.1, 0.8, 0.1)
    _write_raw(raw2, "foo-bar.wav", 44100, 0.1, 0.8, 0.1)
    with pytest.raises(SystemExit, match="clip id collision"):
        prepare_reference.build_reference(raw2, tmp_path / "out2", root=tmp_path)


def test_missing_reference_index_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_reference.py"):
        ReferenceBook(root=tmp_path / "nothing-here")
