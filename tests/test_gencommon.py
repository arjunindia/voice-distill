from __future__ import annotations

from pathlib import Path

from helpers import tone
from vdlib.audio import save_flac_atomic
from vdlib.common import read_json_optional
from vdlib.gencommon import run_generation


def _rows(n):
    return [{"clip_id": f"c{i}", "seed": i} for i in range(n)]


def _fake(calls, fail_ids=(), write=True):
    fail_ids = set(fail_ids)

    def synth(row, raw_path):
        calls.append(row["clip_id"])
        if row["clip_id"] in fail_ids:
            raise RuntimeError("boom")
        if write:
            save_flac_atomic(raw_path, tone(44100, 0.1), 44100)
        return {"native_sr": 44100, "duration_s": 0.1, "actual_seed": row["seed"]}

    return synth


def _status(out, teacher, cid):
    return read_json_optional(Path(out) / "status" / teacher / f"{cid}.json")


def test_resume_skips_ok_and_failed_then_retries_failed(tmp_path):
    rows = _rows(4)
    calls: list[str] = []
    fail = {"c1"}

    s1 = run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(calls, fail), log_every=0)
    assert (s1["selected"], s1["pending"], s1["attempted"], s1["ok"], s1["failed"], s1["remaining_pending"]) == (4, 4, 4, 3, 1, 0)
    assert sorted(calls) == ["c0", "c1", "c2", "c3"]
    st = _status(tmp_path, "fake", "c1")
    assert st["status"] == "failed" and "boom" in st["error"] and "traceback" in st
    assert not (tmp_path / "raw" / "fake" / "c1.flac").exists()
    for cid in ("c0", "c2", "c3"):
        st = _status(tmp_path, "fake", cid)
        assert st["status"] == "ok" and st["raw_path"] == f"raw/fake/{cid}.flac"
        assert st["duration_s"] == 0.1 and st["actual_seed"] == int(cid[1:])
        assert (tmp_path / st["raw_path"]).exists()

    # Re-run: ok clips are skipped and the failed clip is skipped (no retry flag).
    calls.clear()
    s2 = run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(calls, fail), log_every=0)
    assert (s2["skipped_ok"], s2["skipped_failed"], s2["pending"], s2["attempted"]) == (3, 1, 0, 0)
    assert calls == []

    # retry_failed retries only the failed clip.
    calls.clear()
    s3 = run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(calls, fail),
                        retry_failed=True, log_every=0)
    assert (s3["pending"], s3["attempted"], s3["failed"]) == (1, 1, 1)
    assert calls == ["c1"]

    # Once the transient error disappears, retry_failed succeeds.
    calls.clear()
    fail.clear()
    s4 = run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(calls, fail),
                        retry_failed=True, log_every=0)
    assert (s4["pending"], s4["ok"], s4["failed"]) == (1, 1, 0)
    assert calls == ["c1"]
    assert _status(tmp_path, "fake", "c1")["status"] == "ok"
    assert (tmp_path / "raw" / "fake" / "c1.flac").exists()


def test_overwrite_regenerates_everything(tmp_path):
    rows = _rows(2)
    calls: list[str] = []
    run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(calls), log_every=0)
    calls.clear()
    s = run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(calls), overwrite=True, log_every=0)
    assert (s["skipped_ok"], s["pending"], s["ok"]) == (0, 2, 2)
    assert sorted(calls) == ["c0", "c1"]


def test_limit_counts_attempts_and_leaves_remaining_pending(tmp_path):
    rows = _rows(5)
    calls: list[str] = []
    s1 = run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(calls), limit=2, log_every=0)
    assert (s1["selected"], s1["pending"], s1["planned"], s1["attempted"], s1["ok"], s1["remaining_pending"]) == (5, 5, 2, 2, 2, 3)
    calls.clear()
    s2 = run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(calls), limit=2, log_every=0)
    assert (s2["skipped_ok"], s2["pending"], s2["planned"], s2["attempted"], s2["ok"], s2["remaining_pending"]) == (2, 3, 2, 2, 2, 1)
    assert calls == ["c2", "c3"]
    calls.clear()
    s3 = run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(calls), limit=2, log_every=0)
    assert (s3["skipped_ok"], s3["pending"], s3["planned"], s3["attempted"], s3["ok"], s3["remaining_pending"]) == (4, 1, 1, 1, 1, 0)


def test_shards_partition_rows_without_overlap(tmp_path):
    rows = _rows(5)
    c0: list[str] = []
    s0 = run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(c0),
                        shard_index=0, num_shards=2, log_every=0)
    c1: list[str] = []
    s1 = run_generation(rows, teacher="fake", out_dir=tmp_path, synthesize=_fake(c1),
                        shard_index=1, num_shards=2, log_every=0)
    assert (s0["selected"], s0["ok"], c0) == (3, 3, ["c0", "c2", "c4"])
    assert (s1["selected"], s1["ok"], c1) == (2, 2, ["c1", "c3"])
    assert sorted(p.stem for p in (tmp_path / "raw" / "fake").glob("*.flac")) == ["c0", "c1", "c2", "c3", "c4"]


def test_dry_run_does_not_call_synth_or_write_clips(tmp_path):
    s = run_generation(_rows(3), teacher="fake", out_dir=tmp_path, synthesize=None, limit=2, dry_run=True, log_every=0)
    assert (s["pending"], s["planned"], s["attempted"], s["ok"], s["dry_run"]) == (3, 2, 0, 0, True)
    assert list((tmp_path / "raw" / "fake").glob("*.flac")) == []
    assert list((tmp_path / "status" / "fake").glob("*.json")) == []


def test_synth_that_writes_nothing_is_recorded_as_failure(tmp_path):
    calls: list[str] = []
    s = run_generation(_rows(1), teacher="fake", out_dir=tmp_path, synthesize=_fake(calls, write=False), log_every=0)
    assert (s["ok"], s["failed"]) == (0, 1)
    st = _status(tmp_path, "fake", "c0")
    assert st["status"] == "failed" and "did not write" in st["error"]
