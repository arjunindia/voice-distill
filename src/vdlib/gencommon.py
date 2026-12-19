"""Teacher-agnostic generation runner: sharding, resume, atomic per-clip status."""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any, Callable, Sequence

from .common import read_json_optional, shard_select, write_json_atomic


def run_generation(
    rows: Sequence[dict[str, Any]],
    *,
    teacher: str,
    out_dir: str | Path,
    synthesize: Callable[[dict[str, Any], Path], dict[str, Any] | None],
    overwrite: bool = False,
    retry_failed: bool = False,
    limit: int | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    log_every: int = 10,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run ``synthesize(row, raw_path)`` for pending clips in a manifest.

    Resumability is per clip: ``out/status/<teacher>/<clip_id>.json`` is the
    source of truth. A clip is skipped when its status is ``ok`` and the raw
    audio exists; ``failed`` clips are skipped unless ``retry_failed``.
    ``overwrite`` re-runs every selected clip (ok or failed).
    """
    out_dir = Path(out_dir)
    raw_dir = out_dir / "raw" / teacher
    status_dir = out_dir / "status" / teacher
    raw_dir.mkdir(parents=True, exist_ok=True)
    status_dir.mkdir(parents=True, exist_ok=True)

    selected = shard_select(rows, shard_index, num_shards)
    pending: list[dict[str, Any]] = []
    skipped_ok = 0
    skipped_failed = 0
    for row in selected:
        cid = row["clip_id"]
        raw_path = raw_dir / f"{cid}.flac"
        status = None if overwrite else read_json_optional(status_dir / f"{cid}.json")
        if status and not overwrite:
            if status.get("status") == "ok" and raw_path.exists():
                skipped_ok += 1
                continue
            if status.get("status") == "failed" and not retry_failed:
                skipped_failed += 1
                continue
        pending.append(row)
    pending_all = pending
    if limit is not None:
        pending = pending[: max(0, int(limit))]

    summary: dict[str, Any] = {
        "teacher": teacher,
        "shard_index": shard_index,
        "num_shards": num_shards,
        "total_rows": len(rows),
        "selected": len(selected),
        "skipped_ok": skipped_ok,
        "skipped_failed": skipped_failed,
        "pending": len(pending_all),
        "planned": len(pending),
        "attempted": 0,
        "ok": 0,
        "failed": 0,
        "remaining_pending": len(pending_all),
        "elapsed_s": 0.0,
        "dry_run": bool(dry_run),
    }
    if dry_run:
        hint = " (all remaining clips failed; rerun with --retry-failed)" if (not pending_all and skipped_failed) else ""
        print(
            f"[{teacher}] dry-run shard {shard_index}/{num_shards}: selected={len(selected)} "
            f"pending={len(pending_all)} planned={len(pending)} skipped_ok={skipped_ok} "
            f"skipped_failed={skipped_failed}{hint}",
            flush=True,
        )
        return summary

    t_start = time.time()
    n_ok = 0
    n_fail = 0
    for i, row in enumerate(pending, 1):
        cid = row["clip_id"]
        raw_path = raw_dir / f"{cid}.flac"
        status_path = status_dir / f"{cid}.json"
        t0 = time.time()
        try:
            if raw_path.exists():
                raw_path.unlink()
            info = synthesize(row, raw_path) or {}
            if not raw_path.exists() or raw_path.stat().st_size == 0:
                raise RuntimeError("synthesize() did not write the raw audio file")
            rec: dict[str, Any] = {
                "clip_id": cid,
                "teacher": teacher,
                "status": "ok",
                "raw_path": f"raw/{teacher}/{cid}.flac",
                "elapsed_s": round(time.time() - t0, 3),
                "generated_at": int(time.time()),
            }
            rec.update(info)
            write_json_atomic(status_path, rec)
            n_ok += 1
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001 - one bad clip must not kill the batch
            if raw_path.exists():
                try:
                    raw_path.unlink()
                except OSError:
                    pass
            rec = {
                "clip_id": cid,
                "teacher": teacher,
                "status": "failed",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(limit=6),
                "elapsed_s": round(time.time() - t0, 3),
                "generated_at": int(time.time()),
            }
            write_json_atomic(status_path, rec)
            n_fail += 1
            print(f"[{teacher}] FAIL {cid}: {rec['error']}", flush=True)

        if (log_every and (i % log_every == 0 or i == len(pending))) or i == len(pending):
            elapsed = time.time() - t_start
            rate = i / max(elapsed, 1e-9)
            eta = (len(pending) - i) / max(rate, 1e-9)
            last = ""
            if rec.get("status") == "ok":
                last = f"dur={rec.get('duration_s', '?')}s last={cid}"
            print(
                f"[{teacher} shard {shard_index}/{num_shards}] {i}/{len(pending)} "
                f"ok={n_ok} fail={n_fail} elapsed={elapsed:.0f}s eta={eta:.0f}s {last}".rstrip(),
                flush=True,
            )

    summary.update({
        "attempted": n_ok + n_fail,
        "ok": n_ok,
        "failed": n_fail,
        "remaining_pending": len(pending_all) - (n_ok + n_fail),
        "elapsed_s": round(time.time() - t_start, 1),
    })
    print(
        f"[{teacher}] done shard {shard_index}/{num_shards}: ok={n_ok} failed={n_fail} "
        f"skipped_ok={skipped_ok} skipped_failed={skipped_failed} elapsed={summary['elapsed_s']}s",
        flush=True,
    )
    return summary
