"""Shared config, JSON/JSONL, and reference-book helpers (stdlib + PyYAML only)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else PROJECT_ROOT / "configs" / "corpus_v1.yaml"
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{p}: config must be a mapping")
    return cfg


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
    return rows


def write_jsonl_atomic(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_json_optional(path: str | Path) -> Any | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def write_json_atomic(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def rel_or_abs(path: str | Path, root: str | Path = PROJECT_ROOT) -> str:
    """Path relative to the project root when possible, otherwise absolute (POSIX slashes)."""
    path = Path(path).resolve()
    root = Path(root).resolve()
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:  # different drives on Windows
        return path.as_posix()


def resolve_path(rel: str | Path, root: str | Path = PROJECT_ROOT) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else Path(root) / p


def package_version(name: str) -> str | None:
    """Installed version of a package, or None (for provenance sidecars)."""
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def shard_select(rows: Sequence[dict[str, Any]], shard_index: int, num_shards: int) -> list[dict[str, Any]]:
    if num_shards < 1 or shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"invalid shard: index={shard_index}, num_shards={num_shards}")
    return [row for i, row in enumerate(rows) if i % num_shards == shard_index]


class ReferenceBook:
    """Reads ``reference/processed/index.json`` written by prepare_reference.py.

    Valid reference names: ``primary``, ``voicepack``, or any processed clip id.
    """

    def __init__(self, root: str | Path = PROJECT_ROOT, ref_dir: str = "reference"):
        self.root = Path(root)
        self.processed_dir = resolve_path(ref_dir, self.root) / "processed"
        self.index = read_json_optional(self.processed_dir / "index.json")
        if not self.index:
            raise FileNotFoundError(
                f"reference index not found: {self.processed_dir / 'index.json'}. "
                "Put target-voice clips in reference/raw/ and run scripts/prepare_reference.py"
            )

    def valid_names(self) -> list[str]:
        return ["primary", "voicepack"] + [c["clip_id"] for c in self.index.get("clips", [])]

    def entry(self, name: str) -> dict[str, Any]:
        if name == "primary":
            p = self.index["primary"]
            return {
                "name": "primary", "clip_id": p["clip_id"], "rel_path": p["path"],
                "transcript": p.get("transcript"), "duration_s": p.get("duration_s"),
            }
        if name == "voicepack":
            v = self.index["voicepack"]
            return {
                "name": "voicepack", "clip_id": "voicepack", "rel_path": v["path"],
                "transcript": None, "duration_s": v.get("duration_s"),
            }
        for c in self.index.get("clips", []):
            if c["clip_id"] == name or name == f"clip:{c['clip_id']}":
                return {
                    "name": name, "clip_id": c["clip_id"], "rel_path": c["path"],
                    "transcript": c.get("transcript"), "duration_s": c.get("duration_s"),
                }
        raise ValueError(f"unknown reference '{name}'; valid names: {', '.join(self.valid_names())}")

    def get(self, name: str) -> dict[str, Any]:
        e = self.entry(name)
        path = resolve_path(e["rel_path"], self.root)
        if not path.exists():
            raise FileNotFoundError(f"reference audio missing: {path} (rerun scripts/prepare_reference.py)")
        e["path"] = path
        return e

    def ref_record(self, name: str, mode: str, transcript_used: bool) -> dict[str, Any]:
        e = self.entry(name)
        return {
            "name": e["name"], "clip_id": e["clip_id"], "rel_path": e["rel_path"],
            "mode": mode, "transcript_used": bool(transcript_used),
        }
