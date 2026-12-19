"""Quality-control checks, corpus summary statistics, and corpus card rendering."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

FUNNEL_KEYS = (
    "manifest_clips",
    "gen_ok",
    "gen_pending",
    "gen_failed",
    "score_ok",
    "score_pending",
    "score_failed",
    "rejected_by_filter",
    "passed",
)

_REASON_LABELS = {
    "duration_min": "too short",
    "duration_max": "too long",
    "silence_ratio": "too much silence",
    "rms": "too quiet",
    "clipping": "clipping",
    "wer": "ASR WER too high",
    "speaker_similarity": "speaker similarity too low",
}

_METRIC_KEYS = (
    "wer",
    "spk_sim",
    "spk_sim_primary",
    "utmos",
    "f0_median_hz",
    "f0_std_st",
    "f0_range_st",
    "f0_voiced_fraction",
    "energy_std_db",
    "energy_p10_p90_db",
    "rms_dbfs",
    "speech_rate_wps",
    "asr_wps",
    "speech_ratio",
    "pause_count",
    "pause_total_s",
    "pause_max_s",
)

_METRIC_LABELS = {
    "wer": "WER (ASR vs prompt, lower is better)",
    "spk_sim": "Speaker similarity to target centroid",
    "spk_sim_primary": "Speaker similarity to primary reference",
    "utmos": "UTMOS (naturalness, 1-5)",
    "f0_median_hz": "Median F0 (Hz)",
    "f0_std_st": "F0 std (semitones)",
    "f0_range_st": "F0 p10-p90 range (semitones)",
    "f0_voiced_fraction": "Voiced fraction",
    "energy_std_db": "Energy std (dB, active 20 ms frames)",
    "energy_p10_p90_db": "Energy p10-p90 range (dB)",
    "rms_dbfs": "RMS (dBFS)",
    "speech_rate_wps": "Speech rate (words/s)",
    "asr_wps": "ASR word rate (words/s, from timestamps)",
    "speech_ratio": "Speech time / span (from timestamps)",
    "pause_count": "Pauses >= 150 ms",
    "pause_total_s": "Total pause time (s)",
    "pause_max_s": "Longest pause (s)",
}


def _num(d: Any, key: str) -> float | None:
    if not isinstance(d, dict):
        return None
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def evaluate_checks(
    row: dict[str, Any],
    gen: dict[str, Any],
    score: dict[str, Any],
    filter_cfg: dict[str, Any],
    allow_missing_metrics: bool = False,
) -> dict[str, Any]:
    """Evaluate hard filters on one scored clip.

    Returns ``{"checks": {name: bool|None}, "reasons": [...], "missing": [...], "passed": bool}``.
    A missing metric fails its check unless ``allow_missing_metrics`` is set
    (debug only); then it is recorded as ``None`` and listed in ``missing``.
    """
    sig = score.get("signal") if isinstance(score, dict) else {}
    asr = score.get("asr") if isinstance(score, dict) else {}
    sim = score.get("similarity") if isinstance(score, dict) else {}

    rules: list[tuple[str, float | None, float, str]] = [
        ("duration_min", _num(sig, "duration_s"), float(filter_cfg["min_duration_s"]), ">="),
        ("duration_max", _num(sig, "duration_s"), float(filter_cfg["max_duration_s"]), "<="),
        ("silence_ratio", _num(sig, "silence_ratio"), float(filter_cfg["max_silence_ratio"]), "<="),
        ("rms", _num(sig, "rms_dbfs"), float(filter_cfg["min_rms_dbfs"]), ">="),
        ("clipping", _num(sig, "clipped_fraction"), float(filter_cfg["max_clipped_fraction"]), "<="),
        ("wer", _num(asr, "wer"), float(filter_cfg["max_wer"]), "<="),
        ("speaker_similarity", _num(sim, "centroid"), float(filter_cfg["min_similarity"]), ">="),
    ]
    checks: dict[str, bool | None] = {}
    reasons: list[str] = []
    missing: list[str] = []
    for name, value, threshold, op in rules:
        if value is None:
            checks[name] = None
            missing.append(name)
            if not allow_missing_metrics:
                reasons.append(f"{name}_missing")
            continue
        ok = value >= threshold if op == ">=" else value <= threshold
        checks[name] = bool(ok)
        if not ok:
            reasons.append(name)
    return {"checks": checks, "reasons": reasons, "missing": missing, "passed": not reasons}


def _count(rows: Iterable[dict[str, Any]], key) -> dict[str, int]:
    c = Counter(key(r) for r in rows)
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0]))))


def _hours(rows: Iterable[dict[str, Any]]) -> float:
    return round(sum(float(r.get("duration_s") or 0.0) for r in rows) / 3600.0, 4)


def _hours_by(rows: Sequence[dict[str, Any]], key) -> dict[str, float]:
    acc: dict[str, float] = defaultdict(float)
    for r in rows:
        acc[str(key(r))] += float(r.get("duration_s") or 0.0)
    return {k: round(v / 3600.0, 4) for k, v in sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))}


def _value_stats(values: list[float]) -> dict[str, float | int] | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 4),
        "median": round(float(np.median(a)), 4),
        "p10": round(float(np.percentile(a, 10)), 4),
        "p90": round(float(np.percentile(a, 90)), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
    }


def _ratio(hours: float, target: float | None) -> float | None:
    if not target:
        return None
    return round(hours / float(target), 4)


def summarize_corpus(
    rows: Sequence[dict[str, Any]],
    rejected: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
    funnel: dict[str, int],
) -> dict[str, Any]:
    """Build the corpus summary JSON (all fields derived from passed rows + funnel)."""
    targets = cfg.get("targets", {}) or {}
    hours_total = _hours(rows)
    hours_teacher = _hours_by(rows, lambda r: r.get("teacher") or "unknown")
    clips_teacher = _count(rows, lambda r: r.get("teacher") or "unknown")
    hours_category = _hours_by(rows, lambda r: r.get("category") or "unknown")
    clips_category = _count(rows, lambda r: r.get("category") or "unknown")
    hours_style = _hours_by(rows, lambda r: r.get("style") or "unstyled")
    clips_style = _count(rows, lambda r: r.get("style") or "unstyled")
    hours_split = _hours_by(rows, lambda r: r.get("split") or "train")
    clips_split = _count(rows, lambda r: r.get("split") or "train")

    metrics: dict[str, Any] = {}
    for k in _METRIC_KEYS:
        vals = [r.get("metrics", {}).get(k) for r in rows]
        metrics[k] = _value_stats([v for v in vals if v is not None])

    reject_reasons = Counter()
    reject_by_teacher: dict[str, Counter] = defaultdict(Counter)
    for r in rejected:
        for reason in r.get("reasons", []):
            reject_reasons[reason] += 1
            reject_by_teacher[str(r.get("teacher"))][reason] += 1

    full_funnel = {k: int(funnel.get(k, 0)) for k in FUNNEL_KEYS}
    return {
        "name": cfg.get("name", "corpus"),
        "clips": len(rows),
        "hours": hours_total,
        "clips_by_teacher": clips_teacher,
        "hours_by_teacher": hours_teacher,
        "clips_by_category": clips_category,
        "hours_by_category": hours_category,
        "clips_by_style": clips_style,
        "hours_by_style": hours_style,
        "clips_by_split": clips_split,
        "hours_by_split": hours_split,
        "clips_by_reference": _count(rows, lambda r: (r.get("reference") or {}).get("name") or "unknown"),
        "clips_by_mode": _count(rows, lambda r: (r.get("reference") or {}).get("mode") or "unknown"),
        "unique_texts": len({r.get("teacher_input") for r in rows}),
        "duration_s": _value_stats([r.get("duration_s") for r in rows]),
        "metrics": metrics,
        "funnel": full_funnel,
        "reject_reasons": dict(sorted(reject_reasons.items(), key=lambda kv: (-kv[1], kv[0]))),
        "reject_reasons_by_teacher": {
            t: dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))) for t, c in sorted(reject_by_teacher.items())
        },
        "rejected_clips": len(rejected),
        "targets": dict(targets),
        "target_progress": {
            "total": _ratio(hours_total, targets.get("total_hours")),
            "voxcpm2": _ratio(hours_teacher.get("voxcpm2", 0.0), targets.get("voxcpm2_hours")),
            "echo": _ratio(hours_teacher.get("echo", 0.0), targets.get("echo_hours")),
        },
        "filter": dict(cfg.get("filter", {}) or {}),
        "canonical": dict(cfg.get("canonical", {}) or {}),
    }


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _pct(part: float, whole: float) -> str:
    return f"{(100.0 * part / whole):.1f}%" if whole else "0.0%"


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def render_corpus_card(summary: dict[str, Any], cfg: dict[str, Any], generated_on: str | None = None) -> str:
    """Render a Markdown corpus card from the summary produced by summarize_corpus."""
    s = summary
    hours = float(s["hours"])
    targets = s.get("targets", {}) or {}
    progress = s.get("target_progress", {}) or {}
    filt = s.get("filter", {}) or {}
    parts: list[str] = []
    parts.append(f"# Corpus Card — `{s['name']}` (pilot)\n")
    parts.append(
        "Teacher-generated, single-voice expressive English speech corpus for training/evaluating a "
        "small baked-voice TTS student. The corpus is architecture-agnostic: it stores text, audio, "
        "teacher/control provenance, and automatic QC metrics.\n"
    )
    if generated_on:
        parts.append(f"_Card generated: {generated_on} UTC_\n")

    parts.append("## At a glance\n")
    parts.append(_table(
        ["Field", "Value"],
        [
            ("Clips (passed)", s["clips"]),
            ("Audio hours (canonical)", _fmt(hours, 2)),
            ("Unique prompted texts", s["unique_texts"]),
            ("Duration mean / median (s)", f"{_fmt((s.get('duration_s') or {}).get('mean'), 2)} / {_fmt((s.get('duration_s') or {}).get('median'), 2)}"),
            ("Duration p10 / p90 (s)", f"{_fmt((s.get('duration_s') or {}).get('p10'), 2)} / {_fmt((s.get('duration_s') or {}).get('p90'), 2)}"),
            ("Canonical audio", f"{s.get('canonical', {}).get('sample_rate', 44100)} Hz mono {s.get('canonical', {}).get('container', 'flac')} {s.get('canonical', {}).get('subtype', 'PCM_16')}"),
        ],
    ))
    parts.append("")

    parts.append("## Pilot targets\n")
    target_rows = [
        ("Total", hours, targets.get("total_hours"), progress.get("total")),
        ("VoxCPM2 bulk", s["hours_by_teacher"].get("voxcpm2", 0.0), targets.get("voxcpm2_hours"), progress.get("voxcpm2")),
        ("Echo expressive slice", s["hours_by_teacher"].get("echo", 0.0), targets.get("echo_hours"), progress.get("echo")),
    ]
    parts.append(_table(
        ["Component", "Hours", "Target (h)", "Progress"],
        [(n, _fmt(h, 2), _fmt(t, 1), "n/a" if p is None else f"{100.0 * p:.1f}%") for n, h, t, p in target_rows],
    ))
    parts.append("")

    parts.append("## Distribution\n")
    parts.append("### By teacher\n")
    parts.append(_table(
        ["Teacher", "Clips", "Hours", "Clip share", "Hour share"],
        [(t, s["clips_by_teacher"].get(t, 0), _fmt(s["hours_by_teacher"].get(t, 0.0), 2),
          _pct(s["clips_by_teacher"].get(t, 0), s["clips"]), _pct(s["hours_by_teacher"].get(t, 0.0), hours))
         for t in sorted(set(s["clips_by_teacher"]) | set(s["hours_by_teacher"]))],
    ))
    parts.append("")
    parts.append("### By category\n")
    cats = list(s["hours_by_category"].keys())
    parts.append(_table(
        ["Category", "Clips", "Hours", "Share of hours"],
        [(c, s["clips_by_category"].get(c, 0), _fmt(s["hours_by_category"].get(c, 0.0), 2),
          _pct(s["hours_by_category"].get(c, 0.0), hours)) for c in cats],
    ))
    parts.append("")
    parts.append("### By style / control label\n")
    parts.append(_table(
        ["Style / control", "Clips", "Hours", "Share of hours"],
        [(st, s["clips_by_style"].get(st, 0), _fmt(s["hours_by_style"].get(st, 0.0), 2),
          _pct(s["hours_by_style"].get(st, 0.0), hours)) for st in s["hours_by_style"]],
    ))
    parts.append("")
    parts.append("### By split\n")
    parts.append(_table(
        ["Split", "Clips", "Hours", "Share of hours"],
        [(sp, s["clips_by_split"].get(sp, 0), _fmt(s["hours_by_split"].get(sp, 0.0), 2),
          _pct(s["hours_by_split"].get(sp, 0.0), hours)) for sp in s["hours_by_split"]],
    ))
    parts.append("")
    if s.get("clips_by_reference"):
        parts.append("### By cloning reference / mode\n")
        parts.append(
            "- References: " + ", ".join(f"`{r}` ({c})" for r, c in s.get("clips_by_reference", {}).items())
        )
        parts.append(
            "- Modes: " + ", ".join(f"`{m}` ({c})" for m, c in s.get("clips_by_mode", {}).items())
        )
        parts.append("")

    parts.append("## Filtering funnel\n")
    f = s["funnel"]
    order = [
        ("manifest_clips", "Manifest clips considered"),
        ("gen_ok", "Generated successfully"),
        ("gen_pending", "Generation still pending"),
        ("gen_failed", "Generation failed"),
        ("score_ok", "Scored successfully"),
        ("score_pending", "Scoring still pending"),
        ("score_failed", "Scoring failed"),
        ("rejected_by_filter", "Rejected by QC filters"),
        ("passed", "Passed into canonical corpus"),
    ]
    parts.append(_table(["Stage", "Clips"], [(label, f.get(k, 0)) for k, label in order]))
    parts.append("")
    if s.get("reject_reasons"):
        parts.append("### Rejection reasons (a clip can have several)\n")
        parts.append(_table(
            ["Check", "Meaning", "Clips"],
            [(f"`{k}`", _REASON_LABELS.get(k, "missing metric" if k.endswith("_missing") else k), v)
             for k, v in s["reject_reasons"].items()],
        ))
        parts.append("")
        by_t = s.get("reject_reasons_by_teacher") or {}
        if by_t:
            parts.append(
                "By teacher: "
                + "; ".join(
                    f"`{t}`: " + ", ".join(f"{k}={v}" for k, v in reasons.items())
                    for t, reasons in by_t.items()
                )
            )
            parts.append("")

    parts.append("## QC thresholds\n")
    thr_rows = [
        ("Duration (trimmed)", f"{filt.get('min_duration_s')}–{filt.get('max_duration_s')} s"),
        ("Silence ratio (frames < trim threshold)", f"≤ {filt.get('max_silence_ratio')}"),
        ("RMS of trimmed clip", f"≥ {filt.get('min_rms_dbfs')} dBFS"),
        ("Clipped samples (|x| ≥ 0.999)", f"≤ {filt.get('max_clipped_fraction')}"),
        ("ASR WER vs prompt", f"≤ {filt.get('max_wer')}"),
        ("Speaker similarity (cosine to reference centroid)", f"≥ {filt.get('min_similarity')}"),
        ("Trim threshold / padding / fade", f"{filt.get('trim_threshold_dbfs')} dBFS / {filt.get('trim_pad_ms')} ms / {filt.get('fade_ms')} ms"),
    ]
    parts.append(_table(["Filter", "Rule"], thr_rows))
    parts.append("")

    parts.append("## Quality metrics on passed clips\n")
    mrows = []
    for k in _METRIC_KEYS:
        st = s["metrics"].get(k)
        if not st:
            continue
        mrows.append((_METRIC_LABELS.get(k, k), st["n"], _fmt(st["mean"]), _fmt(st["median"]),
                      _fmt(st["p10"]), _fmt(st["p90"]), _fmt(st["min"]), _fmt(st["max"])))
    parts.append(_table(["Metric", "n", "Mean", "Median", "p10", "p90", "Min", "Max"], mrows))
    parts.append("")
    parts.append(
        "_Metrics are automatic proxies, not a substitute for listening tests. ASR WER penalises "
        "non-speech vocalisations (laughs, breaths) that the prompt deliberately requests; review "
        "rejections in the `lexical_numbers_names`, `nonspeech_echo`, and `eventful_reactions` "
        "categories before tightening thresholds._\n"
    )

    parts.append("## Provenance & licensing\n")
    parts.append(
        "- **Bulk teacher: VoxCPM2** (`openbmb/VoxCPM2`, Apache-2.0) — 48 kHz native output, resampled "
        "to 44.1 kHz in canonical files; the untouched native-rate output is kept under `raw/voxcpm2/`.\n"
        "- **Expressive slice: Echo-TTS** (`jordand/echo-tts-base`, weights CC-BY-NC-SA-4.0; audio outputs inherit "
        "CC-BY-NC-SA-4.0 through the Fish Speech S1-DAC decoder). Any model trained on the Echo slice is subject to "
        "non-commercial / share-alike obligations — keep the teacher label in your training mix and get legal advice "
        "before commercial use, or build the commercial corpus from VoxCPM2 only.\n"
        "- **Target voice reference**: samples supplied by the voice owner/designer. Confirm the voice-design "
        "service's terms permit using its outputs to build a derived voice model, and keep consent/terms on file.\n"
        "- **Synthetic speech**: no real-person recordings are included; do not use the corpus to impersonate real people.\n"
    )

    parts.append("## Files\n")
    name = s["name"]
    parts.append(
        f"- `{name}.jsonl` — one record per passed clip (canonical audio path relative to this directory).\n"
        f"- `rejected_{name}.jsonl` — clips that failed QC (with reasons and metrics) for threshold tuning.\n"
        f"- `{name}.summary.json` — machine-readable summary powering this card.\n"
        "- `canonical/<id>.flac` — 44.1 kHz, mono, 16-bit FLAC, silence-trimmed, faded.\n"
        "- `raw/<teacher>/<id>.flac` — native-rate teacher output, untouched (48 kHz for VoxCPM2, 44.1 kHz for Echo).\n"
    )
    return "\n".join(parts).rstrip() + "\n"
