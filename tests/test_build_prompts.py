from __future__ import annotations

import copy

import build_prompts
from vdlib.common import PROJECT_ROOT, load_config


def _real():
    cfg = load_config()
    bank = build_prompts.load_bank(PROJECT_ROOT / "prompts" / "bank")
    probes = build_prompts._rows(PROJECT_ROOT / "prompts" / "probes.tsv")
    v2, ec, cal = build_prompts.build_manifests(cfg, bank, probes)
    return cfg, bank, probes, v2, ec, cal


def test_real_bank_builds_expected_manifests():
    cfg, bank, probes, v2, ec, cal = _real()
    assert len(bank) == 252
    assert len(probes) == 20
    assert len(v2) == 5040
    assert len(ec) == 690
    assert len(cal) == 20
    assert len({r["clip_id"] for r in v2}) == len(v2)
    assert len({r["clip_id"] for r in ec}) == len(ec)
    assert not (set(r["clip_id"] for r in v2) & set(r["clip_id"] for r in ec))


def test_voxcpm2_rows_are_well_formed():
    cfg, _bank, _probes, v2, _ec, _cal = _real()
    styles = cfg["styles"]
    for r in v2:
        assert r["teacher"] == "voxcpm2"
        assert r["style"] in cfg["category_styles"][r["category"]]
        assert r["style_prefix"] == styles[r["style"]]
        expected = (r["style_prefix"] + r["text"]) if r["style_prefix"] else r["text"]
        assert r["teacher_input"] == expected
        assert r["seed"] in (0, 1, 2, 3, 4)
        assert r["split"] in ("train", "val")
        assert r["params"]["cfg_value"] == 2.0
        assert r["params"]["inference_timesteps"] == 10
    # 4 distinct styles per prompt, 3 seeds each
    by_pid = {}
    for r in v2:
        by_pid.setdefault(r["pid"], []).append(r)
    assert len(by_pid) == 252
    for pid, rs in by_pid.items():
        assert len(rs) == 20
        assert len({r["style"] for r in rs}) == 4
        assert {r["split"] for r in rs} == {rs[0]["split"]}  # split follows the base prompt


def test_echo_slice_rows_and_overrides():
    cfg, _bank, _probes, _v2, ec, _cal = _real()
    assert all(r["category"] in set(cfg["echo_categories"]) for r in ec)
    assert "lexical_numbers_names" not in {r["category"] for r in ec}
    assert all(r["teacher_input"] == f"[S1] {r['text']}" for r in ec)
    assert all(r["style"] is None and r["style_prefix"] is None for r in ec)
    by_pid = {}
    for r in ec:
        by_pid.setdefault(r["pid"], []).append(r)
    assert len(by_pid) == 230
    assert len(by_pid["anime_banter_001"]) == 3
    # Echo gets the event-tag override, not the plain VoxCPM2 text.
    assert by_pid["anime_banter_001"][0]["text"].startswith("(laughs) You really thought")
    assert all(r["params"]["num_steps"] == 40 for r in ec)


def test_splits_hold_out_whole_prompts():
    _cfg, bank, _probes, v2, ec, _cal = _real()
    split_of = {r["pid"]: r["split"] for r in v2}
    assert all(split_of[r["pid"]] == r["split"] for r in ec)
    val_pids = {pid for pid, sp in split_of.items() if sp == "val"}
    assert len(val_pids) > 10
    assert len(val_pids) < len(bank)
    assert sum(1 for r in v2 if r["split"] == "val") == 220
    assert sum(1 for r in ec if r["split"] == "val") == 30


def test_expand_calibration_for_both_teachers():
    cfg, _bank, probes, _v2, _ec, cal = _real()
    cal_v2, cal_ec = build_prompts.expand_calibration(cfg, cal)
    assert len(cal_v2) == len(cal_ec) == len(probes) == 20
    assert [r["clip_id"] for r in cal_v2] == [f"cal-v2-p{i:02d}" for i in range(1, 21)]
    assert [r["clip_id"] for r in cal_ec] == [f"cal-ec-p{i:02d}" for i in range(1, 21)]
    for a, b, c in zip(cal_v2, cal_ec, cal):
        assert a["teacher"] == "voxcpm2" and b["teacher"] == "echo"
        assert a["teacher_input"] == c["voxcpm2_input"]
        assert b["teacher_input"] == c["echo_input"]
        assert a["style_prefix"] == (cfg["styles"][c["style"]] or None)
        assert b["style"] is None and b["style_prefix"] is None
        assert a["split"] == b["split"] == "val"


def test_calibration_probes():
    _cfg, _bank, _probes, _v2, _ec, cal = _real()
    assert [c["probe_id"] for c in cal] == [f"p{i:02d}" for i in range(1, 21)]
    for c in cal:
        assert c["echo_input"] == f"[S1] {c['text']}"
        assert c["voxcpm2_input"].endswith(c["text"])
        assert c["seed"] == 0


def test_echo_override_and_fallback_synthetic():
    cfg = copy.deepcopy(load_config())
    cfg["pilot"] = {
        "voxcpm2": {"styles_per_prompt": 1, "seeds_per_style": 1},
        "echo": {"seeds_per_prompt": 1},
        "val_fraction": 0.5,
    }
    bank = [
        {"pid": "x1", "category": "anime_banter", "text": "Plain one.", "echo_text": "(laughs) Plain one."},
        {"pid": "x2", "category": "anime_banter", "text": "Plain two.", "echo_text": None},
    ]
    v2, ec, cal = build_prompts.build_manifests(cfg, bank, [])
    assert len(v2) == 2 and len(ec) == 2 and cal == []
    assert {r["pid"]: r["split"] for r in v2} == {"x1": "train", "x2": "val"}
    texts = {r["pid"]: r["text"] for r in ec}
    assert texts == {"x1": "(laughs) Plain one.", "x2": "Plain two."}


def test_choose_styles_is_deterministic():
    a = build_prompts.choose_styles("anime_banter_001", ["playful", "smug", "angry", "excited", "dry"], 4)
    b = build_prompts.choose_styles("anime_banter_001", ["playful", "smug", "angry", "excited", "dry"], 4)
    assert a == b
    assert len(a) == 4 and len(set(a)) == 4
    assert build_prompts.choose_styles("x", [], 3) == ["neutral"]
