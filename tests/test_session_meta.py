"""Session metadata: id parsing, answer validation, defaults and merging with align's meta."""

from __future__ import annotations

import json
import os
from datetime import datetime

import pytest

from capture.session_meta import (
    defaults_for,
    parse_session_id,
    recording_date,
    validate,
    write_meta,
)


def test_parse_session_id():
    ids = parse_session_id("P01_C6_s24fe")
    assert ids["participant"] == "P01" and ids["condition"] == "C6"
    assert ids["device"] == "s24fe" and "squats" in ids["condition_desc"]
    assert ids["time_of_day"] == ""
    night = parse_session_id("P01_C6_s24fe_night")
    assert night["condition"] == "C6" and night["time_of_day"] == "night"
    for bad in ("P1_C1_s24fe", "P01_C9_s24fe", "P01_C1_iphone", "test_sync2", "name_C1_s24fe"):
        with pytest.raises(ValueError):
            parse_session_id(bad)


def test_validate():
    assert validate("fitzpatrick", "iv") == "IV"
    assert validate("camera", " Rear ") == "rear"
    assert validate("shutter", "1/50") == "1/50"
    assert validate("iso", "auto") == "auto"
    for key, bad in (("fitzpatrick", "7"), ("camera", "side"), ("iso", "high"),
                     ("shutter", "50"), ("focus", "fixed")):  # fmt: skip
        with pytest.raises(ValueError):
            validate(key, bad)


def test_write_meta_keeps_alignment_results(tmp_path):
    d = tmp_path / "P01_C1_s24fe"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"led_roi": [1, 2, 3, 4], "sync": {"a": 1.0}}))
    write_meta("P01_C1_s24fe", {"iso": "320"}, tmp_path)
    meta = json.loads((d / "meta.json").read_text())
    assert meta["led_roi"] == [1, 2, 3, 4] and meta["sync"] == {"a": 1.0}
    assert meta["recording"] == {"iso": "320"} and meta["condition"] == "C1"


def test_defaults_carry_settings_but_not_notes(tmp_path):
    write_meta("P01_C1_s24fe", {"camera": "rear", "iso": "400", "fitzpatrick": "V",
                                "notes": "first one", "lighting": "x"}, tmp_path)  # fmt: skip
    d = defaults_for("P01_C2_s24fe", tmp_path)
    assert d["camera"] == "rear" and d["iso"] == "400" and d["fitzpatrick"] == "V"
    assert d["notes"] == "" and "dim" in d["lighting"]


def test_auto_mode_defaults_and_return_to_pro(tmp_path):
    write_meta("P01_C1_s24fe", {"camera": "rear", "iso": "320", "fitzpatrick": "V"}, tmp_path)
    c7 = defaults_for("P01_C7_s24fe", tmp_path)
    assert c7["iso"] == "auto" and c7["camera_mode"] == "auto" and c7["camera"] == "rear"
    write_meta("P01_C7_s24fe", {k: c7[k] for k in ("camera", "camera_mode", "iso")}, tmp_path)
    # make the C7 meta the newest
    p = tmp_path / "P01_C7_s24fe" / "meta.json"
    os.utime(p, (p.stat().st_atime, p.stat().st_mtime + 10))
    after = defaults_for("P01_C5_s24fe", tmp_path)
    assert after["camera_mode"] == "pro" and after["iso"] == "320"


def test_skin_type_is_never_offered_to_another_participant(tmp_path):
    write_meta("P01_C1_s24fe", {"camera": "rear", "fitzpatrick": "IV"}, tmp_path)
    other = defaults_for("P02_C1_s24fe", tmp_path)
    assert other["camera"] == "rear" and other["fitzpatrick"] == ""
    assert defaults_for("P02_C7_s24fe", tmp_path)["fitzpatrick"] == ""
    assert defaults_for("P01_C3_s24fe", tmp_path)["fitzpatrick"] == "IV"


def test_recording_date_comes_from_the_sensor_log(tmp_path):
    p = tmp_path / "P01_C1_s24fe" / "sensor.csv"
    p.parent.mkdir()
    p.write_text("x")
    noon = datetime(2026, 12, 21, 12).timestamp()
    os.utime(p, (noon, noon))
    assert recording_date("P01_C1_s24fe", tmp_path) == "2026-12-21"
