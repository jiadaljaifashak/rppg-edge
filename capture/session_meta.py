"""Record a session's metadata: participant, condition, device and camera settings.

    python -m capture.session_meta P01_C1_s24fe          # asks, offering sensible defaults
    python -m capture.session_meta P01_C1_s24fe --yes    # accept every default, no questions

Writes ``data/derived/<id>/meta.json``, merged with what ``capture.align`` stores there.
Defaults come from the most recent other session's meta (same phone settings, usually), and
condition C7 (the phone's default video mode) defaults the camera settings to "auto".

Privacy: the file is committed. Use participant IDs only; never write a name in ``notes``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

import config

FIELDS: dict[str, str] = {  # key -> question
    "camera": "camera used (front/rear)",
    "camera_mode": "camera mode (pro/auto)",
    "resolution": "resolution",
    "fps": "frame rate (fps)",
    "iso": "ISO (number, or auto)",
    "shutter": "shutter (e.g. 1/50, or auto)",
    "wb_kelvin": "white balance in K (number, or auto)",
    "focus": "focus (manual/auto)",
    "lighting": "lighting (short description)",
    "fitzpatrick": "Fitzpatrick skin type, self-reported (I-VI)",
    "notes": "notes (no names!)",
}
CHOICES = {
    "camera": {"front", "rear"},
    "camera_mode": {"pro", "auto"},
    "focus": {"manual", "auto"},
    "fitzpatrick": {"I", "II", "III", "IV", "V", "VI"},
}
PRO_DEFAULTS = {
    "camera_mode": "pro",
    "resolution": "1920x1080",
    "fps": "30",
    "iso": "320",
    "shutter": "1/50",
    "wb_kelvin": "4500",
    "focus": "manual",
}
AUTO_SETTINGS = {"camera_mode": "auto", "iso": "auto", "shutter": "auto", "wb_kelvin": "auto",
                 "focus": "auto"}  # fmt: skip
ROOM_LIGHT = "2 ceiling lights and the tripod light on"
LIGHTING = {
    "C2": "dim: tripod light only, ceiling lights off",
    "C3": "one lamp from the side only, all other lights off",
}
PER_SESSION = {"notes", "lighting"}  # never copied from another session
PER_PARTICIPANT = {"fitzpatrick"}  # only copied from the same participant's sessions


def parse_session_id(session: str) -> dict[str, str]:
    """Split ``P01_C3_s24fe`` into participant, condition and device; raise if malformed."""
    m = re.match(config.SESSION_ID_PATTERN, session)
    if not m:
        raise ValueError(
            f"session id {session!r} must look like P01_C1_s24fe "
            f"(conditions {', '.join(config.CONDITIONS)}; devices {', '.join(config.DEVICES)})"
        )
    cond = f"C{m.group(2)}"
    return {
        "participant": f"P{m.group(1)}",
        "condition": cond,
        "condition_desc": config.CONDITIONS[cond],
        "device": m.group(3),
        "time_of_day": "night" if m.group(4) else "",
    }


def validate(key: str, value: str) -> str:
    """Normalise one answer, or raise ValueError with a readable message."""
    v = value.strip()
    if key == "fitzpatrick":
        v = v.upper()
    elif key in CHOICES:
        v = v.lower()
    if key in CHOICES and v and v not in CHOICES[key]:
        raise ValueError(f"{key}: choose one of {sorted(CHOICES[key])}")
    if key in {"iso", "wb_kelvin", "fps"} and v and v != "auto" and not v.isdigit():
        raise ValueError(f"{key}: a whole number or 'auto'")
    if key == "shutter" and v and v != "auto" and not re.fullmatch(r"1/\d+", v):
        raise ValueError("shutter: like 1/50, or 'auto'")
    return v


def previous_settings(session: str, root: Path = config.DATA_DERIVED) -> dict[str, str]:
    """Settings from the most recently written meta.json of another session.

    Personal fields (``PER_PARTICIPANT``) come only from the same participant, so one
    person's skin type is never offered as the default for somebody else.
    """
    who = parse_session_id(session)["participant"]
    out: dict[str, str] = {}
    metas = [p for p in root.glob("*/meta.json") if p.parent.name != session]
    for p in sorted(metas, key=lambda p: p.stat().st_mtime, reverse=True):
        meta = json.loads(p.read_text())
        rec = meta.get("recording", {})
        for k, v in rec.items():
            if k not in FIELDS or k in PER_SESSION or k in out or not v:
                continue
            if k in PER_PARTICIPANT and meta.get("participant") != who:
                continue
            out[k] = v
    return out


def defaults_for(session: str, root: Path = config.DATA_DERIVED) -> dict[str, str]:
    ids = parse_session_id(session)
    d = {k: "" for k in FIELDS} | PRO_DEFAULTS
    if ids["condition"] != "C7":
        d |= {k: v for k, v in previous_settings(session, root).items() if v}
        if d.get("camera_mode") == "auto":  # previous one was C7: go back to pro settings
            d |= PRO_DEFAULTS
    if ids["condition"] == "C7":
        d |= {k: v for k, v in previous_settings(session, root).items()
              if k in {"camera", "resolution", "fps", "fitzpatrick"} and v}  # fmt: skip
        d |= AUTO_SETTINGS
    d["lighting"] = LIGHTING.get(ids["condition"], ROOM_LIGHT)
    return d


def write_meta(session: str, recording: dict[str, str], root: Path = config.DATA_DERIVED) -> Path:
    path = root / session / "meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    meta.update(parse_session_id(session))
    meta["recording"] = recording
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2))
    return path


def recording_date(session: str, root: Path = config.DATA_RAW) -> str:
    """Day the sensor log was written; today if there is no log (settings are often typed later)."""
    p = root / session / "sensor.csv"
    d = date.fromtimestamp(p.stat().st_mtime) if p.exists() else date.today()
    return d.isoformat()


def ask(session: str, defaults: dict[str, str], accept: bool) -> dict[str, str]:
    out = {"date": recording_date(session)}
    for key, question in FIELDS.items():
        while True:
            d = defaults.get(key, "")
            raw = d if accept else input(f"{question} [{d}]: ") or d
            try:
                out[key] = validate(key, raw)
                break
            except ValueError as e:
                if accept:
                    raise
                print("  ", e)
    missing = [k for k in ("camera", "fitzpatrick") if not out[k]]
    if missing:
        print(f"  note: {', '.join(missing)} left empty - fill in later by re-running")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session")
    ap.add_argument("--yes", action="store_true", help="accept all defaults without asking")
    a = ap.parse_args(argv)
    try:
        ids = parse_session_id(a.session)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print(f"{a.session}: {ids['participant']}, {ids['condition']} "
          f"({ids['condition_desc']}), {ids['device']}")  # fmt: skip
    if not a.yes:
        print("Press Enter to keep the value in [brackets].")
    rec = ask(a.session, defaults_for(a.session), a.yes)
    print("wrote", write_meta(a.session, rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
