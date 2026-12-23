"""Write the result numbers into README.md, between ``<!-- name:start/end -->`` markers.

    python -m eval.report

Every number in those blocks comes from ``results/*.csv``, so the README cannot drift.
"""

from __future__ import annotations

import re

import pandas as pd

import config
from eval.plots import SHORT

README = config.ROOT / "README.md"
DEMO_SESSION = "P01_C2_s24fe"  # shown in docs/demo.gif


def table(rows: list[list[str]], header: list[str]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def headline(s: pd.DataFrame) -> str:
    def val(group: str, col: str = "mae") -> float:
        return float(s[(s.group == group) & (s.method == "POS")][col].iloc[0])

    return (
        f"**Result:** with POS, the camera's mean absolute error was **{val('P02'):.1f} bpm for "
        f"one participant and {val('P01'):.1f} bpm for the other** ({val('all', 'n_sessions'):.0f} "
        f"sessions, {val('all', 'n_windows'):.0f} ten-second windows). The same code and phone "
        "were reliable for one person and not for the other."
    )


def demo(w: pd.DataFrame, e: pd.DataFrame) -> str:
    g = w[(w.session == DEMO_SESSION) & (w.method == "POS") & (w.roi == "combined") & w.gt_valid]
    here = (g.hr_live - g.hr_gt).abs().mean()
    live = e[(e.estimator == "live") & (e.method == "POS")].set_index("participant").mae
    return (
        f"*A pre-recorded video played back as if live, using past frames only (`{DEMO_SESSION}`). "
        f"**This is one of the better sessions:** its error in this mode was {here:.1f} bpm, "
        f"against {live['P01']:.1f} bpm over all of P01's sessions "
        f"and {live['P02']:.1f} bpm over P02's.*"
    )


def participants(s: pd.DataFrame) -> str:
    rows = []
    for group in ("P02", "P01", "P01 day", "P01 night"):
        for method in config.METHODS:
            r = s[(s.group == group) & (s.method == method)].iloc[0]
            rows.append([
                group, method, f"{r.n_sessions:.0f}", f"{r.mae:.1f}",
                f"{r.mae_ci_low:.1f} to {r.mae_ci_high:.1f}", f"{r.rmse:.1f}",
                f"{r.within5_pct:.0f} %", f"{r.bias:+.1f}",
                f"{r.loa_low:+.1f} to {r.loa_high:+.1f}",
                f"{r.pearson_r:.2f}", f"{r.constant_guess_mae:.1f}",
            ])  # fmt: skip
    return table(rows, ["Who", "Method", "Sessions", "MAE", "95 % interval*", "RMSE",
                        "Within 5 bpm", "Bias", "Limits of agreement", "r",
                        "Constant guess†"])  # fmt: skip


def conditions(p: pd.DataFrame) -> str:
    rows = []
    for cond, name in SHORT.items():
        row = [f"{cond} {name}"]
        for who, time in (("P02", "day"), ("P01", "day"), ("P01", "night")):
            g = p[(p.condition == cond) & (p.participant == who) & (p.time_of_day == time)]
            mae = g.set_index("method").mae
            row.append(" / ".join(f"{mae[m]:.1f}" for m in ("POS", "GREEN", "CHROM"))
                       if len(g) else "not recorded")  # fmt: skip
        rows.append(row)
    return table(rows, ["Condition", "P02, day", "P01, day", "P01, night"])


def estimators(e: pd.DataFrame) -> str:
    names = {"tracked_offline": "Tracked, offline (main result)",
             "live": "Played back as if live: past frames only",
             "independent": "Each window on its own"}  # fmt: skip
    rows = []
    for key, name in names.items():
        g = e[(e.estimator == key) & (e.method == "POS")].set_index("participant").mae
        rows.append([name, f"{g['P02']:.1f}", f"{g['P01']:.1f}"])
    return table(rows, ["POS heart rate from", "P02 MAE", "P01 MAE"])


def rois(r: pd.DataFrame) -> str:
    rows = []
    for roi, name in (("combined", "All three (main result)"), ("forehead", "Forehead"),
                      ("cheek_r", "Right cheek"), ("cheek_l", "Left cheek")):  # fmt: skip
        g = r[(r.roi == roi) & (r.method == "POS")].set_index("participant").mae
        rows.append([name, f"{g['P02']:.1f}", f"{g['P01']:.1f}"])
    return table(rows, ["POS, skin area", "P02 MAE", "P01 MAE"])


def latency(z: pd.DataFrame) -> str:
    names = {"landmarks": "Find the face", "colour": "Average the skin colour",
             "heart rate": "Heart rate (once a second)",
             "average frame, camera input": "**Average per frame**"}  # fmt: skip
    sizes = list(dict.fromkeys(z["size"]))
    rows = []
    for key, name in names.items():
        g = z[z.stage == key].set_index("size")
        rows.append([name, *(f"{g.median_ms[s]:.1f} ({g.p95_ms[s]:.1f})" for s in sizes)])
    e = z.iloc[0]
    full = z[z["size"] == sizes[0]].set_index("stage")
    worst = full.p95_ms["landmarks"] + full.p95_ms["colour"] + full.p95_ms["heart rate"]
    decode = z[z.stage == "decode"].median_ms.median()
    return (
        table(rows, ["Step, ms", *(s.replace("x", " x ") for s in sizes)])
        + f"\n\nMedian, with the 95th percentile in brackets. {e.cpu}, {e.os}, Python {e.python}, "
        f"MediaPipe {e.mediapipe}; no graphics card used. The average spreads the heart-rate step "
        f"over 30 frames. Even a slow full-size frame that includes it takes about {worst:.0f} ms, "
        "and a 30 fps camera leaves 33 ms. Reading the phone's video file and drawing the demo "
        f"window come on top (reading: about {decode:.0f} ms per frame)."
    )


def quality(y: pd.DataFrame) -> str:
    who = y.session.str[:3]
    bad, n = y.windows_rejected.sum(), y.windows.sum()
    most = y.nlargest(2, "windows_rejected")
    listed = " and ".join(f"{r.windows_rejected} in `{r.session}`" for r in most.itertuples())
    med = y.pulse_strength_pct.groupby(who).median()
    return (
        f"- **Sync:** all 6 flashes matched in {(y.flashes_matched == '6/6').sum()} of {len(y)} "
        f"sessions; timing residual at most {y.sync_residual_ms.max():.0f} ms (a frame lasts "
        "33 ms).\n"
        f"- **Sensor windows rejected:** {bad} of {n} ({listed}). They are left out for every "
        "method and stay in `results/windows.csv` with the reason.\n"
        f"- **Pulse strength in the face** (median over sessions): {med['P02']:.2f} % of the "
        f"brightness for P02, {med['P01']:.2f} % for P01."
    )


def fill(text: str, blocks: dict[str, str]) -> str:
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.S)
        text, n = pat.subn(lambda m, b=body: f"{m[1]}{b}\n{m[2]}", text)
        if n != 1:
            raise RuntimeError(f"README.md needs exactly one '{name}' block, found {n}")
    return text


def main() -> None:
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(config.RESULTS / f"{name}.csv")

    s = read("summary")
    blocks = {
        "headline": headline(s),
        "demo": demo(read("windows"), read("estimators")),
        "participants": participants(s),
        "conditions": conditions(read("sessions")),
        "estimators": estimators(read("estimators")),
        "rois": rois(read("roi")),
        "quality": quality(read("sync")),
        "latency": latency(read("latency")),
    }
    text = fill(README.read_text(encoding="utf-8"), blocks)
    README.write_text(text, encoding="utf-8", newline="\n")
    print("updated", README)


if __name__ == "__main__":
    main()
