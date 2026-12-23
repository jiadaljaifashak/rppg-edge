"""Figures for the README, drawn from the tables of ``eval.run_eval``.

    python -m eval.plots
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from eval.metrics import bland_altman  # noqa: E402
from eval.run_eval import paired  # noqa: E402

COLOURS = {"GREEN": "#009E73", "CHROM": "#E69F00", "POS": "#0072B2"}  # Okabe-Ito
MARKERS = {("P01", "day"): "o", ("P01", "night"): "^", ("P02", "day"): "s"}
SHORT = {"C1": "rest", "C2": "dim light", "C3": "side light", "C4": "talking",
         "C5": "head turns", "C6": "after squats", "C7": "auto camera"}  # fmt: skip
EXAMPLES = (  # one easy, one after exercise, and the worst POS session
    ("P02_C1_s24fe", "P02 at rest"),
    ("P01_C6_s24fe_night", "P01 after squats, night"),
    ("P01_C3_s24fe_night", "P01 with side light, night (worst POS session)"),
)
INK, MUTED = "#222222", "#6b6b6b"
STYLE = {
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 130, "figure.constrained_layout.use": True,
}  # fmt: skip


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(config.RESULTS / name, metadata={"Software": None})
    plt.close(fig)
    print("wrote", config.RESULTS / name)


def _marker_handles(colour: str = MUTED) -> list:
    return [plt.Line2D([], [], ls="", marker=m, color=colour, ms=7, label=f"{who}, {time}")
            for (who, time), m in MARKERS.items()]  # fmt: skip


def bland_altman_figure(v: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharex=True, sharey=True)
    for ax, method in zip(axes, config.METHODS, strict=True):
        g = v[v.method == method]
        for key, gg in g.groupby(["participant", "time_of_day"]):
            ax.plot((gg.hr_rppg + gg.hr_gt) / 2, gg.hr_rppg - gg.hr_gt, ls="", ms=4, alpha=0.35,
                    marker=MARKERS[key], color=COLOURS[method], mew=0)  # fmt: skip
        bias, lo, hi = bland_altman(g.hr_rppg, g.hr_gt)
        ax.axhline(bias, color=INK, lw=1.4)
        for y in (lo, hi):
            ax.axhline(y, color=INK, lw=1, ls="--")
        ax.set_title(f"{method}: bias {bias:+.1f}, limits {lo:+.1f} to {hi:+.1f}")
        ax.set_xlabel("mean of camera and sensor (bpm)")
    axes[0].set_ylabel("camera - sensor (bpm)")
    axes[0].legend(handles=_marker_handles(), loc="lower right", fontsize=9)
    _save(fig, "bland_altman.png")


def scatter_figure(v: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharex=True, sharey=True)
    lim = (40, 150)
    for ax, method in zip(axes, config.METHODS, strict=True):
        g = v[v.method == method]
        ax.plot(lim, lim, color=INK, lw=1)
        for key, gg in g.groupby(["participant", "time_of_day"]):
            ax.plot(gg.hr_gt, gg.hr_rppg, ls="", ms=4, alpha=0.35, mew=0, marker=MARKERS[key],
                    color=COLOURS[method])  # fmt: skip
        ax.set(title=method, xlabel="sensor HR (bpm)", xlim=(65, 150), ylim=lim)
    axes[0].set_ylabel("camera HR (bpm)")
    axes[0].legend(handles=_marker_handles(), loc="upper left", fontsize=9)
    _save(fig, "scatter.png")


def condition_figure(s: pd.DataFrame) -> None:
    """Every session is drawn: with 2-3 per condition an error bar would only pretend."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True)
    conds = list(SHORT)
    for ax, who in zip(axes, ("P01", "P02"), strict=True):
        for j, method in enumerate(config.METHODS):
            g = s[(s.participant == who) & (s.method == method)]
            x = np.array([conds.index(c) for c in g.condition]) + (j - 1) * 0.25
            for xi, y, time in zip(x, g.mae, g.time_of_day, strict=True):
                ax.plot([xi, xi], [0, y], color=COLOURS[method], lw=1.5, alpha=0.35)
                ax.plot(xi, y, marker=MARKERS[(who, time)], color=COLOURS[method], ms=8,
                        mec="white", mew=1, ls="")  # fmt: skip
        ax.axhline(5, color=MUTED, lw=1, ls=":")
        ax.set(ylabel="MAE (bpm)", title=who, ylim=(0, 25))
        ax.grid(axis="x", visible=False)
    axes[1].text(5, 0.7, "not recorded", ha="center", color=MUTED, fontsize=9)
    axes[1].set_xticks(range(len(conds)), [f"{c}\n{SHORT[c]}" for c in conds])
    methods = [plt.Line2D([], [], ls="", marker="o", ms=8, color=c, label=m)
               for m, c in COLOURS.items()]  # fmt: skip
    axes[0].legend(handles=methods + _marker_handles()[:2], ncol=5, loc="upper right", fontsize=9)
    _save(fig, "mae_by_condition.png")


def example_figure(w: pd.DataFrame) -> None:
    fig, axes = plt.subplots(len(EXAMPLES), 1, figsize=(11, 8.5))
    for ax, (session, title) in zip(axes, EXAMPLES, strict=True):
        g = w[w.session == session]
        t0 = g.t_start.min()
        one = g[g.method == "POS"]
        ax.plot(one.t_start - t0 + config.WINDOW_S / 2, one.hr_gt.where(one.gt_valid),
                color=INK, lw=3, label="fingertip sensor")  # fmt: skip
        for method in config.METHODS:
            m = g[g.method == method]
            ax.plot(m.t_start - t0 + config.WINDOW_S / 2, m.hr_rppg, color=COLOURS[method],
                    lw=1.8, label=method)  # fmt: skip
        ax.set(title=title, ylabel="heart rate (bpm)")
        lo, hi = ax.get_ylim()
        if hi - lo < 20:  # don't magnify sub-bpm differences
            ax.set_ylim((lo + hi) / 2 - 10, (lo + hi) / 2 + 10)
    axes[0].legend(ncol=4, loc="upper right", fontsize=9)
    axes[-1].set_xlabel("time (s, centre of each 10 s window)")
    _save(fig, "examples.png")


def pulse_figure(s: pd.DataFrame, sync: pd.DataFrame) -> None:
    g = s[s.method == "POS"].merge(sync[["session", "pulse_strength_pct"]], on="session")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, gg in g.groupby(["participant", "time_of_day"]):
        ax.plot(gg.pulse_strength_pct, gg.mae, ls="", marker=MARKERS[key], ms=9, mec="white",
                color=COLOURS["POS"] if key[0] == "P01" else "#D55E00",
                label=f"{key[0]}, {key[1]}")  # fmt: skip
    for _, r in g[g.mae > 5].iterrows():
        ax.annotate(r.condition, (r.pulse_strength_pct, r.mae), xytext=(7, 4),
                    textcoords="offset points", fontsize=9, color=MUTED)  # fmt: skip
    ax.set(xlabel="pulse strength in the face (green channel, % of brightness)",
           ylabel="POS MAE (bpm)", ylim=(0, None), xlim=(0, None))  # fmt: skip
    ax.legend(loc="upper right")
    _save(fig, "pulse_strength.png")


def main() -> None:
    w = pd.read_csv(config.RESULTS / "windows.csv")
    w = w[w.roi == "combined"]
    s = pd.read_csv(config.RESULTS / "sessions.csv")
    sync = pd.read_csv(config.RESULTS / "sync.csv")
    v = paired(w)
    with plt.rc_context(STYLE):
        bland_altman_figure(v)
        scatter_figure(v)
        condition_figure(s)
        example_figure(w)
        pulse_figure(s, sync)


if __name__ == "__main__":
    main()
