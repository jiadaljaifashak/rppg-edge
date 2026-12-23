"""Quick per-session rPPG check: HR per method + a debug figure (no face images).

    python -m rppg.analyze test_p01_3 [--roi combined] [--start 8 --end 97]
                                      [--no-kf-fix] [--no-motion-fix] [--ref 90 100]

Writes ``results/debug/<id>_rppg_<roi>.png``: per method the band-passed pulse (first 15 s),
the whole-recording spectrum and HR over time; a bottom row with head speed per window.
``--ref LO HI`` draws a reference HR band (e.g. a self-measured pulse range).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from rppg.hr import peak_hr_bpm, spectrum  # noqa: E402
from rppg.pipeline import prepare, run_method, session_window, windows_table  # noqa: E402

COLOURS = {"GREEN": "#009E73", "CHROM": "#E69F00", "POS": "#0072B2"}  # Okabe-Ito


def analyze(
    session: str,
    roi: str,
    start: float,
    end: float | None,
    out: Path,
    kf_fix: bool = config.KF_FIX,
    motion_fix: bool = config.MOTION_FIX,
    ref: tuple[float, float] | None = None,
) -> dict:
    p = prepare(session, roi, start, end, kf_fix, motion_fix)
    n = len(config.METHODS)
    fig, axes = plt.subplots(n + 1, 3, figsize=(15, 10), constrained_layout=True)
    summary = {}
    flagged = None
    for row, method in zip(axes[:n], config.METHODS, strict=True):
        r = run_method(p, method)
        flagged = r.flagged
        f, pw = spectrum(r.pulse, p.fs)
        hr_global = peak_hr_bpm(f, pw)
        ok = ~r.flagged
        hr_ok = r.hr.hr_bpm[ok]
        trk = r.tracked.hr_bpm
        summary[method] = {
            "hr_global": hr_global,
            "trk_median": float(np.nanmedian(trk)),
            "trk_iqr": tuple(np.nanpercentile(trk, [25, 75])),
            "hr_median": float(np.nanmedian(r.hr.hr_bpm)),
            "hr_iqr": tuple(np.nanpercentile(r.hr.hr_bpm, [25, 75])),
            "hr_median_lowmotion": float(np.nanmedian(hr_ok)) if ok.any() else float("nan"),
            "snr_median_db": float(np.nanmedian(r.hr.snr_db)),
            "n_win": len(r.hr.hr_bpm),
            "n_flagged": int(r.flagged.sum()),
        }
        if ref is not None:
            inside = (r.hr.hr_bpm >= ref[0]) & (r.hr.hr_bpm <= ref[1])
            summary[method]["pct_in_ref"] = float(100 * np.mean(inside))
            summary[method]["trk_pct_in_ref"] = float(
                100 * np.mean((trk >= ref[0]) & (trk <= ref[1]))
            )
        c = COLOURS[method]
        sel = p.t < p.t[0] + 15
        row[0].plot(p.t[sel], r.pulse[sel], color=c, lw=1)
        row[0].set(title=f"{method}: pulse signal (first 15 s)", xlabel="time (s)", ylabel="a.u.")
        band = (f >= 0.5) & (f <= 4)
        row[1].plot(f[band] * 60, pw[band] / pw[band].max(), color=c)
        row[1].axvline(hr_global, color="k", ls="--", lw=0.8)
        row[1].set(
            title=f"{method}: spectrum, peak {hr_global:.1f} bpm", xlabel="bpm", ylabel="rel. power"
        )
        if ref is not None:
            row[2].axhspan(*ref, color="0.85", zorder=0, label="self-measured")
        row[2].plot(r.hr.t_center, r.hr.hr_bpm, "o", color=c, ms=3, alpha=0.45, label="per window")
        row[2].plot(r.tracked.t_center, trk, "-", color="k", lw=1.6, label="tracked")
        row[2].plot(
            r.hr.t_center[r.flagged], r.hr.hr_bpm[r.flagged], "x", color="#D55E00", ms=6,
            label="high motion",
        )  # fmt: skip
        row[2].set(
            title=f"{method}: HR (dots: per window, line: tracked)",
            xlabel="time (s)",
            ylabel="HR (bpm)",
            ylim=(40, 180),
        )
    r = run_method(p, "POS")
    ax = axes[n]
    ax[0].plot(p.t_frames, p.speed, color="0.3", lw=0.6)
    ax[0].set(title="head speed per frame", xlabel="time (s)", ylabel="face-sizes / s")
    ax[1].plot(r.hr.t_center, r.motion, "o-", color="0.3", ms=3)
    ax[1].axhline(config.MOTION_MAX_SPEED, color="#D55E00", ls="--", lw=0.8)
    ax[1].set(title="95th pct head speed per HR window", xlabel="time (s)", ylabel="face-sizes / s")
    ax[2].axis("off")
    fixes = f"keyframe fix {'on' if kf_fix else 'OFF'}, motion fix {'on' if motion_fix else 'OFF'}"
    fig.suptitle(
        f"{session} - ROI {roi} - {p.n_missing} frames without face - {fixes} - "
        f"{int(flagged.sum()) if flagged is not None else 0} high-motion windows"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    csv = config.DATA_DERIVED / session / f"hr_windows_{roi}.csv"
    windows_table(p, session, roi).to_csv(csv, index=False)
    plt.close(fig)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("session")
    ap.add_argument("--roi", default="combined")
    ap.add_argument("--start", type=float, help="default: just after the start flashes")
    ap.add_argument("--end", type=float, help="default: just before the end flashes")
    ap.add_argument("--no-kf-fix", action="store_true", help="skip keyframe-artefact removal")
    ap.add_argument("--no-motion-fix", action="store_true", help="skip motion regression")
    ap.add_argument("--ref", type=float, nargs=2, metavar=("LO", "HI"), help="reference HR band")
    a = ap.parse_args()
    w0, w1 = session_window(a.session)
    a.start = w0 if a.start is None else a.start
    a.end = w1 if a.end is None else a.end
    out = config.RESULTS_DEBUG / f"{a.session}_rppg_{a.roi}.png"
    s = analyze(
        a.session, a.roi, a.start, a.end, out, not a.no_kf_fix, not a.no_motion_fix,
        tuple(a.ref) if a.ref else None,
    )  # fmt: skip
    for m, v in s.items():
        ref_raw = f" in-ref {v['pct_in_ref']:3.0f}%" if "pct_in_ref" in v else ""
        ref_trk = f" in-ref {v['trk_pct_in_ref']:3.0f}%" if "trk_pct_in_ref" in v else ""
        print(
            f"{m:6s} per-window median {v['hr_median']:6.1f} "
            f"(IQR {v['hr_iqr'][0]:5.1f}-{v['hr_iqr'][1]:5.1f}){ref_raw} | tracked median "
            f"{v['trk_median']:6.1f} (IQR {v['trk_iqr'][0]:5.1f}-{v['trk_iqr'][1]:5.1f}){ref_trk}"
            f" | SNR {v['snr_median_db']:5.1f} dB | motion-flagged {v['n_flagged']}/{v['n_win']}"
        )
    print("figure:", out)
    print("readings:", config.DATA_DERIVED / a.session / f"hr_windows_{a.roi}.csv")


if __name__ == "__main__":
    main()
