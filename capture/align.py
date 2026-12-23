"""Map the fingertip PPG onto the video's timeline using the sync-LED flashes.

    python -m capture.align P01_C1_s24fe            # asks for the LED box on first run
    python -m capture.align P01_C1_s24fe --select   # re-draw the LED box
    python -m capture.align P01_C1_s24fe --roi X Y W H [--exposure 0.02]

Inputs: ``data/raw/<id>/video.mp4`` and ``data/raw/<id>/sensor.csv`` (from log_sensor).
Outputs:
  ``data/derived/<id>/gt_ppg.npz``  sensor samples on video time: t, ir, red, plus the fit
  ``data/derived/<id>/meta.json``   LED box and sync-fit summary (merged into existing meta)
  ``results/debug/<id>_sync.png``   LED brightness, detected edges, mapped sync events, PPG

Method: the LED box's signal (by default the "redness" of its reddest pixels, so the box
may be large enough to contain an LED that moves with clothing; see ``led_measure``) is
detrended with a 1.5 s running median. The known flash pattern (first and last bursts,
spaced as in the ESP log) is located by normalised cross-correlation; inside each burst
the rising edges are thresholded with hysteresis and refined to sub-frame precision from
the partly exposed frame. The edges are matched to the firmware's S events and
``t_video = a * t_esp + b`` is fitted by least squares; ``a - 1`` is the clock drift.

Deviation from the spec (section 6.3), found on the first real recordings: a global
threshold from the 5th/95th brightness percentiles fails twice over. The LED is on for
only ~1 % of a session, so the 95th percentile is an "off" frame; and clothing or hand
movement in the box changes its brightness by more than the LED does. Searching for the
flash pattern itself avoids both.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import config

log = logging.getLogger(__name__)

ON_FRAC = 0.6  # hysteresis: switch to "on" above this fraction of the off->on range
OFF_FRAC = 0.4  # ... and back to "off" below this
EDGE_FRAC = 0.1  # a frame above this fraction is (partly) lit
MATCH_TOL_S = 0.10  # flashes are 0.5 s apart, so this can't confuse neighbours
REFINE_TOL_S = 0.05
MIN_DRIFT_SPAN_S = 10.0  # need sync pairs spread over this long to estimate drift
MIN_LED_CONTRAST = 5.0  # grey levels between LED off and on, below which we give up


class SyncError(RuntimeError):
    """Alignment failed; the message says why. Never fall back silently."""


# --------------------------------------------------------------------------- sensor file
@dataclass
class SensorLog:
    d_micros: np.ndarray  # int64, unwrapped
    ir: np.ndarray
    red: np.ndarray
    s_micros: np.ndarray
    s_index: np.ndarray


def load_sensor(path: Path) -> SensorLog:
    d, s = [], []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["type"] == "D":
                d.append((int(row["micros"]), int(row["ir"]), int(row["red"])))
            elif row["type"] == "S":
                s.append((int(row["micros"]), int(row["index"])))
    if not d:
        raise SyncError(f"no sensor samples in {path}")
    da = np.array(d, dtype=np.int64)
    sa = np.array(s, dtype=np.int64).reshape(-1, 2)
    return SensorLog(da[:, 0], da[:, 1], da[:, 2], sa[:, 0], sa[:, 1])


MIN_SEGMENT_S = 2.0  # contiguous sensor stretches shorter than this are dropped


def sample_times(micros: np.ndarray, fs: float = config.FS_PPG) -> tuple[np.ndarray, np.ndarray]:
    """Sample times (s, ESP clock) for FIFO samples, and a mask of samples to keep.

    ``micros`` is when each sample was *read* from the sensor FIFO, so it jitters by a few
    ms around the true measurement time. The sensor samples on its own steady clock, so a
    straight line through (sample index, micros) gives the true times, minus a constant
    read latency that ends up in the fitted offset.

    A gap (samples lost, or stale samples left in the ESP's USB buffer from before logging
    started) breaks that line, so the stream is split at gaps and each contiguous stretch
    is fitted on its own. Stretches shorter than ``MIN_SEGMENT_S`` are dropped (mask False).
    """
    t = micros.astype(np.float64) / 1e6
    keep = np.ones(len(t), dtype=bool)
    if len(t) < 3:
        return t, keep
    out = t.copy()
    cuts = np.flatnonzero(np.diff(t) > config.SENSOR_MAX_GAP_S) + 1
    if len(cuts):
        log.warning(
            "%d gap(s) in the sensor stream (longest %.0f ms): fitting each stretch separately",
            len(cuts), np.diff(t).max() * 1e3,
        )  # fmt: skip
    for seg in np.split(np.arange(len(t)), cuts):
        if len(seg) < 3 or t[seg[-1]] - t[seg[0]] < MIN_SEGMENT_S:
            keep[seg] = False
            continue
        idx = seg - seg[0]
        slope, icpt = np.polyfit(idx, t[seg], 1)
        out[seg] = slope * idx + icpt
        if abs(1 / slope / fs - 1) > config.SENSOR_RATE_TOL:
            log.warning("sensor clock %.2f Hz differs from nominal %.0f Hz", 1 / slope, fs)
    if (~keep).any():
        log.warning("dropped %d samples in stretches shorter than %.0f s", (~keep).sum(),
                    MIN_SEGMENT_S)  # fmt: skip
    return out, keep


# --------------------------------------------------------------------------- LED edges
LED_MEASURES = ("red", "v")
RED_TOP_PX = 100  # "red" measure: mean of this many reddest pixels in the box


def led_measure(patch: np.ndarray, measure: str = "red") -> float:
    """LED signal of one BGR patch.

    ``"v"``: mean HSV-V (max of B, G, R) over the box. Works when the box hugs a still LED.
    ``"red"``: mean "redness" (R minus the larger of G and B, floored at 0) of the
    ``RED_TOP_PX`` reddest pixels. It follows a red LED anywhere inside a large box, so the
    box can cover the whole area an LED clipped to clothing moves through, and a blue or
    white garment moving in the box adds almost nothing. It stays roughly proportional to
    how long the LED was lit during the exposure, which the sub-frame refinement needs.
    """
    if measure == "v":
        return float(patch.max(axis=2).mean())
    p = patch.astype(np.int16)
    red = (p[..., 2] - np.maximum(p[..., 0], p[..., 1])).ravel()
    k = min(RED_TOP_PX, red.size)
    return float(np.maximum(np.partition(red, red.size - k)[-k:], 0).mean())


def led_brightness(
    video: Path, roi: tuple[int, int, int, int], measure: str = "red"
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame LED signal inside the box (see ``led_measure``), with true frame timestamps."""
    from rppg.video_io import iter_frames

    x, y, w, h = roi
    t, v = [], []
    for frame, ti in iter_frames(video):
        v.append(led_measure(frame[y : y + h, x : x + w], measure))
        t.append(ti)
    if not t:
        raise SyncError(f"no frames decoded from {video}")
    return np.array(t), np.array(v)


def detect_rising_edges(
    t: np.ndarray,
    v: np.ndarray,
    exposure_s: float = config.DEFAULT_EXPOSURE_S,
    levels: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Return (edge times, index of first lit frame per edge, (off level, on level)).

    ``levels`` defaults to the median and 99.5th percentile of ``v``; that only works when
    nothing but the LED changes the box's brightness (see ``detect_sync_edges``).

    Sub-frame refinement assumes a frame's timestamp is the start of its exposure window
    [t, t + E]. If the LED switches on at t_on inside that window, the frame is lit for the
    fraction f = (t + E - t_on) / E, so t_on = t + E (1 - f). If no frame is partly lit, the
    switch-on fell in the dead time between exposures and the midpoint is used. If the
    timestamp convention is different, every edge shifts by the same amount (< 1 frame),
    which only changes the fitted offset b slightly and does not affect HR comparisons.
    """
    if levels is None:
        lo, hi = float(np.median(v)), float(np.percentile(v, 99.5))
    else:
        lo, hi = levels
    if hi - lo < MIN_LED_CONTRAST:
        raise SyncError(
            f"LED box barely changes brightness (off {lo:.1f}, on {hi:.1f} of 255): "
            "is the LED inside the box and in focus?"
        )
    f = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    edges, first_lit = [], []
    on = False
    for k in range(len(f)):
        if not on and f[k] > ON_FRAC:
            on = True
            j = k
            while j > 0 and f[j - 1] > EDGE_FRAC:
                j -= 1
            period = float(np.median(np.diff(t[max(j - 5, 0) : j + 6]))) if len(t) > 1 else 1 / 30
            e = min(exposure_s, period)
            if f[j] < 1 - EDGE_FRAC or j == 0:
                t_on = t[j] + e * (1.0 - f[j])
            else:
                gap_start = min(t[j - 1] + e, t[j])
                t_on = 0.5 * (gap_start + t[j])
            edges.append(t_on)
            first_lit.append(j)
        elif on and f[k] < OFF_FRAC:
            on = False
    return np.array(edges), np.array(first_lit, dtype=int), (lo, hi)


def sync_bursts(s_times: np.ndarray, gap_s: float = 2.0) -> list[np.ndarray]:
    """Split the sync events into bursts (flashes closer together than ``gap_s``)."""
    s = np.sort(s_times)
    cuts = np.flatnonzero(np.diff(s) > gap_s) + 1
    return np.split(s, cuts)


def detrend_brightness(t: np.ndarray, v: np.ndarray, window_s: float = 1.5) -> np.ndarray:
    """Remove slow brightness changes (body movement, auto-exposure drift) from the LED box.

    A running median over ``window_s`` (much longer than one 0.2 s flash) follows the
    background but not the flashes, so the flashes stand out as positive pulses.
    """
    from scipy.ndimage import median_filter

    dt = float(np.median(np.diff(t)))
    size = max(3, int(round(window_s / dt)) | 1)
    return v - median_filter(v, size=size, mode="nearest")


def _pulse_train(t_rel: np.ndarray, starts: np.ndarray, on_s: float) -> np.ndarray:
    p = np.zeros_like(t_rel)
    for s0 in starts:
        p[(t_rel >= s0) & (t_rel < s0 + on_s)] = 1.0
    return p


def detect_sync_edges(
    t: np.ndarray,
    v: np.ndarray,
    s_times: np.ndarray,
    exposure_s: float = config.DEFAULT_EXPOSURE_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the LED rising edges of the first and last sync bursts in a real recording.

    Real boxes also change brightness when the participant moves (clothing, hands), often
    by more than the LED, so a global threshold fails. Instead the known flash pattern is
    searched for: the detrended brightness is correlated with the expected pulse train of
    the first and last bursts *together*, keeping their spacing from the ESP log (clock
    drift over a minute is < 1 ms). Movement does not produce that exact pattern. Edges are
    then measured inside each burst with levels taken from that burst alone.

    Returns (edge times, detrended brightness).
    """
    vd = detrend_brightness(t, v)
    bursts = sync_bursts(s_times)
    first, last = bursts[0], bursts[-1]
    on_s = config.SYNC_ON_MS / 1e3
    # Uniform grid for the correlation search
    dt = float(np.median(np.diff(t)))
    grid = np.arange(t[0], t[-1], dt)
    vg = np.interp(grid, t, vd)
    rel = np.concatenate([first - first[0], last - first[0]])  # pattern, first flash at 0
    span = rel.max() + on_s
    n_span = int(np.ceil(span / dt))
    if n_span >= len(grid):
        raise SyncError("video is shorter than the sync pattern: was it stopped too early?")
    template = _pulse_train(np.arange(n_span) * dt, rel, on_s)
    template -= template.mean()
    # Score every start position (normalised so bright noise can't win by amplitude alone)
    from numpy.lib.stride_tricks import sliding_window_view

    win = sliding_window_view(vg, n_span)
    win_c = win - win.mean(axis=1, keepdims=True)
    score = win_c @ template / (np.linalg.norm(win_c, axis=1) * np.linalg.norm(template) + 1e-9)
    k0 = int(np.argmax(score))
    if score[k0] < 0.3:
        raise SyncError(
            f"no sync-flash pattern found in the LED box (best match {score[k0]:.2f}): "
            "is the LED inside the box for both bursts?"
        )
    t_start = grid[k0]
    edges = []
    for burst in (first, last):
        b0 = t_start + (burst[0] - first[0])
        sel = (t >= b0 - 0.4) & (t <= b0 + (burst[-1] - burst[0]) + on_s + 0.4)
        seg_t, seg_v = t[sel], vd[sel]
        lit = _pulse_train(seg_t - b0, burst - burst[0], on_s) > 0
        if lit.sum() == 0 or (~lit).sum() == 0:
            raise SyncError("sync burst falls outside the video")
        lo, hi = float(np.median(seg_v[~lit])), float(np.percentile(seg_v[lit], 75))
        e, _, _ = detect_rising_edges(seg_t, seg_v, exposure_s, levels=(lo, hi))
        edges.extend(e)
    return np.array(edges), vd


# --------------------------------------------------------------------------- matching + fit
@dataclass
class SyncFit:
    a: float
    b: float
    residual_rms_s: float
    drift_ppm: float
    n_matched: int
    n_edges: int
    n_sync: int
    drift_fitted: bool
    pairs: list[tuple[float, float]]  # (t_esp, t_video)


def _match(edges: np.ndarray, s: np.ndarray, a: float, b: float, tol: float):
    pairs = []
    used = set()
    for si in s:
        pred = a * si + b
        k = int(np.argmin(np.abs(edges - pred)))
        if abs(edges[k] - pred) <= tol and k not in used:
            used.add(k)
            pairs.append((si, edges[k]))
    return pairs


def _fit(pairs) -> tuple[float, float, bool]:
    p = np.array(pairs)
    if p[:, 0].max() - p[:, 0].min() >= MIN_DRIFT_SPAN_S:
        a, b = np.polyfit(p[:, 0], p[:, 1], 1)
        return float(a), float(b), True
    return 1.0, float(np.mean(p[:, 1] - p[:, 0])), False


def match_and_fit(edges: np.ndarray, s_times: np.ndarray) -> SyncFit:
    """Match video LED edges to ESP sync events and fit t_video = a * t_esp + b.

    Every (edge, event) pair is tried as an anchor for the offset; the anchor that matches
    the most events wins (ties: lowest residual). Spurious edges (a hand crossing the LED)
    and a missed flash are tolerated. Raises SyncError when the result can't be trusted.
    """
    if len(edges) == 0 or len(s_times) == 0:
        raise SyncError(f"nothing to match: {len(edges)} LED edges, {len(s_times)} sync events")
    best = None
    for e in edges:
        for si in s_times:
            pairs = _match(edges, s_times, 1.0, e - si, MATCH_TOL_S)
            p = np.array(pairs)
            res = float(np.sqrt(np.mean((p[:, 1] - p[:, 0] - (e - si)) ** 2)))
            key = (len(pairs), -res)
            if best is None or key > best[0]:
                best = (key, pairs)
    pairs = best[1]
    a, b, drift_fitted = _fit(pairs)
    pairs = _match(edges, s_times, a, b, REFINE_TOL_S) or pairs
    a, b, drift_fitted = _fit(pairs)
    p = np.array(pairs)
    resid = p[:, 1] - (a * p[:, 0] + b)
    fit = SyncFit(
        a=a,
        b=b,
        residual_rms_s=float(np.sqrt(np.mean(resid**2))),
        drift_ppm=(a - 1.0) * 1e6,
        n_matched=len(pairs),
        n_edges=len(edges),
        n_sync=len(s_times),
        drift_fitted=drift_fitted,
        pairs=[(float(x), float(y)) for x, y in pairs],
    )
    if fit.n_matched < config.MIN_SYNC_MATCHES:
        raise SyncError(
            f"only {fit.n_matched} of {fit.n_sync} sync events matched an LED flash "
            f"({fit.n_edges} flashes found in the video)"
        )
    if fit.residual_rms_s > config.MAX_SYNC_RESIDUAL_S:
        raise SyncError(f"sync residual {fit.residual_rms_s * 1e3:.1f} ms exceeds the limit")
    return fit


# --------------------------------------------------------------------------- session level
def _load_meta(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def select_led_roi(video: Path) -> tuple[int, int, int, int]:
    """Let the user draw a box around the LED on a frame from the first second."""
    import cv2

    from rppg.video_io import read_frame_at

    frame = read_frame_at(video, 0.5)
    scale = min(1.0, 900 / frame.shape[0], 1600 / frame.shape[1])
    shown = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
    win = "Draw a box around the sync LED, then press Enter"
    x, y, w, h = cv2.selectROI(win, shown, showCrosshair=False)
    cv2.destroyWindow(win)
    if w == 0 or h == 0:
        raise SyncError("no LED box selected")
    return tuple(int(round(c / scale)) for c in (x, y, w, h))  # type: ignore[return-value]


def plot_sync(path: Path, t, v, edges, fit: SyncFit, s_times, t_ppg, ir) -> None:
    """Debug plot. ``v`` is the detrended LED-box brightness used for detection."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import butter, sosfiltfilt

    mapped = fit.a * s_times + fit.b
    fig, ax = plt.subplots(4, 1, figsize=(11, 10))
    ax[0].plot(t, v, lw=0.7, color="0.3")
    for e in edges:
        ax[0].axvline(e, color="tab:green", lw=0.8)
    ax[0].plot([], [], color="tab:green", label="detected LED edges")
    for m in mapped:
        ax[0].axvline(m, color="tab:red", lw=0.6, ls=":")
    ax[0].plot([], [], color="tab:red", ls=":", label="sync events (mapped)")
    ax[0].set_title(
        f"{path.stem}: residual {fit.residual_rms_s * 1e3:.1f} ms RMS, drift "
        f"{fit.drift_ppm:+.0f} ppm{'' if fit.drift_fitted else ' (not fitted)'}, "
        f"{fit.n_matched}/{fit.n_sync} matched"
    )
    ax[0].set_ylabel("LED box V (detrended)")
    ax[0].legend(loc="upper center", fontsize=8, ncol=3)
    bursts = sync_bursts(s_times)
    groups = [fit.a * bursts[0] + fit.b, fit.a * bursts[-1] + fit.b]
    for axi, g, name in zip(ax[1:3], groups, ("start burst", "end burst"), strict=False):
        if len(g) == 0:
            continue
        sel = (t > g.min() - 0.5) & (t < g.max() + 0.7)
        axi.plot(t[sel], v[sel], ".-", lw=0.7, ms=3, color="0.3")
        for e in edges[(edges > g.min() - 0.5) & (edges < g.max() + 0.7)]:
            axi.axvline(e, color="tab:green", lw=1)
        for m in g:
            axi.axvline(m, color="tab:red", lw=1, ls=":")
        axi.set_ylabel(name)
    fs = 1 / np.median(np.diff(t_ppg))
    sos = butter(3, list(config.PPG_BAND_HZ), btype="band", fs=fs, output="sos")
    cuts = np.flatnonzero(np.diff(t_ppg) > config.SENSOR_MAX_GAP_S) + 1
    shown = []
    for seg in np.split(np.arange(len(t_ppg)), cuts):  # filter each stretch, not across gaps
        if len(seg) > 30:
            x = -sosfiltfilt(sos, ir[seg])
            ax[3].plot(t_ppg[seg], x, lw=0.6, color="tab:blue")
            shown.append(x[int(fs) : -int(fs)] if len(x) > 3 * fs else x)
    if shown:  # robust y-range: finger placement transients would squash the pulse
        lim = 4 * np.percentile(np.abs(np.concatenate(shown)), 90)
        ax[3].set_ylim(-lim, lim)
    ax[3].set_ylabel("IR (band-passed, inverted)")
    ax[3].set_xlabel("video time (s)")
    ax[3].set_xlim(t[0], t[-1])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def analysis_window(s_times: np.ndarray, a: float, b: float) -> tuple[float, float] | None:
    """Video-time span between the sync bursts (``config.ANALYSIS_MARGIN_S`` inside them)."""
    bursts = sync_bursts(s_times)
    if len(bursts) < 2:
        return None
    before, after = config.ANALYSIS_MARGIN_S
    return (
        round(float(a * bursts[0][-1] + b) + before, 2),
        round(float(a * bursts[-1][0] + b) - after, 2),
    )


def align_session(
    session: str,
    video: Path | None = None,
    roi: tuple[int, int, int, int] | None = None,
    select: bool = False,
    exposure_s: float | None = None,
    measure: str | None = None,
) -> SyncFit:
    video = video or config.DATA_RAW / session / "video.mp4"
    sensor_csv = config.DATA_RAW / session / "sensor.csv"
    out_dir = config.DATA_DERIVED / session
    meta_path = out_dir / "meta.json"
    meta = _load_meta(meta_path)

    if roi is None and not select and "led_roi" in meta:
        roi = tuple(meta["led_roi"])  # type: ignore[assignment]
    if roi is None:
        roi = select_led_roi(video)
    exposure_s = exposure_s or meta.get("exposure_s") or config.DEFAULT_EXPOSURE_S
    measure = measure or meta.get("led_measure") or "red"

    sl = load_sensor(sensor_csv)
    t, v = led_brightness(video, roi, measure)
    s_times = sl.s_micros / 1e6
    edges, vd = detect_sync_edges(t, v, s_times, exposure_s)
    fit = match_and_fit(edges, s_times)
    if not fit.drift_fitted:
        log.warning("sync pairs span < %.0f s: offset only, no drift correction", MIN_DRIFT_SPAN_S)

    t_esp, keep = sample_times(sl.d_micros)
    t_ppg = fit.a * t_esp[keep] + fit.b
    ir = sl.ir[keep].astype(np.float64)
    red = sl.red[keep].astype(np.float64)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "gt_ppg.npz",
        t=t_ppg,
        ir=ir,
        red=red,
        a=fit.a,
        b=fit.b,
        residual_s=fit.residual_rms_s,
        drift_ppm=fit.drift_ppm,
        n_matched=fit.n_matched,
    )
    sync_summary = {k: val for k, val in asdict(fit).items() if k != "pairs"}
    meta.update({"led_roi": list(roi), "led_measure": measure, "exposure_s": exposure_s,
                 "sync": sync_summary,
                 "analysis_window": analysis_window(s_times, fit.a, fit.b)})  # fmt: skip
    meta_path.write_text(json.dumps(meta, indent=2))
    plot_sync(
        config.RESULTS_DEBUG / f"{session}_sync.png",
        t, vd, edges, fit, s_times, t_ppg, ir,
    )  # fmt: skip
    return fit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session")
    ap.add_argument("--video", type=Path, help="default: data/raw/<session>/video.mp4")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--select", action="store_true", help="re-draw the LED box")
    ap.add_argument("--exposure", type=float, help="shutter time in s (default from meta)")
    ap.add_argument("--measure", choices=LED_MEASURES, help="LED signal (default red)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        fit = align_session(
            a.session, a.video, tuple(a.roi) if a.roi else None, a.select, a.exposure,
            a.measure,
        )  # fmt: skip
    except SyncError as e:
        print(f"ALIGNMENT FAILED: {e}", file=sys.stderr)
        return 1
    print(
        f"{a.session}: matched {fit.n_matched}/{fit.n_sync} sync events "
        f"({fit.n_edges} LED flashes), residual {fit.residual_rms_s * 1e3:.1f} ms RMS, "
        f"drift {fit.drift_ppm:+.1f} ppm, offset {fit.b:.3f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
