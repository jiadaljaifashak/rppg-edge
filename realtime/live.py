"""Heart rate from a stream of frames, using only frames that have already arrived.

``LiveEstimator`` takes one colour reading per frame and gives a new heart rate once a second.
It reuses the offline steps (keyframe fix, motion regression, POS, band-pass, tracking) but runs
them on a rolling buffer, so nothing can look ahead. That costs accuracy compared with the
offline result: filters are least reliable at the newest edge of the data.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

import config
from rppg.compression import remove_keyframe_artifact
from rppg.hr import bandpass, interp_nans, resample_uniform
from rppg.methods import apply_method
from rppg.motion import motion_references, regress_motion
from rppg.tracking import bpm_grid, window_spectra

BUFFER_S = 20.0  # cleaning uses this much history; heart rate uses the newest 10 s of it
MAX_MISSING = 0.5  # no reading if the face was lost in more than this share of the window


class ForwardTracker:
    """One step at a time version of ``viterbi_track(causal=True)``."""

    def __init__(self) -> None:
        self.grid = bpm_grid()
        s = config.TRACK_SIGMA_BPM * config.STEP_S
        self._trans = -0.5 * ((self.grid[:, None] - self.grid[None, :]) / s) ** 2
        self._score: np.ndarray | None = None

    def step(self, power: np.ndarray) -> float:
        """``power``: normalised spectrum on ``grid`` for the newest window."""
        emis = np.log(np.maximum(power, 1e-6 / len(self.grid)))
        if self._score is None:
            self._score = emis.copy()
        else:
            self._score = (self._score[None, :] + self._trans).max(axis=1) + emis
            self._score -= self._score.max()
        return float(self.grid[np.argmax(self._score)])


@dataclass
class Reading:
    t: float  # end of the 10 s window (s)
    hr_bpm: float  # NaN if there was too little face in the window


class LiveEstimator:
    def __init__(self, method: str = "POS", fs: float = config.FS_RPPG) -> None:
        self.method, self.fs = method, fs
        self._buf: deque = deque()
        self._tracker = ForwardTracker()
        self._next: float | None = None
        self.pulse_t, self.pulse = np.empty(0), np.empty(0)  # newest pulse signal, for display

    def add(
        self, t: float, rgb: np.ndarray, head: np.ndarray, keyframe: bool = False
    ) -> Reading | None:
        """Add one frame (NaNs if no face); returns a reading when a new second is complete.

        ``keyframe`` is known for video files only. A camera gives raw frames without them.
        """
        reading = None
        if self._next is None:  # whole-second grid, as in the evaluation
            self._next = float(np.ceil(t)) + config.WINDOW_S
        if t > self._next + 1e-9:  # this frame is the first one after the window
            reading = self._update(self._next)
            self._next = float(np.floor(t)) + config.STEP_S if t - self._next > 1 else (
                self._next + config.STEP_S
            )  # fmt: skip
        self._buf.append((t, np.asarray(rgb, float), np.asarray(head, float), bool(keyframe)))
        while self._buf[0][0] < t - BUFFER_S - config.STEP_S:
            self._buf.popleft()
        return reading

    def _update(self, end: float) -> Reading:
        none = Reading(end, float("nan"))
        t = np.array([b[0] for b in self._buf])
        rgb = np.array([b[1] for b in self._buf])
        in_win = t >= end - config.WINDOW_S
        ok = np.isfinite(rgb).all(axis=1)
        if in_win.sum() < config.WINDOW_S * 5 or ok[in_win].mean() < 1 - MAX_MISSING:
            return none
        x = interp_nans(rgb, t)
        key = np.array([b[3] for b in self._buf])
        if config.KF_FIX and key.any():
            x = remove_keyframe_artifact(x, key)
        tu, xu = resample_uniform(t, x, self.fs)
        if config.MOTION_FIX:
            refs = motion_references(np.array([b[2] for b in self._buf]), t)
            xu = regress_motion(xu, resample_uniform(t, refs, self.fs)[1], self.fs)
        pulse = bandpass(apply_method(self.method, xu, self.fs), self.fs)
        self.pulse_t, self.pulse = tu, pulse
        # the newest 10 s; ends within one frame of ``end``
        n = int(config.WINDOW_S * self.fs)
        if len(pulse) < n:
            return none
        start = np.array([tu[-n]])
        power, _ = window_spectra(tu, pulse, self.fs, start, self._tracker.grid)
        return Reading(end, self._tracker.step(power[0]))


def run_on_traces(session: str, start: float, end: float | None) -> list[Reading]:
    """Feed a session's saved colour traces through the live estimator (no video needed)."""
    d = np.load(config.DATA_DERIVED / session / "rgb_traces.npz")
    k = list(d["roi_names"]).index("combined")
    est, out = LiveEstimator(), []
    stop = end if end is not None else np.inf
    for t, rgb, head, key in zip(d["t"], d["rgb"][:, k], d["head"], d["keyframe"], strict=True):
        if start <= t <= stop + 0.1:  # a frame just after the end completes the last window
            r = est.add(float(t), rgb, head, bool(key))
            if r is not None:
                out.append(r)
    return out
