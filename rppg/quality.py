"""Signal quality: spectral SNR of a pulse window (de Haan & Jeanne 2013 style)."""

from __future__ import annotations

import numpy as np

import config


def spectral_snr_db(
    freqs: np.ndarray,
    power: np.ndarray,
    f_hr: float,
    band: tuple[float, float] = config.HR_BAND_HZ,
    tol: float = config.SNR_TOL_HZ,
) -> float:
    """SNR (dB) = power within ``+-tol`` of the HR peak and its first harmonic, divided by the
    remaining power inside ``band``. Higher is better; ~0 dB or below means unreliable."""
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    sig = in_band & ((np.abs(freqs - f_hr) <= tol) | (np.abs(freqs - 2 * f_hr) <= tol))
    noise = in_band & ~sig
    ps, pn = power[sig].sum(), power[noise].sum()
    if pn <= 0 or ps <= 0:
        return float("nan")
    return float(10 * np.log10(ps / pn))
