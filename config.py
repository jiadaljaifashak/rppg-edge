"""Project-wide constants: paths, signal-processing parameters, condition codes, ROI indices.

Everything tunable lives here so that algorithm modules contain no magic numbers.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"  # gitignored: videos, raw sensor logs
DATA_DERIVED = ROOT / "data" / "derived"  # committed: traces only, no images
RESULTS = ROOT / "results"
RESULTS_DEBUG = RESULTS / "debug"
MODELS = ROOT / "models"
VIZ_DIR = DATA_RAW / "_viz"  # ROI visualisations show faces -> keep inside data/raw/

# --------------------------------------------------------------------------- MediaPipe
FACE_LANDMARKER_MODEL = MODELS / "face_landmarker.task"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
# Landmark detection runs on a downscaled copy of the frame (long side, px); ROI means are
# always computed at full resolution.
LANDMARK_MAX_SIDE = 640

# --------------------------------------------------------------------------- ROIs
# Polygon vertex indices into the 478-point MediaPipe face mesh, ordered around the outline.
# "_r" / "_l" are the *participant's* right / left (image left / right on a non-mirrored rear
# camera). TODO(jiad): verify on a real recording with `python -m rppg.roi <video> --viz`
# and adjust if a polygon touches eyebrows, eyes, nostrils, mouth or hairline.
ROI_POLYGONS: dict[str, list[int]] = {
    "forehead": [69, 108, 151, 337, 299, 333, 336, 9, 107, 104],
    "cheek_r": [101, 118, 117, 123, 187, 207, 205, 36],
    "cheek_l": [330, 347, 346, 352, 411, 427, 425, 266],
}
ROI_NAMES: list[str] = list(ROI_POLYGONS)  # combined ROI is appended as "combined"

# Optional YCrCb skin mask (off by default; enable with --skin-mask)
SKIN_CR_RANGE = (133, 173)
SKIN_CB_RANGE = (77, 127)

# --------------------------------------------------------------------------- signal processing
FS_RPPG = 30.0  # Hz, uniform resampling grid for rPPG traces
FS_PPG = 100.0  # Hz, MAX30102 sample rate
HR_BAND_HZ = (0.7, 3.0)  # 42-180 bpm
BANDPASS_ORDER = 3
WINDOW_S = 10.0  # HR window length
STEP_S = 1.0  # HR window step
METHOD_WINDOW_S = 1.6  # CHROM / POS short window
HR_RESOLUTION_BPM = 0.1  # zero-padded FFT resolution target
SNR_TOL_HZ = 0.1  # +-tolerance around the HR peak and its 1st harmonic for SNR
METHODS = ("GREEN", "CHROM", "POS")
# Keyframe (GOP) artefact removal, rppg/compression.py. Template is averaged over +-N GOPs;
# acts as a comb notch of about +-60/(2N+1) bpm around 60 / 120 / 180 bpm.
KF_FIX = True
KF_FIX_HALF_GOPS = 10
# HR tracking across windows, rppg/tracking.py (set a priori, not tuned on recordings)
TRACK_GRID_BPM = 0.5
TRACK_SIGMA_BPM = 4.0  # s.d. of HR change per 1 s step
# Motion handling, rppg/motion.py
MOTION_FIX = True
MOTION_WIN_S = 4.0  # regression window (Hann overlap-add, 50 % hop)
MOTION_MAX_SPEED = 0.5  # face-sizes/s (95th pct in a window) above which a window is flagged

# Ground-truth PPG (gt/ppg_hr.py)
PPG_BAND_HZ = (0.5, 5.0)
PPG_MIN_PEAK_DIST_S = 0.33
PPG_MIN_BEATS = 5
PPG_MAX_IBI_CV = 0.25

# --------------------------------------------------------------------------- protocol
CONDITIONS: dict[str, str] = {
    "C1": "still, room light",
    "C2": "still, dim light",
    "C3": "still, side lamp only",
    "C4": "talking",
    "C5": "slow head turns",
    "C6": "still, after 20 squats",
    # Added 21 Dec 2026 (not in the original protocol): the phone's normal video mode, with
    # auto exposure / white balance / focus, to show what the manual Pro Video settings buy.
    "C7": "still, room light, default camera mode (auto settings)",
}
DEVICES = ("s24fe", "tabs10fe", "droidcam")
# Optional _night: the same condition repeated after dark (no daylight through the curtains)
SESSION_ID_PATTERN = r"^P(\d{2})_C([1-7])_(s24fe|tabs10fe|droidcam)(_night)?$"

# --------------------------------------------------------------------------- hardware (M1)
SERIAL_PORT = "COM3"  # ESP32-C3 SuperMini native USB on the recording PC; override with --port
SERIAL_BAUD = 115200
SYNC_FLASHES = 3
SYNC_ON_MS = 200
SYNC_OFF_MS = 300
SESSION_DURATION_S = 90.0  # default logging time between the start and end sync bursts
START_DELAY_S = 12.0  # after Enter: time to settle (finger on sensor, sit still) before sync
SENSOR_RATE_TOL = 0.02  # warn if the measured sample rate is off by more than 2 %
SENSOR_MAX_GAP_S = 0.030  # warn on gaps between samples longer than this
FINGER_IR_MIN = 50_000  # IR below this means no finger on the sensor
MAX_SYNC_RESIDUAL_S = 0.050
MIN_SYNC_MATCHES = 3
# Analysed part of a recording: this long after the last start flash until this long before the
# first end flash, so settling down and getting up are never analysed
ANALYSIS_MARGIN_S = (1.5, 0.5)
# Shutter time assumed when refining LED edges to sub-frame precision (spec: 1/50 or 1/100).
# Recorded per session in meta.json; this is only the fallback.
DEFAULT_EXPOSURE_S = 1 / 50
