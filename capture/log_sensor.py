"""Log the MAX30102 fingertip PPG for one session, with sync flashes at start and end.

    python -m capture.log_sensor --session P01_C1_s24fe [--port COM3] [--duration 90]

Sequence: check the firmware answers, wait for Enter (``--no-wait`` skips this), blue LED on,
count down ``--delay`` s (default 12; logging already runs), send ``b`` (start sync: 3 flashes),
log for ``--duration`` seconds, send ``b`` again (end sync), wait for the flashes to finish,
stop. Start the phone recording *before* running this and stop it *after* it finishes,
so both sync bursts are on video.

Output: ``data/raw/<session>/sensor.csv`` with columns ``type,micros,ir,red,index,host_time``
(``type`` D = sample, S = sync LED on). ``micros`` is unwrapped across the ESP32's 32-bit
rollover. The file is raw data and stays in the gitignored ``data/raw/``.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import config

log = logging.getLogger(__name__)

COLUMNS = ["type", "micros", "ir", "red", "index", "host_time"]
WRAP = 1 << 32


@dataclass
class Record:
    type: str  # "D" sample, "S" sync, "I" info
    micros: int | None = None
    ir: int | None = None
    red: int | None = None
    index: int | None = None
    text: str = ""


def parse_line(line: str) -> Record | None:
    """Parse one firmware line; return None for anything malformed (e.g. a torn first line)."""
    parts = line.strip().split(",")
    try:
        if parts[0] == "D" and len(parts) == 4:
            return Record("D", micros=int(parts[1]), ir=int(parts[2]), red=int(parts[3]))
        if parts[0] == "S" and len(parts) == 3:
            return Record("S", micros=int(parts[1]), index=int(parts[2]))
        if parts[0] == "I":
            return Record("I", text=",".join(parts[1:]))
    except ValueError:
        return None
    return None


class MicrosUnwrapper:
    """Undo the ESP32 ``micros()`` rollover (every ~71.6 min).

    A backwards jump of more than half the range is a wrap. Small backwards steps are real:
    S lines are stamped at the LED switch-on and D lines at FIFO read, so they can interleave
    out of order by a few ms.
    """

    def __init__(self) -> None:
        self.offset = 0
        self.last: int | None = None

    def __call__(self, raw: int) -> int:
        if self.last is not None and raw < self.last - WRAP // 2:
            self.offset += WRAP
        self.last = raw
        return raw + self.offset


@dataclass
class LogStats:
    n_samples: int = 0
    n_sync: int = 0
    rate_hz: float = float("nan")
    max_gap_s: float = float("nan")
    n_gaps: int = 0
    ir_mean: float = float("nan")
    warnings: list[str] = field(default_factory=list)


def sample_stats(micros: np.ndarray, ir: np.ndarray, n_sync: int) -> LogStats:
    """Sample-rate, gap and finger checks for a finished log."""
    st = LogStats(n_samples=len(micros), n_sync=n_sync)
    if len(micros) < 2:
        st.warnings.append("fewer than 2 samples logged")
        return st
    t = micros.astype(np.float64) / 1e6
    dt = np.diff(t)
    st.rate_hz = (len(t) - 1) / (t[-1] - t[0])
    st.max_gap_s = float(dt.max())
    st.n_gaps = int((dt > config.SENSOR_MAX_GAP_S).sum())
    st.ir_mean = float(ir.mean())
    if abs(st.rate_hz / config.FS_PPG - 1) > config.SENSOR_RATE_TOL:
        st.warnings.append(f"sample rate {st.rate_hz:.2f} Hz is off from {config.FS_PPG} Hz")
    if st.n_gaps:
        st.warnings.append(
            f"{st.n_gaps} gaps longer than {config.SENSOR_MAX_GAP_S * 1e3:.0f} ms "
            f"(max {st.max_gap_s * 1e3:.0f} ms)"
        )
    if st.ir_mean < config.FINGER_IR_MIN:
        st.warnings.append(f"mean IR {st.ir_mean:.0f} is low: finger probably not on the sensor")
    expected = 2 * config.SYNC_FLASHES
    if n_sync != expected:
        st.warnings.append(f"{n_sync} sync events logged, expected {expected}")
    return st


# Status cues on the ESP32's blue onboard LED, so a session can run with the PC monitor off
STATUS_ON, STATUS_WARN, STATUS_OFF = b"r", b"w", b"x"
FINGER_CHECK_S = 2.0
FLUSH_S = 1.0  # discard this long after Enter: stale buffered lines + the overflow gap


def run(
    port: str,
    out_path: Path,
    duration_s: float,
    settle_s: float = 1.0,
    before_start: Callable[[], None] | None = None,
) -> LogStats:
    import serial  # imported here so the parsing helpers are usable without pyserial

    blink_s = config.SYNC_FLASHES * (config.SYNC_ON_MS + config.SYNC_OFF_MS) / 1e3
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port, config.SERIAL_BAUD, 0.05
    ser.dtr = ser.rts = False  # don't toggle the ESP32's reset/boot lines on open
    ser.open()
    unwrap = MicrosUnwrapper()
    d_micros: list[int] = []
    d_ir: list[int] = []
    n_sync = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ser.reset_input_buffer()
        ser.write(b"p")
        if not _wait_for(ser, "I,pong", 2.0):
            raise RuntimeError(
                f"no reply from the logger firmware on {port} (is the Arduino Serial Monitor "
                "open? is max30102_logger uploaded?)"
            )
        if before_start is not None:
            before_start()  # e.g. wait for Enter; the board was checked first
        # While nobody reads the port the ESP32 stalls with stale lines in its USB buffer
        # and the sensor FIFO overflows. Read and discard for a moment so the log starts
        # with fresh, continuous samples.
        flush_end = time.time() + FLUSH_S
        while time.time() < flush_end:
            ser.read(65536)
        ser.reset_input_buffer()
        ser.write(STATUS_ON)
        status = STATUS_ON
        with out_path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(COLUMNS)
            t0 = time.time()
            # (time after t0, command) schedule
            plan = [(settle_s, b"b"), (settle_s + blink_s + duration_s, b"b")]
            stop_at = settle_s + 2 * blink_s + duration_s + 0.5
            next_report = settle_s + blink_s + 10.0
            next_finger_check = FINGER_CHECK_S
            last_countdown = None
            buf = b""
            while (el := time.time() - t0) < stop_at:
                if el < settle_s:
                    left = int(np.ceil(settle_s - el))
                    if left != last_countdown:
                        last_countdown = left
                        recent = np.mean(d_ir[-50:]) if d_ir else 0.0
                        finger = "finger OK" if recent >= config.FINGER_IR_MIN else "NO FINGER"
                        print(f"  sync flashes in {left:2d} s   ({finger})", flush=True)
                while plan and el >= plan[0][0]:
                    ser.write(plan.pop(0)[1])
                    which = "START" if len(plan) == 1 else "END"
                    print(f">>> {which} sync flashes now - sit still", flush=True)
                chunk = ser.read(8192)
                if not chunk:
                    continue
                host_t = time.time()
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for raw in lines:
                    rec = parse_line(raw.decode(errors="replace"))
                    if rec is None:
                        continue
                    if rec.type == "I":
                        log.info("firmware: %s", rec.text)
                        continue
                    m = unwrap(rec.micros)
                    if rec.type == "D":
                        w.writerow(["D", m, rec.ir, rec.red, "", f"{host_t:.6f}"])
                        d_micros.append(m)
                        d_ir.append(rec.ir)
                    else:
                        w.writerow(["S", m, "", "", rec.index, f"{host_t:.6f}"])
                        n_sync += 1
                if el >= next_report:
                    recent = np.mean(d_ir[-100:]) if d_ir else 0.0
                    finger = "" if recent >= config.FINGER_IR_MIN else "  <-- NO FINGER?"
                    print(f"  {el:5.0f} s  samples {len(d_micros):6d}  IR {recent:8.0f}{finger}")
                    next_report += 10.0
                if el >= next_finger_check:
                    on_finger = bool(d_ir) and np.mean(d_ir[-50:]) >= config.FINGER_IR_MIN
                    want = STATUS_ON if on_finger else STATUS_WARN
                    if want != status:
                        ser.write(want)
                        status = want
                    next_finger_check += FINGER_CHECK_S
        ser.write(STATUS_OFF)  # blue LED off = done, stop the phone recording
    except Exception:
        try:
            ser.write(STATUS_WARN)  # leave it blinking so a failure is visible
        except Exception:  # noqa: BLE001 - best effort, the port may be gone
            pass
        raise
    finally:
        ser.close()
    return sample_stats(np.array(d_micros), np.array(d_ir), n_sync)


def _wait_for(ser, text: str, timeout_s: float) -> bool:
    end = time.time() + timeout_s
    buf = b""
    while time.time() < end:
        buf += ser.read(4096)
        if text.encode() in buf:
            return True
    return False


MIN_GOOD_FRAC = 0.8  # below this share of usable windows, recommend recording again


def pulse_quality(path: Path) -> tuple[int, int]:
    """(usable, total) 10 s windows of finger pulse between the two sync bursts.

    Uses the same beat and quality rules as the ground truth (``gt.ppg_hr``), so a weak
    signal is found while the participant is still seated. It only looks at the finger
    sensor, never at the camera result, so re-recording on it does not bias the comparison.
    """
    from capture.align import load_sensor, sample_times
    from gt.ppg_hr import uniform_ppg, windowed_gt_hr

    sl = load_sensor(path)
    if len(sl.s_micros) < 2 * config.SYNC_FLASHES:
        return 0, 0
    t, keep = sample_times(sl.d_micros)
    if keep.sum() < config.WINDOW_S * config.FS_PPG:
        return 0, 0
    up = uniform_ppg(t[keep], sl.ir[keep].astype(float))
    start = sl.s_micros[config.SYNC_FLASHES - 1] / 1e6
    end = sl.s_micros[-config.SYNC_FLASHES] / 1e6
    df = windowed_gt_hr(up, np.arange(start, end - config.WINDOW_S, config.STEP_S))
    return int(df.valid.sum()), len(df)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--session", required=True, help="session id, e.g. P01_C1_s24fe")
    ap.add_argument("--port", default=config.SERIAL_PORT)
    ap.add_argument("--duration", type=float, default=config.SESSION_DURATION_S)
    ap.add_argument("--out", type=Path, help="default: data/raw/<session>/sensor.csv")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sensor.csv")
    ap.add_argument(
        "--no-wait", action="store_true", help="start at once instead of waiting for Enter"
    )
    ap.add_argument(
        "--delay",
        type=float,
        default=config.START_DELAY_S,
        help=f"seconds between Enter and the start flashes (default {config.START_DELAY_S:g})",
    )
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    out = a.out or config.DATA_RAW / a.session / "sensor.csv"
    if out.exists() and not a.force:
        print(f"{out} exists; use --force to overwrite", file=sys.stderr)
        return 2

    def wait_for_enter() -> None:
        print(
            "\nBoard OK. Now:\n"
            "  1. start the phone recording (sync LED in the frame)\n"
            "  2. put your finger on the sensor\n"
            f"  3. press Enter here; the sync LED flashes after a {a.delay:g} s countdown\n"
            "Wait for DONE before stopping the phone recording.\n"
        )
        input("Press Enter to start... ")

    print(f"Session {a.session}: {a.duration:.0f} s, saving to {out}")
    try:
        st = run(
            a.port,
            out,
            a.duration,
            settle_s=a.delay,
            before_start=None if a.no_wait else wait_for_enter,
        )
    except Exception as e:  # serial errors, no firmware reply
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print("\n>>> DONE - stop the phone recording now.\n")
    print(
        f"done: {st.n_samples} samples at {st.rate_hz:.2f} Hz, {st.n_sync} sync events, "
        f"max gap {st.max_gap_s * 1e3:.1f} ms, mean IR {st.ir_mean:.0f}"
    )
    for wmsg in st.warnings:
        print("WARNING:", wmsg)
    good, total = pulse_quality(out)
    if total:
        ok = good >= MIN_GOOD_FRAC * total
        print(f"finger signal: {good}/{total} windows usable -> {'GOOD' if ok else 'WEAK'}")
        if not ok:
            print(
                "Record this session again: rest the finger lightly and keep it still "
                "(run the same command with --force; it replaces this sensor file)."
            )
    return 1 if st.warnings else 0


if __name__ == "__main__":
    sys.exit(main())
