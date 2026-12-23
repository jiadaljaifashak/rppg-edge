# Data card

**What:** synchronised skin-colour traces from phone video and fingertip pulse signals, for testing
camera-based heart rate. Two adult participants, 18 sessions, recorded in Dhaka from 21 to 23
December 2026.

**Who:** P01 (12 sessions: 5 by day, 7 at night) and P02 (6 sessions). Both reported Fitzpatrick
skin type IV. No names, ages or health information are recorded. The group is tiny, so someone who
knows the author may guess who took part; participants are told this in the consent form.

**How:** Samsung Galaxy S24 FE rear camera (1080p, 30 fps) and a MAX30102 sensor at 100 Hz, aligned
with LED flashes. About 90 s per session, 150 s after exercise.

Session names are `P<participant>_C<condition>_<phone>`, with `_night` for repeats after dark.

| Code | Condition | Recorded for |
|---|---|---|
| C1 | still, room light | P01 day, P01 night, P02 |
| C2 | still, dim light | P01 day, P01 night, P02 |
| C3 | still, side lamp only | P01 night, P02 |
| C4 | talking | P01 night, P02 |
| C5 | slow head turns | P01 day, P01 night, P02 |
| C6 | still, after 20 squats | P01 day, P01 night |
| C7 | still, phone's automatic video mode | P01 day, P01 night, P02 |

## Files in `derived/<session>/`

| File | Contents |
|---|---|
| `rgb_traces.npz` | per frame: time `t`, mean colour `rgb` (frame, skin area, R/G/B), pixel count, `missing` face, `keyframe` flag, `head` centre and size in pixels |
| `gt_ppg.npz` | fingertip infrared `ir` and `red`, with time `t` on the video's clock, and the sync fit |
| `meta.json` | condition, camera settings, light, skin type, sync quality, `analysis_window` (s) |
| `hr_windows_combined.csv` | camera heart rate per 10 s window and method |
| `gt_hr_windows.csv` | sensor heart rate per window, with `valid` and the reason for rejection |

`test_*` folders are early test recordings of P01, used to develop the processing. They are not part
of the evaluation.

**Not published:** videos and face images (apart from one short, blurred demo clip of P01), and raw sensor logs with computer timestamps.

**Good for:** trying out rPPG signal processing, reproducing this project, teaching.
**Not for:** medical use, claims about groups of people, or trying to identify participants. Pulse
signals are physiological data, so treat them with care.

**Withdrawal:** if a participant withdraws, their folders and results are removed from the project
page. Copies already downloaded can't be recalled.

**Licence:** MIT, like the rest of the repository.
