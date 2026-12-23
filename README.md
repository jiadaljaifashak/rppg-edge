# rPPG-Edge: heart rate from phone video, checked against a fingertip sensor

Your face changes colour very slightly with every heartbeat. This project measures heart rate from
ordinary phone video of a face, and checks every reading against a pulse sensor I built and
synchronised to the video.

<!-- headline:start -->
**Result:** with POS, the camera's mean absolute error was **0.6 bpm for one participant and 5.3 bpm for the other** (18 sessions, 1477 ten-second windows). The same code and phone were reliable for one person and not for the other.
<!-- headline:end -->

This is a two-person pilot study: it shows how the methods behave, not how accurate they are for
people in general. **It is not a medical device.**

<img src="docs/demo.gif" width="360" alt="Blurred face with three outlined skin patches. Camera and finger sensor heart rates stay within a few bpm of each other.">

<!-- demo:start -->
*Part of a recording replayed as if live, using past frames only (`P01_C2_s24fe`). **This is one of the better sessions:** its live error was 1.6 bpm, against 11.2 bpm over all of P01's sessions and 1.0 bpm over P02's.*
<!-- demo:end -->

![Camera and sensor heart rate over time in three sessions](results/examples.png)

## Why

Camera-based heart rate (remote photoplethysmography, rPPG) reads blood volume changes through the
skin. A meta-analysis of three datasets found that average performance drops significantly for the
darkest skin type [4], and widely used public datasets such as UBFC-rPPG [5] and PURE [6] were
recorded in Europe. The question here:

> How well do standard, training-free rPPG methods work on brown skin, in ordinary indoor light in
> Dhaka, with a consumer phone?

Two people can't answer that. They can test the whole measurement chain and show where it breaks.

## How it works

```mermaid
flowchart LR
  V[Phone video<br>1080p, 30 fps] --> F[Face landmarks<br>forehead + cheeks]
  F --> C[Mean skin colour<br>per frame]
  C --> M[GREEN / CHROM / POS]
  M --> H[Heart rate<br>10 s windows]
  S[MAX30102 + ESP32-C3<br>fingertip pulse, 100 Hz] --> B[Beat detection] --> G[Reference heart rate]
  L[LED flashes put both<br>on one clock] -.- V
  L -.- S
  H --> E[Compare]
  G --> E
```

**Synchronisation.** The ESP32 flashes an LED in view of the camera three times at the start and
three times at the end, and logs each flash. Matching the flashes in the video to the log gives the
offset and drift between the two clocks ([capture/align.py](capture/align.py)).

**Camera heart rate.** MediaPipe finds the forehead and both cheeks, and each frame becomes one
average colour. Two artefacts are removed first: a colour jump the phone's encoder adds at every
keyframe, once a second, and colour changes explained by head movement. Three published methods then
turn colour into a pulse:

- **GREEN** [1]: the green channel, where blood absorbs most.
- **CHROM** [2]: a colour combination that cancels reflections from the skin surface.
- **POS** [3]: a projection that cancels brightness changes. Chosen as the main method.

Heart rate is the strongest frequency between 42 and 180 bpm in 10 s windows, moved 1 s at a time.
A tracker then finds the most plausible path through all windows, because a real heart can't jump
35 bpm in a second. Its one setting was fixed in advance from physiology.

**Reference heart rate.** Beats are detected in the fingertip signal, and heart rate is 60 divided
by the median time between beats. Windows with irregular or missing beats are rejected
([gt/ppg_hr.py](gt/ppg_hr.py)).

## Results

All errors are in beats per minute (bpm), camera against fingertip sensor. MAE is the mean absolute
error.

<!-- participants:start -->
| Who | Method | Sessions | MAE | 95 % interval* | RMSE | Within 5 bpm | Bias | Limits of agreement | r | Constant guess† |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P02 | GREEN | 6 | 3.6 | 1.2 to 6.8 | 8.5 | 86 % | -2.5 | -18.4 to +13.4 | 0.06 | 1.2 |
| P02 | CHROM | 6 | 0.9 | 0.6 to 1.4 | 1.8 | 98 % | +0.3 | -3.2 to +3.8 | 0.78 | 1.2 |
| P02 | POS | 6 | 0.6 | 0.5 to 0.7 | 0.8 | 100 % | +0.1 | -1.5 to +1.6 | 0.96 | 1.2 |
| P01 | GREEN | 12 | 3.9 | 2.1 to 6.3 | 7.8 | 80 % | -1.9 | -16.8 to +12.9 | 0.87 | 3.3 |
| P01 | CHROM | 12 | 8.4 | 4.5 to 11.7 | 14.6 | 66 % | -6.7 | -32.0 to +18.6 | 0.63 | 3.3 |
| P01 | POS | 12 | 5.3 | 2.8 to 8.9 | 9.2 | 73 % | -3.5 | -20.3 to +13.3 | 0.84 | 3.3 |
| P01 day | GREEN | 5 | 3.3 | 1.4 to 6.5 | 7.2 | 86 % | -1.3 | -15.2 to +12.7 | 0.92 | 3.0 |
| P01 day | CHROM | 5 | 6.5 | 1.8 to 11.4 | 14.0 | 80 % | -5.3 | -30.7 to +20.1 | 0.66 | 3.0 |
| P01 day | POS | 5 | 2.8 | 1.3 to 4.9 | 5.3 | 87 % | -0.5 | -10.8 to +9.8 | 0.96 | 3.0 |
| P01 night | GREEN | 7 | 4.3 | 1.9 to 7.9 | 8.2 | 76 % | -2.4 | -17.7 to +13.0 | 0.82 | 3.5 |
| P01 night | CHROM | 7 | 9.7 | 4.7 to 13.8 | 14.9 | 57 % | -7.7 | -32.8 to +17.5 | 0.64 | 3.5 |
| P01 night | POS | 7 | 7.0 | 3.4 to 12.3 | 11.2 | 63 % | -5.5 | -24.6 to +13.6 | 0.72 | 3.5 |
<!-- participants:end -->

\* Bootstrap over sessions, because neighbouring windows overlap by 9 s and are not independent. It
describes these people only: with two participants there is no meaningful interval for anyone else.<br>
† The error of always answering that session's own median heart rate. No camera knows that value, but
it shows how little a steady heart rate proves.

### By condition

MAE for POS / GREEN / CHROM:

<!-- conditions:start -->
| Condition | P02, day | P01, day | P01, night |
| --- | --- | --- | --- |
| C1 rest | 0.7 / 0.8 / 2.1 | 1.0 / 1.1 / 1.3 | 2.6 / 2.0 / 2.7 |
| C2 dim light | 0.5 / 0.5 / 0.7 | 1.4 / 1.1 / 3.0 | 2.6 / 0.9 / 10.6 |
| C3 side light | 0.8 / 4.7 / 1.0 | not recorded | 22.9 / 2.9 / 18.8 |
| C4 talking | 0.5 / 1.2 / 0.6 | not recorded | 4.5 / 4.2 / 1.9 |
| C5 head turns | 0.7 / 10.9 / 0.5 | 1.4 / 2.8 / 1.4 | 3.0 / 13.5 / 1.9 |
| C6 after squats | not recorded | 2.6 / 2.0 / 14.7 | 5.5 / 1.5 / 14.3 |
| C7 auto camera | 0.5 / 3.4 / 0.7 | 6.9 / 9.2 / 2.8 | 8.5 / 7.4 / 12.7 |
<!-- conditions:end -->

![Error per condition, method and participant](results/mae_by_condition.png)

### What this shows

- **No method wins everywhere.** For P02, POS was at or near the best in every condition. For P01,
  GREEN was often better when sitting still, while POS and CHROM coped much better with head turns.
- **The biggest difference was between the two people.** P01's facial pulse was weaker, and
  every POS session with an error above 5 bpm was P01's. A weak pulse is a likely reason, but two
  people can't separate it from everything else that differs between them.
- **For P01, POS did worse than a constant guess** on average. It follows large changes after
  exercise, but its failures cost more than it gains.
- **Side light at night was the worst case.** POS locked onto a slow signal well below the true heart
  rate for the whole session.
- **The phone's automatic video mode** (C7) was poor for P01 twice and fine for P02, so the
  settings alone don't explain it.
- **Day and night are not a clean comparison.** P01's night sessions had larger errors, but heart
  rate and finger position differed too.

![POS error against pulse strength](results/pulse_strength.png)

### Agreement

![Bland-Altman plots](results/bland_altman.png)

Errors are not random scatter: they come in streaks, when a method locks onto the wrong frequency
for a while. The limits of agreement assume independent, roughly normal errors, so read them as a
rough guide. [Scatter plot](results/scatter.png).

### What the design choices contribute

<!-- estimators:start -->
| POS heart rate from | P02 MAE | P01 MAE |
| --- | --- | --- |
| Tracked, offline (main result) | 0.6 | 5.3 |
| Live: every step uses past frames only | 1.0 | 11.2 |
| Each window on its own | 5.2 | 14.2 |
<!-- estimators:end -->

Tracking matters a lot. The main result looks at the whole recording, so a live app should expect the
second row, which is clearly worse for P01.

<!-- rois:start -->
| POS, skin area | P02 MAE | P01 MAE |
| --- | --- | --- |
| All three (main result) | 0.6 | 5.3 |
| Forehead | 0.8 | 10.0 |
| Right cheek | 6.6 | 28.2 |
| Left cheek | 9.3 | 21.1 |
<!-- rois:end -->

### Speed

<!-- latency:start -->
| Step, ms | 1080 x 1920 | 360 x 640 | 180 x 320 |
| --- | --- | --- | --- |
| Find the face | 8.1 (8.8) | 6.6 (7.3) | 6.6 (7.6) |
| Average the skin colour | 1.0 (1.1) | 0.3 (0.3) | 0.2 (0.3) |
| Heart rate (once a second) | 20.7 (22.8) | 20.8 (23.0) | 20.8 (22.3) |
| **Average per frame** | 9.7 (10.5) | 7.6 (8.2) | 7.5 (8.5) |

Median, with the 95th percentile in brackets. 12th Gen Intel(R) Core(TM) i3-12100, Windows 11, Python 3.14.7, MediaPipe 1.5.0; no graphics card used. The average spreads the heart-rate step over 30 frames. Even a slow full-size frame that includes it takes about 33 ms, and a 30 fps camera leaves 33 ms. Reading the phone's video file and drawing the demo window come on top (reading: about 8 ms per frame).
<!-- latency:end -->

### Data quality

<!-- quality:start -->
- **Sync:** all 6 flashes matched in 18 of 18 sessions; timing residual at most 16 ms (a frame lasts 33 ms).
- **Sensor windows rejected:** 55 of 1532 (43 in `P01_C1_s24fe` and 12 in `P01_C4_s24fe_night`). They are left out for every method and stay in `results/windows.csv` with the reason.
- **Pulse strength in the face** (median over sessions): 0.11 % of the brightness for P02, 0.05 % for P01.
<!-- quality:end -->

## Limitations

- **Two participants, from one household, one of them the author.** Results can't be generalised.
- **Narrow skin range.** Both reported Fitzpatrick type IV, by self-assessment. There is no
  lighter- or darker-skinned group to compare with, so this says nothing about bias between groups.
- **Uneven design.** P01 has 12 sessions and P02 has 6, without the exercise condition (it was
  optional). P02's heart rate stayed between about 72 and 85 bpm, which is easier to score well on.
- **The reference is a cheap optical sensor**, not an ECG. It can fail with movement too.
- **One phone**, with compressed 8-bit video.
- **Developed on P01.** The processing was built on earlier test recordings of P01, which are not in
  the results. No method setting was changed after seeing P02's or the night recordings.
- **An encoder fix with a cost.** Removing the once-a-second artefact also weakens a pulse that sits
  within about 3 bpm of exactly 60 or 120 bpm.

## Privacy and ethics

- The only video here is the 20-second demo clip, blurred except for the measured skin patches. There
  are no recognisable faces and no participant names. Published data are average skin colours,
  head position and size in the picture, fingertip readings and recording settings. See the
  [data card](data/README.md).
- Taking part is voluntary, based on a [consent form](docs/consent_form.pdf) in English and Bangla.
  Participants can withdraw.
- **Not a medical device.** Don't use it for diagnosis or health decisions.

## Live demo

```bash
python -m realtime.demo P01_C1_s24fe     # replay your own recording as if it were live
python -m realtime.demo P01_C1_s24fe --save --blur   # save a clip with the person blurred
python -m realtime.demo --source 0       # webcam, or a phone's stream URL
```

It shows the skin areas, heart rate, pulse and time per step, with the fingertip sensor beside it
for recorded sessions. The replay needs a video, which this repository doesn't include. A webcam or
phone stream is compressed more than the recordings used here, so expect it to be less accurate; it
hasn't been measured.

## Reproduce

Every result above is rebuilt from the published data, with no videos or hardware. The exception is
the speed table: its times come from `python -m realtime.benchmark <session>`, which needs a video.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt
./reproduce.sh
```

Run the tests with `python -m pytest`. They use synthetic signals with known answers.

## Hardware

| Part | Job |
|---|---|
| MAX30102 module | fingertip pulse, 100 readings per second |
| ESP32-C3 SuperMini | reads the sensor, flashes the LED, sends both to the computer over USB |
| Red LED and 220 Ω resistor | flashes the camera can see, to line up the two clocks |
| Breadboard, jumper wires, USB-C cable | connections |
| Phone and tripod (Samsung Galaxy S24 FE here) | records the face |

![The circuit on a breadboard, with the sensor's red light on](docs/photos/circuit.webp)

![Wiring diagram](docs/wiring.svg)

This is a schematic: go by the pin names printed on your board, not by the positions drawn here. The
sensor and the LED share the board's ground pin through the breadboard. The pins are set at the top
of the firmware; avoid GPIO2, 8 and 9, which the chip checks when it starts. Wire colours in the photos differ from
the diagram.

| Recording position | Sync LED |
|---|---|
| ![Chair facing a ring light with a phone holder](docs/photos/recording_setup.webp) | ![LED taped to the end of a steel ruler](docs/photos/led_mount.webp) |
| The phone sits in the ring light's holder, facing the chair. | The LED is taped to a ruler, so it stays still at the edge of the picture. |

## Record your own

1. In the Arduino IDE, install the ESP32 boards and the SparkFun MAX3010x library. Choose "ESP32C3 Dev
   Module", turn on "USB CDC On Boot", and upload
   [firmware/max30102_logger](firmware/max30102_logger/max30102_logger.ino).
2. Set the phone to 1080p, 30 fps, ISO 320, 1/50 s, 4500 K and manual focus. Put the LED in view.
3. Record, following the [checklist](docs/recording_checklist.md):

```bash
python -m capture.log_sensor --session P01_C1_s24fe --port COM3   # finger on, phone recording
# copy the video to data/raw/P01_C1_s24fe/video.mp4 (needs ffmpeg from here on)
python -m capture.session_meta P01_C1_s24fe
python -m capture.align P01_C1_s24fe                              # mark the LED once
python -m rppg.extract P01_C1_s24fe
./reproduce.sh
```

| Folder | Contents |
|---|---|
| `firmware/`, `capture/` | sensor logger, recording, synchronisation |
| `rppg/` | video to heart rate |
| `gt/` | fingertip signal to reference heart rate |
| `eval/`, `results/` | metrics, figures, tables |
| `realtime/` | live demo and speed test |
| `data/derived/` | published data |

## References

1. W. Verkruysse, L. O. Svaasand, J. S. Nelson, "Remote plethysmographic imaging using ambient
   light," *Optics Express* 16(26), 2008. [doi](https://doi.org/10.1364/OE.16.021434)
2. G. de Haan, V. Jeanne, "Robust pulse rate from chrominance-based rPPG," *IEEE Trans. Biomed. Eng.*
   60(10), 2013. [doi](https://doi.org/10.1109/TBME.2013.2266196)
3. W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan, "Algorithmic principles of remote PPG," *IEEE
   Trans. Biomed. Eng.* 64(7), 2017. [doi](https://doi.org/10.1109/TBME.2016.2609282)
4. E. M. Nowara, D. McDuff, A. Veeraraghavan, "A meta-analysis of the impact of skin type and gender
   on non-contact photoplethysmography measurements," *CVPR Workshops*, 2020.
   [doi](https://doi.org/10.1109/CVPRW50498.2020.00150)
5. S. Bobbia et al., "Unsupervised skin tissue segmentation for remote photoplethysmography,"
   *Pattern Recognition Letters* 124, 2019. [doi](https://doi.org/10.1016/j.patrec.2017.10.017)
6. R. Stricker, S. Müller, H.-M. Gross, "Non-contact video-based pulse rate measurement on a mobile
   service robot," *IEEE RO-MAN*, 2014. [doi](https://doi.org/10.1109/ROMAN.2014.6926392)

## Licence

[MIT](LICENSE)
