# Recording checklist: P01, 21 Dec 2026

Five sessions, all P01 on the S24 FE. Record them **in this order**. The squats come last so a raised
heart rate can't leak into the resting sessions.

| # | Session id | Condition | Camera mode | Duration |
|---|---|---|---|---|
| 1 | `P01_C1_s24fe` | still, room light | Pro Video | 90 s |
| 2 | `P01_C2_s24fe` | still, dim light | Pro Video, **same settings** | 90 s |
| 3 | `P01_C5_s24fe` | slow head turns | Pro Video | 90 s |
| 4 | `P01_C7_s24fe` | still, room light | **normal video mode** | 90 s |
| 5 | `P01_C6_s24fe` | still, right after 20 squats | Pro Video | **150 s** |

## Once, before the first session

- [ ] **Close the curtains** for every session. Daylight changes over the afternoon. Without it, all
      sessions get the same light, and the dim-light session really is dim.
- [ ] Pro Video: 1080p, 30 fps, ISO 320, 1/50 s, WB 4500 K, manual focus on your face. Stabilisation,
      Auto FPS, HDR and beauty filters off.
- [ ] Phone on a stand, 60-80 cm away. The phone must not move for the whole session.
- [ ] **Sync LED in the frame and on something that doesn't move**: tape it to the chair, desk edge or
      a box, at the bottom corner of the picture. On the hoodie it worked, but it moves when you breathe
      and turn your head.
- [ ] Sensor on the left index finger; that hand rests still on the table.
- [ ] Arduino Serial Monitor closed; ESP32 plugged in.

## Each session

1. Sit still for 2 minutes first (sessions 1-4).
2. Run the logger and wait for **"Board OK"**:

   ```
   .\.venv\Scripts\python.exe -m capture.log_sensor --session P01_C1_s24fe
   ```

3. Start the phone recording.
4. Put your finger on the sensor, then **press Enter**.
5. Wait for the 12 s countdown and the start flashes, then do the condition (below) until the
   terminal prints `>>> DONE`. Stop the recording.
6. Copy the video to `data/raw/P01_C1_s24fe/video.mp4`.
7. Record the settings (it offers your previous answers; press Enter to keep them):

   ```
   python -m capture.session_meta P01_C1_s24fe
   ```

## The conditions

**C1, rest.** Look at the camera, breathe normally, don't talk.

**C2, dim light.** Keep the camera settings exactly as in C1: don't raise the ISO or slow the shutter.
The point is less light reaching the camera, not the camera compensating. Turn the ceiling light off,
curtains closed, and leave light coming in only from a doorway or a lamp elsewhere in the room. Aim for
about **a quarter of the C1 light**: your face clearly darker, but your eyes and mouth still easy to
make out on the phone screen. If Pro mode shows an exposure meter, aim for about **-2**. If your face
is close to black, add a little light: that would test "no light", not "dim light". I'll measure the
actual face brightness against C1 afterwards and report it.

**C5, head turns.** Turn your head slowly left and right, about ±30° (eyes towards each corner of the
desk), one full left-centre-right cycle about every 3 seconds. Keep it up for the whole session. Keep
the sensor hand still on the table.

**C7, normal video mode.** Switch to the phone's normal video mode with everything on automatic, as
most people would record. Same position, same light as C1, LED still in the frame. Note in
session_meta which camera (front/rear) you used. Switch back to Pro Video afterwards.

**C6, after squats.** Run the logger with a longer duration:

```
python -m capture.log_sensor --session P01_C6_s24fe --duration 150
```

1. Phone positioned, LED in frame, terminal ready with the command typed (don't press Enter yet).
2. Do 20 squats, briskly.
3. Sit down straight away, start the phone recording, put your finger on the sensor, press Enter.
4. Sit still and breathe normally. The 150 s captures your heart rate falling back towards rest,
   which is the most valuable part of today's data.

## After all five

Tell me they're in `data/raw/`. I'll align, extract and compare them all, and render the overlay videos.

**Never** commit anything in `data/raw/`: it holds your face.
