# Recording instructions: P02, P03 and the rest of P01

One person at a time. Allow about an hour each. Participants are only ever P02 and P03 in file names
and notes: no names, and nothing that hints at who they are.

## Before the first recording

- [ ] **Consent form signed** by each participant: print [consent_form.pdf](consent_form.pdf) (page 1
      English, page 2 Bangla; either one is enough). Fill in the video deletion date first. Keep
      signed forms on paper, or scans in `data/raw/_consent/`, which git ignores.
- [ ] Pro Video, rear camera: 1080p, 30 fps, ISO 320, 1/50 s, 4500 K, manual focus. Stabilisation,
      Auto FPS, HDR and filters off. **Focus again for each new person.**
- [ ] Curtains closed. Phone on the tripod, 60-80 cm from the face, not moving.
- [ ] Sync LED taped to something that doesn't move, visible in the lower-left of the picture.
- [ ] Glasses off if comfortable, hair off the forehead, no fresh make-up or cream.
- [ ] ESP32 plugged in, Arduino Serial Monitor closed.
- [ ] PowerShell open in the project folder: `cd D:\heart_rate_project`

## Every recording

1. The participant sits still for 2 minutes (not before C6).
2. Run the command and wait for **"Board OK"**.
3. Start the phone recording.
4. The participant rests a finger **lightly** on the sensor, hand still on the table. **Press Enter.**
5. After the 12 s countdown and the start flashes, they do the condition until **DONE**.
6. Stop the phone recording.
7. Read the last lines. `finger signal: ... GOOD` means carry on. `WEAK` means record it again: same
   command with ` --force` at the end, and delete the matching phone video.

Copy each video into its session folder as `video.mp4` (all at the end is fine). To keep them apart,
record in the order below.

## The conditions

| Order | Code | Light | What the participant does |
|---|---|---|---|
| 1 | C1 | 2 ceiling lights + tripod light | Look at the camera, breathe normally, no talking |
| 2 | C2 | Tripod light only | Same as C1 |
| 3 | C3 | One lamp from the side, everything else off | Same as C1 |
| 4 | C4 | As C1 | Read aloud from a book or newspaper (Bangla is fine) the whole time |
| 5 | C5 | As C1 | Turn the head slowly left and right, about 30 degrees, one cycle every 3 s |
| 6 | C7 | As C1 | Same as C1, but the phone is in its **normal video mode**. Switch back afterwards |
| 7 | C6 | As C1 | Sit still straight after exercise, 150 s |

C2 uses exactly the light P01 had, so people can be compared. Never change ISO or shutter for it.
For C3 without a separate lamp, turn off the ceiling lights and move the tripod light to one side.

### C6: exercise, safely

Optional. **Skip it** for anyone with a heart, blood pressure, breathing, knee or balance problem, or
who has been told to avoid exertion. Skipping is fine: the other six sessions still count.

- 20 squats, **or** a gentler choice: 20 slow stand-ups from a chair, or 1-2 minutes of marching on
  the spot. Go at a comfortable pace with someone beside them. Stop at any pain, dizziness or
  breathlessness.
- Get to "Board OK" **before** the exercise. Afterwards: sit, start the phone recording, finger on,
  Enter, as quickly as is comfortable.
- Write which exercise it was in the `session_meta` notes.

## Commands: P02

**C1: Rest, room light**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P02_C1_s24fe
```

**C2: Dim light**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P02_C2_s24fe
```

**C3: Side lamp only**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P02_C3_s24fe
```

**C4: Talking**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P02_C4_s24fe
```

**C5: Slow head turns**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P02_C5_s24fe
```

**C7: Phone's normal video mode**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P02_C7_s24fe
```

**C6: After exercise**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P02_C6_s24fe --duration 150
```

## Commands: P03

**C1: Rest, room light**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P03_C1_s24fe
```

**C2: Dim light**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P03_C2_s24fe
```

**C3: Side lamp only**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P03_C3_s24fe
```

**C4: Talking**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P03_C4_s24fe
```

**C5: Slow head turns**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P03_C5_s24fe
```

**C7: Phone's normal video mode**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P03_C7_s24fe
```

**C6: After exercise**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P03_C6_s24fe --duration 150
```

## Commands: P01, still missing

**C3: Side lamp only**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P01_C3_s24fe
```

**C4: Talking**

```powershell
.\.venv\Scripts\python.exe -m capture.log_sensor --session P01_C4_s24fe
```

## Settings, after the recordings

Once per session. Enter keeps the value in brackets. The skin type is asked again for each new person:
they choose it themselves (I = very fair, always burns; VI = very dark, never burns).

```powershell
foreach ($c in "C1","C2","C3","C4","C5","C7","C6") { .\.venv\Scripts\python.exe -m capture.session_meta "P02_${c}_s24fe" }
```

```powershell
foreach ($c in "C1","C2","C3","C4","C5","C7","C6") { .\.venv\Scripts\python.exe -m capture.session_meta "P03_${c}_s24fe" }
```

```powershell
foreach ($c in "C3","C4") { .\.venv\Scripts\python.exe -m capture.session_meta "P01_${c}_s24fe" }
```

**Never** commit anything in `data/raw/`: it holds faces and consent forms.
