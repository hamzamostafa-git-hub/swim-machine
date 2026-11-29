# Stroke Mirror (swim-machine)

An app that films a swimmer, tracks their body, and (later) compares their
technique to reference models.

**This is step 1: tracking and measuring only.** The program finds the body in a
video, draws a skeleton on it, and measures joint angles in every frame. It does
**not** say whether anything is right or wrong yet. Technique models will be
added later, with the swimming knowledge coming from the coach.

## The app (start here)

Once setup is done (below), start the app with one command from the
`swim-machine` folder:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Your browser opens at http://localhost:8501. Everything runs on your own
computer; the video isn't uploaded anywhere. To stop the app, click the
PowerShell window and press **Ctrl+C**.

In the app:

1. Fill in the swimmer's profile on the left (stored on this computer; not used in the checks yet).
2. Pick **Freestyle - sprint** or **Freestyle - distance**, and the tracking accuracy.
3. Upload a **side-view** video (on a bench, or underwater from the side) and press **Analyse**.

You get a lab-style session with tabs:

- **Overview**: technique score, stroke rate, cycle time, consistency, tracking
  confidence, coach-style feedback, phase split and key positions
- **Video**: smoothed skeleton, angles, phase and each stroke's checks drawn on the video
- **Timing**: phase timeline with joint angles, and phase durations per stroke
- **Angles**: elbow and upper-arm angle through the stroke (all strokes overlaid) against the targets, and each check stroke by stroke
- **Hand path**: the hand's path seen from the side, coloured by phase
- **Strokes**: every check per stroke, and a measurements table (CSV download)
- **Left vs right** and **History** (progress across sessions)

**⬇ PDF lab report** downloads a 4–5 page report with all of the above.

Only the coach's **approved** rules are judged (✅/❌) and count towards the
score. Rules whose numbers are still proposed are shown as information (ℹ️).
Strokes where the tracker couldn't see the arm well are shown but not judged
(⚠️). Rules that can't be seen from the side are listed under "Not checked".

**Accuracy:** the app tracks with the most accurate (heavy) model by default,
drops points the tracker isn't sure of, fills short gaps, and smooths the
motion using the frames before and after. On a laptop without a graphics card
this takes roughly 3–10 seconds per second of video.

The first time the app starts, Streamlit may ask for an email address in
PowerShell. Just press Enter to skip it.

## What it does

Give it a video file (or use your webcam) and it:

1. Finds 33 body points per frame with Google's MediaPipe pose model.
2. Draws the skeleton (left side blue, right side orange).
3. Measures these angles in degrees, for both sides:
   - **elbow**: shoulder, elbow, wrist
   - **shoulder**: hip, shoulder, elbow (how far the upper arm is from the side of the body)
   - **hip**: shoulder, hip, knee
   - **knee**: hip, knee, ankle
   - **shoulder rotation** and **hip rotation**: an *estimate* of how much the
     shoulder line / hip line is turned around the spine. 0 means square to the
     camera. This uses the model's depth guess, which is the least reliable
     part, so treat it as rough.
4. Shows a live preview, and saves to the `output` folder:
   - `<name>_annotated.mp4`: the video with skeleton and angles drawn on it
   - `<name>_data.csv`: one row per frame with every angle and every body point
     (opens in Excel)

All angles are computed in 3D, so they don't change much when the swimmer is
closer to or further from the camera.

---

## Setup on Windows (step by step)

You only do this once. Open **PowerShell** (press Start, type `powershell`, press Enter)
and run the commands one at a time.

### 1. Check Python

```powershell
py -3.12 --version
```

It should print `Python 3.12.x`. If it says it can't find it, install Python 3.12
from https://www.python.org/downloads/ (tick "Add python.exe to PATH" in the installer).

### 2. Get the code

**Option A: with Git (recommended, makes updating easy)**

Check whether Git is installed:

```powershell
git --version
```

If that fails, install it, then close and reopen PowerShell:

```powershell
winget install --id Git.Git -e
```

Then download the project into your user folder:

```powershell
cd $HOME
git clone https://github.com/hamzamostafa-git-hub/swim-machine.git
cd swim-machine
```

The repository is private, so the first time Git will open a GitHub sign-in window.
Sign in with your GitHub account.

Later, to get new versions of the code, run `git pull` inside the `swim-machine` folder.

**Option B: download a ZIP (no Git needed)**

1. Open https://github.com/hamzamostafa-git-hub/swim-machine in your browser (signed in).
2. Click the green **Code** button, then **Download ZIP**.
3. Right-click the ZIP in Downloads, choose **Extract All**, and extract it to `C:\Users\<you>\`.
4. In PowerShell, go into the extracted folder (the name may end in `-main`):

```powershell
cd $HOME\swim-machine-main
```

### 3. Create a virtual environment and install the packages

A virtual environment ("venv") is a private Python just for this project.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

This downloads MediaPipe, OpenCV, Streamlit and a few helpers, and takes a few minutes.

**Updating later:** after `git pull`, run the `pip install -r requirements.txt`
line again in case new packages were added.

> Already have a venv in `C:\Users\Hamza\stroke-mirror` with mediapipe and opencv
> installed? You can use that one instead: replace `.venv\Scripts\python.exe` in
> the commands below with `C:\Users\Hamza\stroke-mirror\.venv\Scripts\python.exe`
> (or whatever the venv folder is called there). Creating a fresh one is simpler.

**Optional: activate the venv** so you can type `python` instead of
`.venv\Scripts\python.exe`:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell says "running scripts is disabled", run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

When activated, your prompt starts with `(.venv)`. The commands below use the
full path so they work either way.

### 4. Check it works

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```

It should end with `OK`.

---

## Running it

Run these from inside the `swim-machine` folder.

**On a video file** (copy your video into the folder first, or give the full path):

```powershell
.venv\Scripts\python.exe track.py --video my_clip.mp4
.venv\Scripts\python.exe track.py --video "C:\Users\Hamza\Videos\drill 1.mp4"
```

**With your webcam:**

```powershell
.venv\Scripts\python.exe track.py --webcam
```

A window opens with the live result. Press **Q** (or Esc) to stop. If you have
more than one camera, try `--webcam 1`.

The first run downloads the pose model (about 6 MB) into a `models` folder. After
that it works offline.

MediaPipe's internal start-up messages are hidden so the console stays readable.
If something goes wrong and you want to see them, add `--verbose`.

When it finishes, open the `output` folder:

```powershell
explorer output
```

### Options

| Option | What it does |
|---|---|
| `--model lite` / `full` / `heavy` | Pose model. `lite` (default) is fastest; `full` and `heavy` are more accurate but slower. |
| `--no-preview` | Don't show the window. Faster; good for long videos. |
| `--no-video` | Only save the CSV, not the annotated video. |
| `--max-width 960` | Frames wider than this are shrunk first, for speed. Use `640` on a slow laptop, `0` to keep full size. |
| `--rotate 90` | Rotate frames clockwise by 90, 180 or 270 degrees (for sideways phone videos). |
| `--out-dir results` | Save results somewhere other than `output`. |
| `--verbose` | Show MediaPipe's internal log messages (only useful for debugging). |

Full list: `.venv\Scripts\python.exe track.py --help`

### Speed on a laptop without a GPU

Everything runs on the CPU. With `--no-preview` the program prints how many
frames per second it manages; `full` and `heavy` are noticeably slower than `lite`.
A video doesn't need to run in real time: it just takes longer to finish. If it's slow:
use `--no-preview`, `--max-width 640`, and keep `--model lite`.

### Tips for filming (dry land)

- Whole body in the frame, camera steady (on a tripod or propped up).
- Good light, plain background, fitted clothes.
- Side-on or front-on shots work best; note which one you used.

---

## Stroke phases (side view)

After `track.py` has run on a video, find the stroke phases of the arm nearest
the camera:

```powershell
.venv\Scripts\python.exe analyze.py --video my_clip.mp4
.venv\Scripts\python.exe analyze.py --video my_clip.mp4 --style distance
```

With `--style sprint` or `--style distance` it also prints feedback for each
stroke (the same checks the app does).

It prints one line per complete stroke and saves to `output`:

- `<name>_phases.csv`: the phase in every frame
- `<name>_cycles.csv`: one row per stroke
- `<name>_phases.mp4`: the video with the current phase and a coloured timeline

Phases (from the coach's approved definitions): **entry/glide** (hand at its
most-forward point), **pull** (hand moving back), **finish** (hand at its
rearmost point beside the body), **recovery** (hand moving forward again).

Per stroke it measures: glide, pull and recovery time; elbow angle at mid-pull;
how far past hip level the hand finishes (cm, along the body); the closest the
hand gets to the thigh's centre line (a rough guide only: from the side the real
hand-to-thigh gap is depth, which the tracker can't measure well); and how much of
the recovery the elbow is above the wrist. Nothing is scored yet.

Works on a **side view** (lying on a bench, or underwater from the side). For
the most accurate angles, run `track.py` with `--model heavy --no-preview`
first. It's slower, but it doesn't matter for a recorded video.

The far arm is mostly hidden behind the body in a side view, so it isn't analysed.
Sideways movements (entry width, crossover) can't be seen from the side and need
a front or underwater-from-below view.

## The CSV columns

| Column | Meaning |
|---|---|
| `frame`, `time_s` | Frame number and time in seconds |
| `pose_detected` | 1 if a person was found in this frame, 0 if not |
| `left_elbow_deg` ... `right_knee_deg` | Joint angles in degrees (0 to 180; 180 = fully straight) |
| `shoulder_rotation_deg`, `hip_rotation_deg` | Rotation estimate, degrees (-90 to 90; 0 = square to camera) |
| `<point>_x`, `<point>_y` | Position in the image, as a fraction of width/height (0 to 1) |
| `<point>_z` | Relative depth (smaller = closer to the camera) |
| `<point>_vis` | How sure the model is that this point is visible (0 to 1) |
| `<point>_wx`, `_wy`, `_wz` | 3D position in metres, with the origin between the hips |

Empty cells mean no person was found in that frame.

---

## Technique models (draft)

The coach's description of sprint and distance freestyle is in
[`technique_models/`](technique_models/README.md). These are drafts: the code
doesn't use them yet, and every suggested number is marked PROPOSED until the
coach approves it.

## Code layout

```
track.py                   step 1: tracking (command-line entry point)
analyze.py                 step 2: stroke phases (+ feedback) from track.py's CSV
app.py                     the lab web app (Streamlit)
stroke_mirror/
  pose.py                  MediaPipe pose tracking + automatic model download
  angles.py                angle maths (add new angles to JOINT_ANGLES here)
  landmarks.py             names of the 33 body points and skeleton lines
  overlay.py               drawing on frames
  recording.py             CSV output
  tracker.py               main loop: read -> track -> measure -> draw -> save
  phases.py                stroke phase detection (entry/glide, pull, finish, recovery)
  feedback.py              compares strokes with technique_models/ (approved rules only)
  smoothing.py             confidence filter, gap filling and smoothing of tracked points
  session.py               one full analysis: both arms, metrics, score, coach feedback
  charts.py                lab charts (matplotlib)
  report.py                PDF lab report (reportlab)
  render.py                draws phases and feedback on the video
tests/                     unit tests
technique_models/          DRAFT sprint/distance freestyle models (not used by code yet)
```

Later steps (technique models, comparison and scoring, web app) will build on
`PoseTracker` and `compute_angles`, and on the CSV files this step produces.

## Roadmap

1. **Tracking and measuring** (this step)
2. Technique models: reference data for each style, described by the coach
3. Comparison: line up a swimmer's motion against a chosen model and show differences
4. App: upload or film a video and get feedback
5. Pool footage (above and under water)
