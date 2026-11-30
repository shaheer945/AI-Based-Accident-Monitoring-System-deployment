# AI Based Accident and Traffic Management System

Upload a traffic video, and the system detects vehicles with YOLOv8,
tracks them, works out their speed, and flags a possible accident —
with an annotated video, an accident report (CSV), and a buzzer alert.

This is the deployable version of Shaheer's Colab code. The Colab-only
parts (`google.colab`, `IPython.display`, hard-coded `/content/video.mp4`)
are removed, so the same logic now runs as a web app.

## What it does

1. **Vehicle detection** — YOLOv8n finds Bicycle, Car, Motorcycle, Bus
   and Truck in every frame (confidence 0.35 by default).
2. **Tracking** — ByteTrack gives each vehicle an ID and follows it.
3. **Speed** — from how far a vehicle's centre moves between frames
   (10 pixels = 1 metre, by default), converted to km/h.
4. **Accident rule** — a possible accident is flagged when two vehicles'
   boxes overlap a lot (IoU > 0.15) **AND** one of them slows down
   suddenly (speed drop > 15 km/h in 3 frames). A red banner is drawn
   on the video, a buzzer alert is made, and the event is logged.
5. **Outputs** — annotated video (`accident_detection_output.mp4`),
   accident report (`accident_report.csv`: accident number, frame,
   timestamp in seconds, reason), and a buzzer sound file.

## Files

| File | What it is |
| --- | --- |
| `app.py` | Streamlit web app — upload a video, run detection, download results |
| `detector.py` | The detection logic (your code, cleaned for deployment) |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |
| `.gitignore` | Keeps videos, output files and `yolov8n.pt` out of GitHub |

## 1. Deploy it on Streamlit Cloud (free, gives you a public link)

This is the best option for a college demo — your teacher just opens a link.

1. Push this folder to GitHub (see section 3 below). Repo name:
   `ai-based-accident-and-traffic-management-system`
2. Go to <https://share.streamlit.io> → **New app**.
3. Pick your repo, branch `main`, main file `app.py` → **Deploy**.
4. Wait for the first deploy — it installs PyTorch / ultralytics, so it
   can take about 10 minutes the first time. Later deploys are faster.
5. Share the Streamlit link.

Note: Streamlit Cloud is CPU-only, so a long video will take a while.
For your demo, use a short clip (30–60 seconds) and a small file
(under ~100 MB).

## 2. Run it on your own computer

You will need Python 3.9 or newer. The commands below are for **Mac**
— if you are on your **Windows** laptop instead, use `py` / `pip`
in place of `python3` / `pip3`, and the same steps otherwise.

```bash
cd ai-based-accident-and-traffic-management-system
python3 -m venv venv
source venv/bin/activate        # Mac: use this line
# Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py            # opens the app in your browser
```

If `python3 -m venv venv` fails because your Python has no venv
module (this happens on the MacBook Air's built-in Python), use
the fallback instead — no venv, install for your user only:

```bash
pip3 install --user -r requirements.txt
streamlit run app.py
```

Or run just the detector, without the web app:

```bash
pip install -r requirements.txt
python3 detector.py video.mp4
# writes accident_detection_output.mp4 and accident_report.csv
```

## 3. Push it to GitHub

Create the empty repo on github.com first (New → repository name
`ai-based-accident-and-traffic-management-system`, public or private).

```bash
cd ai-based-accident-and-traffic-management-system
git init
git add .
git commit -m "AI Based Accident and Traffic Management System - YOLOv8 video accident detection"
git branch -M main
git remote add origin https://github.com/<your-username>/ai-based-accident-and-traffic-management-system.git
git push -u origin main
```

GitHub is not connected to Coco yet, so Coco cannot push this for you
directly — connect GitHub first if you want that, or push with the
commands above. Never commit passwords or `.env` files.

## 4. Run the original code in Google Colab

Your original code still works in Colab as it was — upload a video as
`/content/video.mp4` and run it. The only difference in this folder is
that `detector.py` is the same logic without the Colab-only parts, so
it also runs on your laptop and on Streamlit Cloud.

## One bug fixed from your code

In `calculate_iou()`, the second box's area was calculated as
`(box2[2] - box2[0]) * (box2[3] - box1[1])` — it mixed up the two
boxes (used `box1[1]` for box 2's height). It is now
`(box2[2] - box2[0]) * (box2[3] - box2[1])`. Before the fix, the
overlap (IoU) value was wrong whenever the two boxes had different
top edges, so some accidents could be missed or wrongly flagged.

## Limitations — read this before your viva

- **Speed is an estimate.** 10 pixels = 1 metre is a guess that depends
  on the camera angle and distance. A real system needs camera
  calibration for true speed.
- **Overlap is not proof of a crash.** Two vehicles close together in
  traffic can overlap in the camera view without crashing. The rule
  (overlap + sudden slow-down) reduces false alarms, but does not
  remove them.
- **YOLOv8n is the small model.** It is fast, but it can miss small or
  far-away vehicles. A bigger model (yolov8s / yolov8m) is more
  accurate and slower.
- **No live emergency dispatch.** The buzzer and the report are alerts
  for a person watching the dashboard. It does not call an ambulance
  or the police.

## Viva questions — with short answers

**Q: What does YOLO do here?**
A: YOLOv8 looks at each video frame once and finds vehicles, with a
box, a label (Car, Bus, Truck…) and a confidence score.

**Q: How do you track the same vehicle across frames?**
A: ByteTrack. It matches the boxes in one frame to the boxes in the
next frame and gives each vehicle a fixed ID.

**Q: How is speed calculated?**
A: From the centre of the box — how many pixels it moves between
frames, divided by 10 pixels per metre, times the frame rate, times
3.6 to get km/h.

**Q: When is it called a possible accident?**
A: When two vehicles' boxes overlap more than the IoU threshold
(0.15) and one of them slows down by more than 15 km/h in 3 frames.

**Q: Why is it "possible" accident, not "accident"?**
A: Because overlap + slow-down is a strong sign, not proof. A real
crash needs more checks — for example, how long the vehicles stay
overlapped, and whether they stop moving.
