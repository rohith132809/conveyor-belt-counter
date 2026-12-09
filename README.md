# Conveyor belt counter: object count, object speed, belt speed from one camera

## Quick start (VS Code)
1. File > Open Folder... > this folder.
2. Terminal (Ctrl+`):
       python -m venv .venv
       .venv\Scripts\activate            (macOS/Linux: source .venv/bin/activate)
       pip install -r requirements.txt
3. Ctrl+Shift+P > "Python: Select Interpreter" > pick the .venv one.
4. Run and Debug panel (Ctrl+Shift+D) > choose a configuration > F5.
   Or in the terminal:
       python belt_counter.py --source demo_raw.mp4 --out demo_result.mp4
       python evaluate.py

demo_raw.mp4, calib.json and gt.json are included, so it runs immediately.
To regenerate the test feed from scratch (about 2 min): python simulate.py   (overwrites those three files)

## Your own video
    python belt_counter.py --source myvideo.mp4 --calibrate --calib mycalib.json --length 1.0 --width 0.4 --line 0.5
(click top-left, top-right, bottom-right, bottom-left; top-left to top-right = direction of travel)
    python belt_counter.py --source myvideo.mp4 --calib mycalib.json --out my_result.mp4 --show

## How it works
1. Calibration: 4 belt corners with known real size -> homography -> top-down view in metres.
2. Belt speed: phase correlation of the belt texture between frames, objects masked out; reads 0 when stopped.
3. Detection: pixels that differ from the belt colour (re-estimated every frame, so light/shadow changes are tolerated). Touching objects are split with erosion markers and dark seams.
4. Tracking: each track is predicted to move with the belt; merged blobs keep coasting; no duplicate tracks.
5. Count: once per track when its centre crosses the line (with hysteresis).
6. Object speed: slope of position over the last 0.8 s.

## Results on the synthetic test feed (ground truth known)
71 of 72 objects counted (the 72nd crosses 0.06 s before the video ends), belt speed error 0.004 m/s, object speed error 0.010 m/s, ~36 fps on one CPU core.

## Limits
Synthetic test footage; tall objects shift because of camera parallax; same-colour boxes entering already fused can count as one; objects only 2-4 cm apart may be treated as touching; a plain textureless belt gives unreliable belt speed.

## Tuning (belt_counter.py)
Detector.mask: colour threshold (12.0); Detector.MIN_AREA; Tracker.GATE; Tracker.MAX_OBJ_M.
