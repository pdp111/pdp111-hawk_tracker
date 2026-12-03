# YOLO and SiamRPN tracking comparison

Runs two tracking pipelines on the same local video and joins their native
1920x1080 views side by side:

- **A: YOLO11s + ByteTrack** detects COCO class 14 (`bird`) at confidence 0.25
  with PyTorch `device=mps` on Apple Metal. The first frame with a bird track
  initializes the target; if several birds are detected in that frame, the
  highest-confidence ByteTrack result is selected.
- **B: DaSiamRPN** automatically initializes from A's first target box and the
  exact source frame used for that detection. It follows that target through
  appearance and pose changes.
  The OpenCV DNN DaSiamRPN backend uses CPU FP16 when available, otherwise
  CPU; OpenCV DNN does not provide an Apple MPS target for this tracker.

Both views use red 2-pixel boxes. The combined window and output video retain
the source dimensions in each view (3840x1080 combined); neither view is
resized. Each pane displays its processing FPS and dropped-frame count. If a
worker falls behind, its pending frame is replaced with the newest frame and
counted as dropped.

The three DaSiamRPN ONNX weights are downloaded from a pinned OpenCV Zoo
revision on first run and SHA-256 verified before use (about 154 MB total).
COCO's `bird` class does not distinguish eagles from other bird species, so
YOLO cannot verify the species. If multiple birds are present at first
detection, the highest-confidence bird is used as the automatic target.

## Setup

Use Python 3.10 or newer, then install the dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The script uses the local `yolo11s.pt` file when present. Ultralytics downloads
that weight if it is missing. MPS must be available; the script does not
silently fall back to CPU for YOLO.

## Run

```sh
python hawk_tracker.py /path/to/video.mp4
```

Playback starts at the first video frame without a manual ROI. SiamRPN waits
until YOLO/ByteTrack first detects a bird, then initializes automatically from
that box and continues on subsequent frames. Both views use the same source
frame timeline; press `q` to exit.
The merged video is saved to
`output/<video-name>_yolo11s_bytetrack_vs_siamrpn.mp4`; numbered suffixes
prevent overwriting previous results.
