"""Run YOLO inference on a tennis video, pass by pass.

Pass 1 finds the players, pass 2 the tennis ball, pass 3 the court
keypoints. Results are saved frame by frame to outputs/detections.json,
which render_video.py then turns into an annotated video.
"""

import gc
import json
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_VIDEO = PROJECT_ROOT / "assets" / "input_video.mp4"
DETECTIONS_PATH = PROJECT_ROOT / "outputs" / "detections.json"

PLAYER_MODEL = PROJECT_ROOT / "models" / "yolo26n.pt"  # nano: fast on CPU
BALL_MODEL = PROJECT_ROOT / "models" / "tennis_ball.pt"  # fine-tuned
COURT_MODEL = PROJECT_ROOT / "models" / "tennis_court_pose.pt"  # keypoints

COURT_EVERY_N_FRAMES = 30  # the court doesn't move, so sample sparsely


def unload_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def detect_boxes(model, conf, **kwargs):
    """Run a detection pass, returning {frame_index: [[x1, y1, x2, y2, conf], ...]}."""
    detections = {}
    for frame_idx, result in enumerate(
        model.predict(str(INPUT_VIDEO), conf=conf, stream=True, verbose=False, **kwargs)
    ):
        boxes = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            boxes.append([x1, y1, x2, y2, round(float(box.conf[0]), 2)])
        detections[str(frame_idx)] = boxes
    return detections


def main():
    all_detections = {"people": {}, "ball": {}, "court": {}}

    # --- PASS 1: Detect People (Using lightweight nano model for laptop speed) ---
    print("Pass 1/3: Detecting players...")
    person_model = YOLO(str(PLAYER_MODEL))  # Swapped from 'm' to 'n' for 3x faster CPU speed
    all_detections["people"] = detect_boxes(person_model, conf=0.4, classes=[0])
    unload_model(person_model)

    # --- PASS 2: Detect Tennis Ball ---
    print("Pass 2/3: Detecting tennis ball...")
    ball_model = YOLO(str(BALL_MODEL))
    all_detections["ball"] = detect_boxes(ball_model, conf=0.2)
    unload_model(ball_model)

    # --- PASS 3: Detect Tennis Court Keypoints (Every 30th frame to save massive time) ---
    print("Pass 3/3: Detecting court keypoints...")
    court_model = YOLO(str(COURT_MODEL))
    for frame_idx, r in enumerate(
        court_model.predict(
            str(INPUT_VIDEO), conf=0.3, vid_stride=COURT_EVERY_N_FRAMES,
            stream=True, verbose=False,
        )
    ):
        actual_frame = frame_idx * COURT_EVERY_N_FRAMES
        kpts_list = []
        if r.keypoints is not None and len(r.keypoints.xy) > 0:
            for x, y in r.keypoints.xy[0]:
                kpts_list.append([int(x), int(y)])
        all_detections["court"][str(actual_frame)] = kpts_list
    unload_model(court_model)

    # Save all results to JSON
    DETECTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DETECTIONS_PATH, "w") as f:
        json.dump(all_detections, f)

    print(f"All inference passes complete! Saved detections to {DETECTIONS_PATH}")


if __name__ == "__main__":
    main()
