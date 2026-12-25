"""Draw detections.json onto the input video.

Blue boxes for players, yellow for the ball, red dots for court
keypoints (reused between the frames they were sampled on).
Output: outputs/merged_output.mp4
"""

import json
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_VIDEO = PROJECT_ROOT / "assets" / "input_video.mp4"
DETECTIONS_PATH = PROJECT_ROOT / "outputs" / "detections.json"
OUTPUT_VIDEO = PROJECT_ROOT / "outputs" / "merged_output.mp4"


def main():
    with open(DETECTIONS_PATH) as f:
        detections = json.load(f)

    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, fps, (width, height))

    frame_idx = 0
    current_court_kpts = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        idx_str = str(frame_idx)

        # Update court keypoints every 30 frames (reuses previous keypoints in between)
        if idx_str in detections["court"]:
            current_court_kpts = detections["court"][idx_str]

        # Draw People (Blue)
        for x1, y1, x2, y2, conf in detections["people"].get(idx_str, []):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 144, 30), 2)
            cv2.putText(frame, f"Player {conf:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 144, 30), 2)

        # Draw Ball (Yellow)
        for x1, y1, x2, y2, conf in detections["ball"].get(idx_str, []):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, f"Ball {conf:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Draw Court Keypoints (Red)
        for pt_idx, (x, y) in enumerate(current_court_kpts):
            if x > 0 and y > 0:
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(frame, str(pt_idx), (x + 6, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"Done! Final merged video saved to {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
