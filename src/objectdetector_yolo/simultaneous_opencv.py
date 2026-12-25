"""Original approach, kept for reference — superseded by yolo_inference.py.

This was the first implementation: a single OpenCV loop that loads all
three YOLO models at once and runs every model on every frame.

That is not the right way to do it — all three models stay resident in
memory at the same time, and the heavy court pose model re-runs on
every frame even though the court never moves. The current pipeline
(yolo_inference.py + render_video.py) fixes this by running one model
at a time in three passes and sampling court keypoints every 30 frames.
"""

from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_VIDEO = PROJECT_ROOT / "assets" / "input_video.mp4"
OUTPUT_VIDEO = PROJECT_ROOT / "outputs" / "simultaneous_output.mp4"


def main():
    # All three models loaded simultaneously.
    player_model = YOLO(str(PROJECT_ROOT / "models" / "yolo26n.pt"))
    ball_model = YOLO(str(PROJECT_ROOT / "models" / "tennis_ball.pt"))
    court_model = YOLO(str(PROJECT_ROOT / "models" / "tennis_court_pose.pt"))

    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # All three models run on every frame, at the same time.
        players = player_model.predict(frame, classes=[0], conf=0.4, verbose=False)[0]
        ball = ball_model.predict(frame, conf=0.2, verbose=False)[0]
        court = court_model.predict(frame, conf=0.3, verbose=False)[0]

        # Draw People (Blue)
        for box in players.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 144, 30), 2)
            cv2.putText(frame, f"Player {conf:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 144, 30), 2)

        # Draw Ball (Yellow)
        for box in ball.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, f"Ball {conf:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Draw Court Keypoints (Red)
        if court.keypoints is not None and len(court.keypoints.xy) > 0:
            for pt_idx, (x, y) in enumerate(court.keypoints.xy[0]):
                x, y = int(x), int(y)
                if x > 0 and y > 0:
                    cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
                    cv2.putText(frame, str(pt_idx), (x + 6, y - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        out.write(frame)

    cap.release()
    out.release()
    print(f"Done! Annotated video saved to {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
