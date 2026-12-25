# Object Detector — YOLO Tennis Analysis

A small computer-vision project that watches a tennis match video and
finds three things in it: the **players**, the **ball**, and the
**court lines** (as keypoints). It saves every detection per frame to a
JSON file, then draws them onto the video so you can watch the annotated
result.

![Sample frame from the input video](assets/sample_frame.png)

## How it works

Inference runs as three separate passes over the video — one model at a
time, so memory stays manageable on a laptop:

| Pass | What it finds | Model | Notes |
| --- | --- | --- | --- |
| 1 | Players | `models/yolo26n.pt` (stock YOLO, class 0) | The small "nano" model, ~3× faster on CPU |
| 2 | Tennis ball | `models/tennis_ball.pt` (fine-tuned) | Trained on the dataset in `training/` |
| 3 | Court keypoints | `models/tennis_court_pose.pt` (pose model) | Sampled every 30 frames — the court doesn't move |

All results land in `outputs/detections.json`, keyed by frame number
(`people`, `ball`, `court`). The second script reads that file and
renders `outputs/merged_output.mp4`: blue boxes around players, a yellow
box around the ball, and numbered red dots on the court keypoints.

**Implementation history:** the three-pass approach above was
implemented with AI assistance. The author's original implementation
used OpenCV with a single loop that loaded all three models at once and
ran them simultaneously on every frame. That was not the right thing to
do: all three models stayed in memory together, and the court pose
model re-ran on every frame even though the court never moves. That
original version is kept in this repo as
`src/objectdetector_yolo/simultaneous_opencv.py` for reference only —
the 3-pass pipeline above is the one to actually run.

## Project layout

```
objectDetector-Yolo/
├── assets/                 sample video + frame used for testing
│   ├── input_video.mp4
│   └── sample_frame.png
├── models/                 YOLO weights (see table above)
│   ├── tennis_ball.pt          fine-tuned ball detector (used)
│   ├── tennis_ball_last.pt     final-epoch checkpoint of the same run
│   ├── tennis_court_pose.pt    court keypoint model
│   ├── yolo26n.pt              stock nano model (players)
│   └── yolo26m.pt              stock base model the ball detector was fine-tuned from
├── outputs/                generated: detections.json + merged_output.mp4
├── src/objectdetector_yolo/
│   ├── yolo_inference.py   the 3 detection passes → outputs/detections.json
│   ├── render_video.py     draws detections.json onto the video → outputs/merged_output.mp4
│   └── simultaneous_opencv.py   original all-models-at-once OpenCV version (reference only)
└── training/               how the fine-tuned models were made (Google Colab)
    ├── colab_finetune_models.ipynb    trains both tennis_ball.pt and tennis_court_pose.pt
    ├── tennis_ball_detector_training.ipynb
    └── tennis-ball-detection-6/   Roboflow dataset (428 train / 100 valid / 50 test images)
```

## Run it

```bash
uv sync                                      # create .venv and install ultralytics
uv run python -m objectdetector_yolo.yolo_inference   # 3 passes → outputs/detections.json
uv run python -m objectdetector_yolo.render_video     # → outputs/merged_output.mp4
```

To analyse your own match, replace `assets/input_video.mp4` with your
video (keep the same filename) and re-run the two commands. Paths in the
scripts are anchored to the project root, so they work from any folder.

## Training the models

Both fine-tuned models were trained in Google Colab —
`training/colab_finetune_models.ipynb` has the full code for the ball
detector and the court pose model, with the same hyperparameters saved
in the checkpoints. `training/tennis_ball_detector_training.ipynb`
covers just the ball detector: it downloads the
[Roboflow tennis-ball-detection](https://roboflow.com) dataset and
fine-tunes `yolo26m.pt` on it for up to 100 epochs. Set your
`ROBOFLOW_API_KEY` environment variable first — never paste the key
into the notebook. The resulting `best.pt` is what ships here as
`models/tennis_ball.pt`.

The court keypoints model (`models/tennis_court_pose.pt`) was trained on
[`tennis_court_det_dataset.zip`](https://drive.google.com/file/d/1lhAaeQCmk2y440PmagA0KmIVBIysVMwu/view)
(Google Drive). That raw dataset was not in YOLO format, so it was
converted (AI-assisted conversion) into YOLO pose format — train/val
splits, one label file per image with the 14 court keypoints, and a
`data.yaml` (`kpt_shape: [14, 3]`) — and that converted dataset is what
trained the model. Neither the raw zip nor the converted copy is in
this repo; Section 2 of the Colab notebook describes the expected
converted layout.

## Tech

Python 3.11+ · [Ultralytics YOLO](https://docs.ultralytics.com) ·
OpenCV (video I/O and drawing) · PyTorch (via Ultralytics)
