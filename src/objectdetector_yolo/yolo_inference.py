from ultralytics import YOLO

model=YOLO("/home/forest/objectDetector-Yolo/models/player_detect.pt")

result=model.track("/home/forest/objectDetector-Yolo/assets/input_video.mp4",save=True)