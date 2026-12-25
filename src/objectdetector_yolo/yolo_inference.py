from ultralytics import YOLO
import os

model=YOLO(os.path.join(".","models_finetuned","best.pt"))

result=model.predict(os.path.join(".","input_vids","input_video.mp4"),conf=0.2,save=True)


