import os
from ultralytics import YOLO

# Load a pretrained YOLOv8 model
model = YOLO('yolov8n.pt')  # or yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt

data='../../../Roboflow-datasets/Poker-roboflow/data.yaml'  # Path to your Roboflow data.yaml file
if not os.path.exists(data):
    print(f"Data file {data} does not exist. Please check the path.")
    exit()

# Train the model on your Roboflow dataset
results = model.train(
    data=data,
    epochs=50,                       # Number of training epochs
    imgsz=640,                       # Image size
    batch=16,                         # Batch size
    split=0.2
)

# Validate the model
# results = model.val()

# Make predictions
#results = model('age.jpg')