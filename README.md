# PokerVision-Detect

This repository contains code and resources for training a YOLOv8 model to detect poker-related objects, and for serving predictions via a FastAPI API.

## Features

- Train a custom YOLOv8 model on your poker dataset
- Run predictions on images using a standalone script
- Serve predictions via a FastAPI API endpoint

## Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd PokerVision-Detect
   ```

2. **Install dependencies:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   pip install -r requirements.txt
   ```

3. **Add your trained model weights:**
   Place your trained weights (e.g., `best.pt`) in the `models/` directory.

## Training

Edit your `data/data.yaml` file to point to your training and validation images and labels.  
Train your model using Ultralytics YOLO:

```python
from ultralytics import YOLO
model = YOLO('yolov8n.pt')  # or your custom weights
model.train(data='data/data.yaml', epochs=50)
```

## Prediction (Standalone Script)

Run predictions on an image:

```bash
python predict-poker-screenshots.py
```

Edit the script to specify your image path.

## Prediction via API

Start the FastAPI server:

```bash
python api_server.py
```

Send an image to the API for prediction (using Python):

```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("path/to/your/image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

Or use curl:

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@path/to/your/image.jpg"
```

## Directory Structure

```
PokerVision-Detect/
│
├── api_server.py
├── predict-poker-screenshots.py
├── requirements.txt
├── models/
│   └── best.pt
├── data/
│   ├── data.yaml
│   └── images/
│   └── labels/
├── .gitignore
└── README.md
```

## License

Specify your license here.

---

Feel free to customize this README