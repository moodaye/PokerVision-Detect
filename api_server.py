from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import uvicorn
import tempfile

app = FastAPI()
model = YOLO('./models/best.pt')

@app.post('/predict')
def predict_image(file: UploadFile = File(...)):
    # Save uploaded image to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp:
        temp.write(file.file.read())
        temp_path = temp.name
    # Run prediction
    results = model(temp_path)
    json_output = results[0].tojson()
    return JSONResponse(content=json_output)

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
