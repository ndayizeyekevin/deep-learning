import os
import io
import json
from PIL import Image
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = FastAPI()

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, 'best_model_v2.h5')

# Load model once at startup
model = tf.keras.models.load_model(MODEL_PATH)

# Load class mapping if present
mapping_path = os.path.join(BASE_DIR, 'class_indices.json')
if os.path.exists(mapping_path):
    try:
        with open(mapping_path, 'r') as f:
            class_map = json.load(f)
        inv_map = {int(v): k for k, v in class_map.items()}
    except Exception:
        inv_map = {0: 'bad', 1: 'good'}
else:
    inv_map = {0: 'bad', 1: 'good'}


def preprocess_image_file(file_bytes, target_size=(224, 224)):
    img = Image.open(io.BytesIO(file_bytes)).convert('RGB')
    img = img.resize(target_size)
    arr = np.array(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, 0)
    return arr


@app.post('/predict')
async def predict_endpoint(file: UploadFile = File(...)):
    try:
        content = await file.read()

        # Quick blank-image heuristic (same as predict.py)
        img = Image.open(io.BytesIO(content)).convert('L')
        arr = np.array(img)
        std = float(np.std(arr))
        bright_pixels = np.sum(arr >= 250)
        frac = bright_pixels / (arr.size + 1e-9)
        if std < 7.0 or frac >= 0.99:
            return JSONResponse({'label': 'BAD', 'probability': 0.0})

        img_array = preprocess_image_file(content)
        prob = float(model.predict(img_array)[0][0])
        # Use balanced threshold (0.55) - slightly conservative but not overly strict
        pred_index = 1 if prob > 0.55 else 0
        label = inv_map.get(pred_index, 'unknown').upper()
        return JSONResponse({'label': label, 'probability': prob})
    except Exception as e:
        return JSONResponse({'error': str(e)}, status_code=500)
