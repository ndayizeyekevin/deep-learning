import os
# Reduce TensorFlow logging (must be set before importing tensorflow)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
import sys
import json

def load_model(model_path="best_model_v2.h5"):
    """
    Load the trained model (improved v2 with frozen base + dropout).
    """
    # Resolve model path relative to this script
    base_dir = os.path.dirname(__file__)
    full_path = model_path if os.path.isabs(model_path) else os.path.join(base_dir, model_path)
    model = tf.keras.models.load_model(full_path)
    return model

def preprocess_image(img_path, target_size=(224, 224)):
    """
    Preprocess the image for prediction.
    """
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Rescale
    return img_array


def is_blank_image(img_path, std_threshold=7.0, bright_frac_threshold=0.99, bright_value=250):
    """
    Quick heuristic to detect blank/near-blank images.
    Returns True if the image is considered blank (mostly white or very low variance).
    """
    try:
        img = Image.open(img_path).convert('L')
        arr = np.array(img)
        # Standard deviation check (low variance -> likely blank)
        std = float(np.std(arr))
        if std < std_threshold:
            return True

        # Fraction of very bright pixels (near-white)
        bright_pixels = np.sum(arr >= bright_value)
        frac = bright_pixels / (arr.size + 1e-9)
        if frac >= bright_frac_threshold:
            return True

        return False
    except Exception:
        # If we can't open/process the image, treat as bad
        return True

def predict_quality(model, img_path):
    """
    Predict if the image is good or bad quality.
    """
    # Reject blank images immediately
    if is_blank_image(img_path):
        return "BAD"

    img_array = preprocess_image(img_path)
    prediction = model.predict(img_array)
    # Sigmoid single-output: probability for class index 1
    prob = float(prediction[0][0])

    # Load class mapping if present to interpret index -> label
    base_dir = os.path.dirname(__file__)
    mapping_path = os.path.join(base_dir, 'class_indices.json')
    if os.path.exists(mapping_path):
        try:
            with open(mapping_path, 'r') as f:
                class_indices = json.load(f)
            inv_map = {int(v): k for k, v in class_indices.items()}
        except Exception:
            inv_map = {0: 'bad', 1: 'good'}
    else:
        inv_map = {0: 'bad', 1: 'good'}

    # Use balanced threshold (0.55) - slightly conservative but not overly strict
    pred_index = 1 if prob > 0.55 else 0
    label = inv_map.get(pred_index, 'unknown').upper()
    return label

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    img_path = sys.argv[1]
    model = load_model()
    result = predict_quality(model, img_path)
    print(result)  # Output for PHP to capture
