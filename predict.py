import os
# Reduce TensorFlow logging (must be set before importing tensorflow)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
import sys

def load_model(model_path="prescription_quality_model.h5"):
    """
    Load the trained model.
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
    # NOTE: depending on how classes were indexed during training,
    # you may need to invert this check. By default we assume
    # prob > 0.5 indicates the positive class (usually 'good').
    # Here we return BAD when probability <= 0.5 to be conservative.
    if prob > 0.5:
        return "GOOD"
    else:
        return "BAD"

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    img_path = sys.argv[1]
    model = load_model()
    result = predict_quality(model, img_path)
    print(result)  # Output for PHP to capture
