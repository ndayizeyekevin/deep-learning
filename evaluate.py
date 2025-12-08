import matplotlib.pyplot as plt
import pickle
import sys
import os
import json
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


def compute_confusion_matrix(model_path, data_dir, class_indices_path, threshold=0.55):
    """
    Compute confusion matrix by evaluating model on all images in data_dir.
    Assumes data_dir has subdirectories: 'good' and 'bad'
    """
    try:
        model = load_model(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None, None
    
    # Load class indices
    if os.path.exists(class_indices_path):
        with open(class_indices_path, 'r') as f:
            class_indices = json.load(f)
        # Reverse mapping: folder_name -> class_index
        class_name_to_idx = {v: k for k, v in class_indices.items()}
    else:
        class_name_to_idx = {'bad': 0, 'good': 1}
    
    y_true = []
    y_pred = []
    
    # Walk through data_dir and load images
    for class_name in ['bad', 'good']:
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            continue
        
        class_label = class_name_to_idx.get(class_name, 0 if class_name == 'bad' else 1)
        
        for img_file in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_file)
            if not os.path.isfile(img_path):
                continue
            
            try:
                img = image.load_img(img_path, target_size=(224, 224))
                img_array = image.img_to_array(img) / 255.0
                img_array = np.expand_dims(img_array, axis=0)
                
                prediction = model.predict(img_array, verbose=0)
                pred_prob = prediction[0][0]
                pred_label = 1 if pred_prob >= threshold else 0
                
                y_true.append(class_label)
                y_pred.append(pred_label)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
    
    if len(y_true) == 0:
        print("No images found in data directory.")
        return None, None, None
    
    return np.array(y_true), np.array(y_pred), class_name_to_idx


def plot_confusion_matrix(y_true, y_pred, class_names=['BAD', 'GOOD']):
    """
    Plot confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap='Blues', aspect='auto')
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    # Add text annotations
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
    
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(range(len(class_names)), class_names)
    plt.yticks(range(len(class_names)), class_names)
    plt.tight_layout()
    plt.show()


def plot_history(history):
    """
    Plot training and validation accuracy and loss.
    Assumes history is a Keras History object or a dict with keys: 'accuracy', 'val_accuracy', 'loss', 'val_loss'
    """
    # If history is a dict (e.g., loaded from file), use it directly
    if isinstance(history, dict):
        acc = history.get('accuracy', [])
        val_acc = history.get('val_accuracy', [])
        loss = history.get('loss', [])
        val_loss = history.get('val_loss', [])
    else:
        # Assuming Keras History object
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        loss = history.history['loss']
        val_loss = history.history['val_loss']

    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'bo-', label='Training accuracy')
    plt.plot(epochs, val_acc, 'ro-', label='Validation accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'bo-', label='Training loss')
    plt.plot(epochs, val_loss, 'ro-', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.show()

if __name__ == "__main__":
    # Accept optional history file path as first argument
    hist_file = 'history_v2.pkl'
    if len(sys.argv) > 1:
        hist_file = sys.argv[1]

    try:
        with open(hist_file, 'rb') as f:
            history = pickle.load(f)
    except FileNotFoundError:
        print(f"History file not found: {hist_file}")
        sys.exit(1)

    # If history was saved from model.fit() as history.history (a dict), use it directly
    if isinstance(history, dict):
        hist_dict = history
    else:
        # Could be the Keras History object
        hist_dict = getattr(history, 'history', {})

    # Print final metrics if available
    def final_metric(name):
        vals = hist_dict.get(name, [])
        return vals[-1] if len(vals) > 0 else None

    train_acc = final_metric('accuracy')
    val_acc = final_metric('val_accuracy')
    train_loss = final_metric('loss')
    val_loss = final_metric('val_loss')

    if train_acc is not None:
        print(f"Final Training Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
    if val_acc is not None:
        print(f"Final Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    if train_loss is not None:
        print(f"Final Training Loss: {train_loss:.4f}")
    if val_loss is not None:
        print(f"Final Validation Loss: {val_loss:.4f}")

    plot_history(hist_dict)
    
    # Compute and display confusion matrix
    print("\n--- Computing Confusion Matrix ---")
    model_path = 'best_model_v2.h5'
    data_dir = 'dataset'
    class_indices_path = 'class_indices.json'
    
    if os.path.exists(model_path) and os.path.exists(data_dir):
        y_true, y_pred, class_mapping = compute_confusion_matrix(model_path, data_dir, class_indices_path, threshold=0.55)
        
        if y_true is not None and len(y_true) > 0:
            print(f"Total predictions: {len(y_true)}")
            
            # Compute metrics
            precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            
            print(f"Precision (weighted): {precision:.4f}")
            print(f"Recall (weighted): {recall:.4f}")
            print(f"F1-Score (weighted): {f1:.4f}")
            
            plot_confusion_matrix(y_true, y_pred, class_names=['BAD', 'GOOD'])
        else:
            print("Could not compute confusion matrix.")
    else:
        print(f"Model or data directory not found. Skipping confusion matrix.")
        if not os.path.exists(model_path):
            print(f"  - Model: {model_path} (not found)")
        if not os.path.exists(data_dir):
            print(f"  - Data: {data_dir} (not found)")
    
    print("Evaluation complete.")

