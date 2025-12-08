"""
make_presentation.py
Generates `presentation.pptx` from `MODEL_INTENTION.md` and optional `history_v2.pkl`.

Usage:
  python make_presentation.py

If dependencies are missing, the script will print an instruction to install them:
  python -m pip install -r requirements.txt

Outputs:
  - presentation.pptx
  - assets/training_plot.png (if training history exists)

"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_INTENTION = ROOT / "MODEL_INTENTION.md"
HISTORY_PKL = ROOT / "history_v2.pkl"
OUT_PPTX = ROOT / "presentation.pptx"
ASSETS_DIR = ROOT / "assets"
ASSETS_DIR.mkdir(exist_ok=True)


def ensure_imports():
    missing = []
    try:
        import pptx
    except Exception:
        missing.append('python-pptx')
    try:
        import matplotlib.pyplot as plt
    except Exception:
        missing.append('matplotlib')
    try:
        from PIL import Image
    except Exception:
        missing.append('Pillow')
    if missing:
        print("Missing packages:", ", ".join(missing))
        print("Install them with: python -m pip install -r requirements.txt")
        return False
    return True


def read_model_intention():
    if not MODEL_INTENTION.exists():
        print(f"{MODEL_INTENTION} not found.")
        return ""
    return MODEL_INTENTION.read_text(encoding='utf-8')


def create_training_plot():
    if not HISTORY_PKL.exists():
        print("No history_v2.pkl found — skipping training plot.")
        return None
    try:
        import pickle
        import matplotlib.pyplot as plt
        history = pickle.load(open(HISTORY_PKL, 'rb'))
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        # Accuracy
        if 'accuracy' in history and 'val_accuracy' in history:
            ax[0].plot(history['accuracy'], label='train')
            ax[0].plot(history['val_accuracy'], label='val')
            ax[0].set_title('Accuracy')
            ax[0].legend()
        else:
            ax[0].text(0.5, 0.5, 'No accuracy data', ha='center')
        # Loss
        if 'loss' in history and 'val_loss' in history:
            ax[1].plot(history['loss'], label='train')
            ax[1].plot(history['val_loss'], label='val')
            ax[1].set_title('Loss')
            ax[1].legend()
        else:
            ax[1].text(0.5, 0.5, 'No loss data', ha='center')
        plt.tight_layout()
        out = ASSETS_DIR / 'training_plot.png'
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved training plot to {out}")
        return out
    except Exception as e:
        print("Failed to create training plot:", e)
        return None


def create_evaluation_matrix():
    """Compute confusion matrix and metrics from validation data."""
    try:
        import pickle
        import numpy as np
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, classification_report
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        import json
        
        model_path = ROOT / "best_model_v2.h5"
        if not model_path.exists():
            print("Model best_model_v2.h5 not found — skipping confusion matrix.")
            return None
        
        # Load class indices
        class_indices = {}
        class_indices_path = ROOT / "class_indices.json"
        if class_indices_path.exists():
            class_indices = json.load(open(class_indices_path))
        class_names = sorted(class_indices, key=class_indices.get) if class_indices else ['bad', 'good']
        
        # Load model (suppress TF logs)
        import os
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        
        model = load_model(str(model_path))
        
        # Prepare validation data from dataset/
        dataset_path = ROOT / "dataset"
        if not dataset_path.exists():
            print("dataset/ directory not found — skipping confusion matrix.")
            return None
        
        val_datagen = ImageDataGenerator(rescale=1./255.)
        val_data = val_datagen.flow_from_directory(
            str(dataset_path),
            target_size=(224, 224),
            batch_size=32,
            shuffle=False,
            classes=class_indices if class_indices else None
        )
        
        # Predict on all validation data
        y_pred = model.predict(val_data, verbose=0)
        y_pred_labels = (y_pred.flatten() > 0.5).astype(int)  # threshold 0.5
        y_true = val_data.classes
        
        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred_labels)
        report = classification_report(y_true, y_pred_labels, target_names=class_names, output_dict=True)
        
        # Plot confusion matrix
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap='Blues')
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Confusion Matrix (Validation Set)')
        
        # Add counts to cells
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='black')
        
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        out = ASSETS_DIR / 'confusion_matrix.png'
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved confusion matrix to {out}")
        
        # Print report to console
        print("\nClassification Report (Validation Set):")
        print(classification_report(y_true, y_pred_labels, target_names=class_names))
        
        return out, report
    except Exception as e:
        print(f"Failed to create confusion matrix: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def split_lines(md_text, max_lines=6):
    lines = [l.strip() for l in md_text.splitlines() if l.strip()]
    return lines[:max_lines]


def build_presentation(md_text, plot_path=None, eval_matrix_path=None, report=None):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    prs = Presentation()

    # Title slide
    title_slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(title_slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]
    title.text = "Prescription Image Quality — Model Summary"
    subtitle.text = "Auto-generated presentation"

    # Overview slide
    bullet_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(bullet_layout)
    slide.shapes.title.text = "Overview"
    body = slide.shapes.placeholders[1].text_frame
    for line in split_lines(md_text, max_lines=8):
        p = body.add_paragraph()
        p.text = line
        p.level = 0

    # Dataset slide
    slide = prs.slides.add_slide(bullet_layout)
    slide.shapes.title.text = "Dataset & Preparation"
    body = slide.shapes.placeholders[1].text_frame
    ds_lines = [l for l in md_text.splitlines() if 'Dataset' in l or 'dataset' in l or 'synthetic' in l]
    if not ds_lines:
        ds_lines = ["See MODEL_INTENTION.md for details."]
    for line in ds_lines[:6]:
        p = body.add_paragraph(); p.text = line; p.level = 0

    # Architecture slide
    slide = prs.slides.add_slide(bullet_layout)
    slide.shapes.title.text = "Model Architecture"
    body = slide.shapes.placeholders[1].text_frame
    arch_lines = [l for l in md_text.splitlines() if 'MobileNetV2' in l or 'architecture' in l or 'Dropout' in l]
    if not arch_lines:
        arch_lines = ["MobileNetV2 base + classifier head (Dropout, L2)."]
    for line in arch_lines[:6]:
        p = body.add_paragraph(); p.text = line; p.level = 0

    # Training slide with plot
    slide = prs.slides.add_slide(bullet_layout)
    slide.shapes.title.text = "Training & Loss Curves"
    body = slide.shapes.placeholders[1].text_frame
    body.text = "Training and validation accuracy/loss over epochs."
    if plot_path and plot_path.exists():
        left = Inches(0.5)
        top = Inches(2.0)
        pic = slide.shapes.add_picture(str(plot_path), left, top, width=Inches(9))

    # Evaluation Matrix slide
    if eval_matrix_path and eval_matrix_path.exists():
        slide = prs.slides.add_slide(bullet_layout)
        slide.shapes.title.text = "Evaluation: Confusion Matrix"
        body = slide.shapes.placeholders[1].text_frame
        body.text = "Validation set predictions vs. true labels."
        if report:
            # Add accuracy, precision, recall from report
            try:
                accuracy = report.get('accuracy', 'N/A')
                body.add_paragraph(f"Overall Accuracy: {accuracy:.2%}" if isinstance(accuracy, float) else f"Overall Accuracy: {accuracy}")
                if 'good' in report:
                    p = body.add_paragraph(f"Good Precision: {report['good'].get('precision', 'N/A'):.2f}")
                    p = body.add_paragraph(f"Good Recall: {report['good'].get('recall', 'N/A'):.2f}")
            except:
                pass
        left = Inches(1.5)
        top = Inches(2.5)
        pic = slide.shapes.add_picture(str(eval_matrix_path), left, top, width=Inches(7))

    # Deployment slide
    slide = prs.slides.add_slide(bullet_layout)
    slide.shapes.title.text = "Deployment & Usage"
    body = slide.shapes.placeholders[1].text_frame
    body.text = "FastAPI server for low-latency inference; OCR fallback available via Tesseract."

    # Next steps slide
    slide = prs.slides.add_slide(bullet_layout)
    slide.shapes.title.text = "Next Steps"
    body = slide.shapes.placeholders[1].text_frame
    for t in ["Collect more labeled data (500+ images)", "Add held-out test set and compute confusion matrix", "Deploy FastAPI as a service", "Add monitoring for prediction quality"]:
        p = body.add_paragraph(); p.text = t; p.level = 0

    # Speaker notes example (two presenters)
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Speaker Notes (Example)"
    body = slide.shapes.placeholders[1].text_frame
    body.text = "Presenter 1: Introduce problem and dataset.\nPresenter 2: Model details and deployment plan."

    prs.save(str(OUT_PPTX))
    print(f"Saved presentation to {OUT_PPTX}")


def main():
    ok = ensure_imports()
    md_text = read_model_intention()
    plot = None
    eval_matrix = None
    report = None
    if ok:
        plot = create_training_plot()
        eval_matrix, report = create_evaluation_matrix()
        build_presentation(md_text, plot, eval_matrix, report)
    else:
        print("Cannot build presentation until dependencies are installed.")


if __name__ == '__main__':
    main()
