Model Intention Report
======================

Project: Prescription Image Quality Classifier
Date: 2025-12-06
Author: (Generated)

Overview
--------
This project aims to automatically detect whether an uploaded prescription image is of sufficient quality (GOOD) or not (BAD) for downstream medical information management systems. The solution combines a trained deep-learning classifier with practical preprocessing checks and an optional OCR-based fallback.

Objectives
----------
- Provide a quick, automated quality check for uploaded prescription images.
- Reduce manual review and improve downstream OCR/processing reliability.
- Offer robust behavior in low-data scenarios by combining model inference and rule-based checks.

Dataset & Preparation
---------------------
- Dataset directories: `dataset/good` and `dataset/bad`.
- Synthetic data generation available via `dataset_prep.py` (creates 224x224 images with text/no-text variations).
- The production training run used a small dataset (63 training, 14 validation images in the final run). Consider expanding to several hundred labeled images for greater stability.
- Preprocessing: images resized to 224x224 and rescaled (1./255). Augmentation (rotation, shifts, zoom, brightness, shear, flips) used during training to improve generalization.

Model Architecture
------------------
- Base: MobileNetV2 (pretrained on ImageNet).
- v1: Base model was fine-tuned (base_model.trainable=True) — led to overfitting on small data.
- v2 (recommended): Frozen base (`base_model.trainable=False`) + classifier head with:
  - GlobalAveragePooling2D
  - Dense(256) + Dropout(0.4) + L2 regularization
  - Dense(128) + Dropout(0.3) + L2 regularization
  - Dense(1, activation='sigmoid')
- Optimization: Adam. For v2 the top layers were trained with lr=1e-3 and callbacks (ModelCheckpoint, EarlyStopping, ReduceLROnPlateau).

Training & Evaluation
---------------------
- `train_v2.py` implements the improved training flow and saves:
  - `best_model_v2.h5` (best checkpoint)
  - `prescription_quality_model_v2.h5` (final model)
  - `history_v2.pkl` (training history)
  - `class_indices.json` (mapping between folder names and class labels)

- Final metrics from the most recent run:
  - Final Training Accuracy: 98.41%
  - Final Validation Accuracy: 92.86%
  - Best validation accuracy (checkpoint): 100% on a small validation sample (use cautiously)
  - Note: validation set was small — metrics have high variance. Create a larger held-out test set for reliable evaluation.

Prediction & Deployment
-----------------------
- `predict.py` and `predict_server.py` perform inference. `predict_server.py` is a FastAPI server that keeps the model loaded for low-latency inference.
- A separate OCR-based approach was developed (`ml_ocr/`) using Tesseract to detect readable text as a strong signal for GOOD quality. OCR approach requires installing Tesseract binary and `pytesseract`.
- `index.php` (web front-end) posts uploaded images to the local FastAPI server and displays GOOD/BAD messages.

Limitations & Risks
-------------------
- Small training dataset leads to fragile models; recommend collecting 500+ labeled images.
- Current validation sets are small; please evaluate on a larger, disjoint test set.
- OCR approach may fail on very noisy or low-resolution images.
- Running TensorFlow under Apache/PHP by spawning processes is slow — FastAPI server addresses this by keeping the model loaded in memory.

Next Steps
----------
1. Expand dataset with real prescriptions across devices, lighting, and rotations.
2. Build a proper test set and compute confusion matrix, precision/recall, and ROC curves.
3. Integrate lightweight text-detection (OCR) as a hybrid rule to complement model predictions.
4. Deploy the FastAPI server as a service (NSSM or systemd) to ensure reliability.
5. Add logging and monitoring for prediction quality in production.

Appendix
--------
- Files of interest:
  - `train.py`, `train_v2.py` — training scripts
  - `predict.py`, `predict_server.py` — prediction scripts & server
  - `ml_ocr/` — OCR-based alternative (requires Tesseract)
  - `history_v2.pkl` — training history for v2 run
  - `best_model_v2.h5` — recommended model checkpoint


Prepared for presentation: see `make_presentation.py` to build a PowerPoint for a 2-person presentation.
