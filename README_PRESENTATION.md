Presentation generation
=======================

This project includes a small script to generate a PowerPoint presentation summarizing the model and results.

Prerequisites
-------------
- Python 3.8+ installed and on your PATH.
- From PowerShell (Windows):

  ```powershell
  python -m pip install -r requirements.txt
  ```

Generate the presentation
-------------------------
From the project root (`c:\xampp\htdocs\ml`):

```powershell
python make_presentation.py
```

- Output: `presentation.pptx` will be created in the project root.
- If `history_v2.pkl` exists, an `assets/training_plot.png` will be generated and embedded.

Notes
-----
- If dependencies are missing, the script prints which packages to install.
- The script reads `MODEL_INTENTION.md`. Edit that file to update slide content.
