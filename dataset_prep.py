import os
import zipfile
try:
    import kaggle
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False
from PIL import Image, ImageFilter
import numpy as np

def download_kaggle_dataset(dataset_name, download_path):
    """
    Download a dataset from Kaggle.
    You need to have kaggle API key set up.
    Example dataset: 'kmader/prescription-based-prediction' or similar.
    """
    if not os.path.exists(download_path):
        os.makedirs(download_path)
    kaggle.api.competition_download_files(dataset_name, path=download_path, quiet=False)
    # Unzip if necessary
    for file in os.listdir(download_path):
        if file.endswith('.zip'):
            with zipfile.ZipFile(os.path.join(download_path, file), 'r') as zip_ref:
                zip_ref.extractall(download_path)

def prepare_real_dataset(dataset_dir='dataset'):
    """
    Prepare a real dataset by downloading from Kaggle and organizing into good/bad.
    For demonstration, we'll use a placeholder; in practice, manually label or use a pre-labeled dataset.
    """
    # Example: Download a prescription dataset
    download_kaggle_dataset('kmader/prescription-based-prediction', 'temp_dataset')
    # Assume the dataset has images; you need to manually label them into good/bad based on criteria.
    # For now, create placeholders
    print("Downloaded dataset. Please manually label images into 'good' and 'bad' subdirectories based on criteria: good if readable text, bad if no text, unreadable/blurry/dark/shadows.")
    # You can use scripts to automate labeling if possible, but for now, manual.

def create_synthetic_dataset(output_dir, num_images_per_class=100):
    """
    Create synthetic good and bad quality prescription images.
    Good: Readable text on clear background.
    Bad: No text, unreadable/blurry text, dark, or with shadows.
    """
    good_dir = os.path.join(output_dir, 'good')
    bad_dir = os.path.join(output_dir, 'bad')
    os.makedirs(good_dir, exist_ok=True)
    os.makedirs(bad_dir, exist_ok=True)

    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()

    for i in range(num_images_per_class):
        # Good quality: Clear, readable text
        img_good = Image.new('RGB', (224, 224), color=(255, 255, 255))
        draw_good = ImageDraw.Draw(img_good)
        draw_good.text((10, 10), "Prescription: Aspirin 100mg", fill=(0, 0, 0), font=font)
        draw_good.text((10, 40), "Dosage: 1 tablet daily", fill=(0, 0, 0), font=font)
        img_good.save(os.path.join(good_dir, f'good_{i}.jpg'))

        # Bad quality variations
        bad_type = np.random.choice(['no_text', 'blurry', 'dark', 'shadow'])
        if bad_type == 'no_text':
            img_bad = Image.new('RGB', (224, 224), color=(255, 255, 255))
        elif bad_type == 'blurry':
            img_bad = img_good.copy()
            img_bad = img_bad.filter(ImageFilter.BLUR)
        elif bad_type == 'dark':
            img_bad = Image.new('RGB', (224, 224), color=(50, 50, 50))
            draw_bad = ImageDraw.Draw(img_bad)
            draw_bad.text((10, 10), "Prescription: Aspirin 100mg", fill=(100, 100, 100), font=font)
        elif bad_type == 'shadow':
            img_bad = Image.new('RGB', (224, 224), color=(200, 200, 200))
            draw_bad = ImageDraw.Draw(img_bad)
            # Add shadow effect
            draw_bad.text((12, 12), "Prescription: Aspirin 100mg", fill=(0, 0, 0), font=font)
            draw_bad.text((10, 10), "Prescription: Aspirin 100mg", fill=(255, 255, 255), font=font)
        img_bad.save(os.path.join(bad_dir, f'bad_{i}.jpg'))

    print(f"Synthetic dataset created in {output_dir} with {num_images_per_class} good and {num_images_per_class} bad images.")

if __name__ == "__main__":
    # Option 1: Download from Kaggle (replace with actual dataset name)
    # download_kaggle_dataset('your-dataset-name', 'dataset')

    # Option 2: Create synthetic dataset
    create_synthetic_dataset('dataset')
