import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
import kagglehub

def download_dataset(dataset_handle: str = "aksha05/flower-image-dataset", target_dir: str = "data"):
    """
    Downloads a dataset from Kaggle using kagglehub and saves it into the local target directory.
    """
    # 1. Load API token from .env file
    project_root = Path(__file__).resolve().parent.parent
    env_path = project_root / ".env"
    load_dotenv(dotenv_path=env_path)
    
    api_token = os.getenv("KAGGLE_API_TOKEN")
    if api_token:
        os.environ["KAGGLE_API_TOKEN"] = api_token
        print("[INFO] Kaggle API token loaded successfully.")
    else:
        print("[WARNING] KAGGLE_API_TOKEN not found in environment or .env file.")

    # 2. Download latest version of dataset via kagglehub
    print(f"[INFO] Downloading dataset '{dataset_handle}' via Kaggle API...")
    cached_path = kagglehub.dataset_download(dataset_handle)
    print(f"[INFO] Dataset downloaded to cache: {cached_path}")

    # 3. Copy files to local target directory
    destination = project_root / target_dir
    destination.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Syncing files to project directory: {destination}")
    cached_path_obj = Path(cached_path)
    
    for item in cached_path_obj.iterdir():
        dest_item = destination / item.name
        if item.is_dir():
            shutil.copytree(item, dest_item, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dest_item)

    # 4. Summary & Verification
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [f for f in destination.rglob("*") if f.suffix.lower() in image_extensions]
    
    print("\n" + "=" * 60)
    print(" DATASET SUMMARY")
    print("=" * 60)
    print(f"Target Directory : {destination}")
    print(f"Total Images     : {len(images)}")
    
    # Category summary based on filename prefix
    categories = {}
    for img in images:
        if "_" in img.stem:
            cat = img.stem.rsplit("_", 1)[0]
        else:
            cat = img.parent.name
        categories[cat] = categories.get(cat, 0) + 1

    print("\nFlower Categories Breakdown:")
    for cat, count in sorted(categories.items()):
        print(f"  - {cat.replace('_', ' ').capitalize():<20} : {count:>4} images")
    print("=" * 60)
    print("[SUCCESS] Data collection complete! All image files are excluded by .gitignore.\n")

if __name__ == "__main__":
    download_dataset()
