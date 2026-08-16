"""Central configuration for LeafLens.

Everything path- and constant-related lives here so the rest of the app never
has to guess where files are relative to the current working directory.
"""
import os
from pathlib import Path

# Anchor every path to the project root (the folder that contains this package),
# so the app runs the same no matter where it is launched from.
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / "leaflens" / "cache"
UPLOAD_DIR = BASE_DIR / "leaflens" / "static" / "uploads"

MODEL_PATH = DATA_DIR / "plant_disease_model_1_latest.pt"
DISEASE_CSV = DATA_DIR / "disease_info.csv"
SUPPLEMENT_CSV = DATA_DIR / "supplement_info.csv"

# Number of output classes the CNN was trained on.
NUM_CLASSES = 39

# Class index that means "this image isn't a leaf at all".
BACKGROUND_INDEX = 4

# Indices that correspond to a healthy plant (no disease present).
HEALTHY_INDICES = {3, 5, 7, 11, 15, 18, 20, 23, 24, 25, 28, 38}

# Plants the model understands, shown on the home page.
SUPPORTED_PLANTS = [
    "Apple", "Blueberry", "Cherry", "Corn", "Grape", "Orange", "Peach",
    "Pepper Bell", "Potato", "Raspberry", "Soybean", "Squash",
    "Strawberry", "Tomato",
]


class Config:
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change-in-prod")
    UPLOAD_FOLDER = str(UPLOAD_DIR)
    MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB cap on uploads
    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
