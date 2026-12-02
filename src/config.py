
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Main directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Dataset configuration
DATASET_NAME = "UNSW-NB15"

TARGET_BINARY = "label"
TARGET_MULTICLASS = "attack_cat"

# Model configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Create directories if they do not exist
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    RESULTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

print("Project configuration loaded successfully.")
print(f"Project directory: {PROJECT_ROOT}")
print(f"Dataset: {DATASET_NAME}")
