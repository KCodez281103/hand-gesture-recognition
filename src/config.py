from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path("/mnt/c/Users/Emman/Downloads/Master_dataset")
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MANIFEST_DIR = OUTPUT_DIR / "manifests"
MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = OUTPUT_DIR / "reports"
METRICS_DIR = OUTPUT_DIR / "metrics"

DATASET_MANIFEST_PATH = MANIFEST_DIR / "dataset_manifest.csv"
SPLITS_PATH = MANIFEST_DIR / "splits.csv"

IMAGE_SIZE = 224
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

BATCH_SIZE = 32
NUM_WORKERS = 2
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
LR_SCHEDULER_PATIENCE = 2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
