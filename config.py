"""Central configuration for the Indian Sign Language (ISL) Motion Recognition project."""

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "isl_motion_lstm.pt"
LABELS_PATH = MODEL_DIR / "labels.json"

# Motion signs to recognize.
# Keep "no_sign" as an idle/neutral class so the model stays quiet when you aren't signing.
SIGNS = [
    "hello",
    "thank_you",
    "help",
    "please",
    "sorry",
    "no_sign",
]

# Sequence & feature settings
SEQUENCE_LENGTH = 30          # Frames per sign clip (~1.0 to 1.5 seconds of motion)
SEQUENCES_PER_SIGN = 25       # Clips to record per sign (~4-5 minutes total for 6 classes)
POSE_LANDMARKS = 33           # MediaPipe Pose (x, y, z, visibility) -> 132 values
HAND_LANDMARKS = 21           # MediaPipe Hand (x, y, z) -> 63 values per hand
FEATURE_DIM = POSE_LANDMARKS * 4 + HAND_LANDMARKS * 3 * 2  # 258 features per frame

# Training hyperparameters
EPOCHS = 80
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3
AUGMENT_FACTOR = 4            # Creates 4 augmented copies per training clip
VAL_SPLIT = 0.2
RANDOM_SEED = 42

# Real-time inference settings
CONFIDENCE_THRESHOLD = 0.70   # Minimum softmax probability to accept a sign
STABILITY_FRAMES = 8          # Consecutive matching frames before committing a word
MAX_SENTENCE_LEN = 8          # Max words shown in the on-screen sentence bar
CAMERA_INDEX = 0              # Default webcam index (try 1 if external webcam)
