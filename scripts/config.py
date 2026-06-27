"""
One place for all the settings.

Change the values here once, and every step script (1 to 4) picks them up.
This is the only file you need to edit to switch between the six experiments
we ran (three models, each with and without image captions).
"""

# ---------------------------------------------------------------------------
# Where the data lives
# ---------------------------------------------------------------------------
# On Google Colab these were folders inside Google Drive. Update the two paths
# below to wherever the MRedditSum files sit on your machine.
RAW_DATA_DIR = "data/raw"               # holds train.json (used for the clustering demo)
PREPROCESSED_DIR = "data/preprocessed"  # holds the train / val / test .txt files

# ---------------------------------------------------------------------------
# Pick your experiment
# ---------------------------------------------------------------------------
# Which model to fine-tune. Options: "t5", "bart", "longt5".
MODEL_KEY = "t5"

# Add the image caption to the input text? True or False.
# True  -> the "with image" run
# False -> the text only run
USE_IMAGE = True

# The three models we tried. Each has its HuggingFace name and the float
# precision that worked best for it.
MODELS = {
    "t5":     {"checkpoint": "t5-base",                     "precision": "fp16"},
    "bart":   {"checkpoint": "facebook/bart-base",          "precision": "fp16"},
    # LongT5 is unstable in fp16 on A100 GPUs, so we use bf16 for it.
    "longt5": {"checkpoint": "google/long-t5-tglobal-base", "precision": "bf16"},
}

# ---------------------------------------------------------------------------
# Training settings (same as the notebooks)
# ---------------------------------------------------------------------------
LEARNING_RATE = 3e-5
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
WEIGHT_DECAY = 0.01
NUM_EPOCHS = 20
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128

# ---------------------------------------------------------------------------
# Clustering settings (from the paper)
# ---------------------------------------------------------------------------
EMBEDDER_NAME = "all-distilroberta-v1"
CLUSTER_DISTANCE_THRESHOLD = 0.5


def data_files():
    """
    Return the right train / val / test file names for the current USE_IMAGE choice.

    The image runs use the caption versions of the files, and the special
    "best caption" version for the test split. The text only runs use the
    plain versions.
    """
    if USE_IMAGE:
        return {
            "train": ("train_processed_imgcap_src.txt",    "train_processed_imgcap_tgt.txt"),
            "val":   ("val_processed_imgcap_src.txt",      "val_processed_imgcap_tgt.txt"),
            "test":  ("test_processed_bestimgcap_src.txt", "test_processed_bestimgcap_tgt.txt"),
        }
    return {
        "train": ("train_processed_src.txt", "train_processed_tgt.txt"),
        "val":   ("val_processed_src.txt",   "val_processed_tgt.txt"),
        "test":  ("test_processed_src.txt",  "test_processed_tgt.txt"),
    }
