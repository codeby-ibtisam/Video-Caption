# Code/config.py

import os

# ===== PATHS =====
class Config:
 DATA_DIR = "data"
 TRAIN_DIR = f"{DATA_DIR}/train"
 ANNOTATION_FILE = f"{DATA_DIR}/annotations.txt"

 VAL_DIR = os.path.join(DATA_DIR, "validation")
 TEST_DIR = os.path.join(DATA_DIR, "testing")
 
 OUTPUT_DIR = "outputs"
 CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
 LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
 RESULT_DIR = os.path.join(OUTPUT_DIR, "results")

# ===== TRAINING PARAMS =====
 BATCH_SIZE = 16
 NUM_WORKERS = 4
 LR = 1e-4
 EPOCHS = 20
 DEVICE = "cuda"   # "cpu" if you don’t have GPU

# ===== MODEL PARAMS =====
 EMBED_SIZE = 256
 HIDDEN_SIZE = 512
 NUM_LAYERS = 1
 VOCAB_THRESHOLD = 5  # min word frequency to keep in vocab
