"""Central configuration for the DB-BHCN reproduction + CAHI addition.

All hyperparameters live here so every module (dataset, model, loss, training,
inference, evaluation) reads from a single source of truth. Import this module
and reference the UPPER_CASE module-level constants directly, e.g.::

    import config
    print(config.BATCH_SIZE)

Paths are kept relative to the project root and are always joined with
``os.path.join`` downstream so the code runs unchanged on Windows.
"""

import os

# ----------------------------------------------------------------------------
# Model / tokenizer
# ----------------------------------------------------------------------------
MODEL_NAME = 'distilbert-base-uncased'   # HuggingFace encoder backbone

# ----------------------------------------------------------------------------
# Training hyperparameters
# ----------------------------------------------------------------------------
BATCH_SIZE = 8           # small batch to fit a 4GB RTX 3050
MAX_LEN = 64             # max token length for product names (short text)
EPOCHS = 8
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1       # fraction of total steps used for linear warmup

# ----------------------------------------------------------------------------
# Loss weighting (paper Section 3.2, equations 3-6)
# ----------------------------------------------------------------------------
LAMBDA_L = 1.0           # weight on the local (per-level NLL) loss
LAMBDA_H = 0.7           # weight on the hierarchical (parent-child) loss
GAMMA_L = 1.0            # spread of the per-level local-loss scaling ramp

# ----------------------------------------------------------------------------
# Architecture
# ----------------------------------------------------------------------------
DROPOUT = 0.1
HIDDEN_ACT = 'relu'      # activation used to produce the hidden A1 vector

# ----------------------------------------------------------------------------
# Reproducibility / hardware
# ----------------------------------------------------------------------------
SEED = 42
DEVICE = 'cuda'          # train.py falls back to 'cpu' if CUDA is unavailable

# ----------------------------------------------------------------------------
# CAHI — Confidence-Aware Hierarchical Inference (our addition)
# ----------------------------------------------------------------------------
TAU_LEVEL1 = 0.6         # abstention threshold for level 1
TAU_LEVEL2 = 0.6         # abstention threshold for level 2
TAU_SWEEP = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # thresholds for the sweep

# ----------------------------------------------------------------------------
# Paths (relative to the project root; joined with os.path.join everywhere)
# ----------------------------------------------------------------------------
DATA_DIR = 'data/walmart/'
OUTPUT_DIR = 'outputs/'

# Derived output artifact paths (kept here so every module agrees on names).
BEST_MODEL_PATH = os.path.join(OUTPUT_DIR, 'best_model.pt')
LABEL_MAP_PATH = os.path.join(OUTPUT_DIR, 'label_mappings.json')
TRAINING_LOG_PATH = os.path.join(OUTPUT_DIR, 'training_log.csv')
THRESHOLD_SWEEP_PATH = os.path.join(OUTPUT_DIR, 'threshold_sweep.csv')
TEST_PREDICTIONS_PATH = os.path.join(OUTPUT_DIR, 'test_predictions.csv')
FINAL_RESULTS_PATH = os.path.join(OUTPUT_DIR, 'final_results.csv')
