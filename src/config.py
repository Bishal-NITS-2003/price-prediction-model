import os

# Base paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")

# Image directories
TRAIN_IMG_DIR = os.path.join(DATASET_PATH, "train_images")
TEST_IMG_DIR = os.path.join(DATASET_PATH, "test_images")

# Embedding cache files
TRAIN_EMB_PATH = os.path.join(DATASET_PATH, "train_embeddings.npy")
TEST_EMB_PATH = os.path.join(DATASET_PATH, "test_embeddings.npy")
Y_TRAIN_PATH = os.path.join(DATASET_PATH, "y_train.npy")

# Model file
MODEL_PATH = os.path.join(BASE_DIR, "xgb_price_model_nn_enhanced.pth")

# CLIP Model
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Training settings
VALIDATION_SPLIT = 0.2

SEED = 42