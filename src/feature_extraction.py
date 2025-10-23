# ==========================================
# CLIP Feature Extraction (Optimized + Threaded)
# ==========================================

import os
import random
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import torch
from concurrent.futures import ThreadPoolExecutor
from transformers import CLIPProcessor, CLIPModel
from config import *

# -------------------------
# Configuration & Reproducibility
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
if device == "cuda":
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = True  # optimize convs for current GPU

# -------------------------
# Threaded Image Loader
# -------------------------
def load_image_safe(path):
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None

def load_images_threaded(paths, max_workers=8):
    """Load multiple images in parallel"""
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        imgs = list(ex.map(load_image_safe, paths))
    return [img for img in imgs if img is not None]

# -------------------------
# Feature Extraction Function
# -------------------------
def extract_features(df, img_dir, model, processor, batch_size=64):
    """
    Returns:
        X (np.ndarray): Combined (text + image) embeddings
        kept_indices (list): Original DataFrame indices for the rows in X
    """
    model.eval()
    model.to(device)
    if device == "cuda":
        model.half()

    items = []
    for idx, row in df.iterrows():
        img_path = os.path.join(img_dir, Path(row["image_link"]).name)
        if os.path.exists(img_path):
            items.append((idx, row["catalog_content"], img_path))

    text_embs, img_embs, kept_idxs = [], [], []

    for i in tqdm(range(0, len(items), batch_size), desc="🔹 CLIP Batches"):
        batch = items[i : i + batch_size]
        paths = [p for idx, text, p in batch]
        images = load_images_threaded(paths, max_workers=8)
        if not images:
            continue

        # Align texts & indices to successfully loaded images
        texts = [text for (idx, text, p), img in zip(batch, images)]
        batch_idxs = [idx for (idx, text, p), img in zip(batch, images)]

        # Preprocess
        inputs = processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Extract embeddings
        with torch.no_grad():
            if device == "cuda":
                with torch.amp.autocast("cuda"):
                    t_emb = model.get_text_features(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"]
                    )
                    i_emb = model.get_image_features(
                        pixel_values=inputs["pixel_values"]
                    )
            else:
                t_emb = model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"]
                )
                i_emb = model.get_image_features(
                    pixel_values=inputs["pixel_values"]
                )

        # Normalize embeddings
        t_emb = t_emb / t_emb.norm(p=2, dim=-1, keepdim=True)
        i_emb = i_emb / i_emb.norm(p=2, dim=-1, keepdim=True)

        # Move to CPU and convert to numpy
        text_embs.append(t_emb.cpu().float().numpy())
        img_embs.append(i_emb.cpu().float().numpy())
        kept_idxs.extend(batch_idxs)

    if len(text_embs) > 0:
        text_embs = np.vstack(text_embs)
        img_embs = np.vstack(img_embs)
        X = np.concatenate([text_embs, img_embs], axis=1)
    else:
        X = np.zeros((0, model.config.projection_dim * 2), dtype=np.float32)

    return X, kept_idxs

# -------------------------
# Main Execution
# -------------------------
def main():
    print("🚀 Loading CLIP model...")
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

    print("📘 Loading dataset...")
    train = pd.read_csv(os.path.join(DATASET_PATH, "train.csv"))
    test = pd.read_csv(os.path.join(DATASET_PATH, "test.csv"))

    train["catalog_content"] = train["catalog_content"].fillna("").str.lower().str.strip()
    test["catalog_content"] = test["catalog_content"].fillna("").str.lower().str.strip()

    # ---- TRAIN FEATURES ----
    if os.path.exists(TRAIN_EMB_PATH) and os.path.exists(Y_TRAIN_PATH):
        print("✅ Found existing training embeddings. Skipping extraction.")
        X_train = np.load(TRAIN_EMB_PATH)
        y_train = np.load(Y_TRAIN_PATH)
    else:
        print("🔍 Extracting training embeddings...")
        X_train, train_idxs = extract_features(train, TRAIN_IMG_DIR, clip_model, processor)
        y_train = train.loc[train_idxs, "price"].values
        np.save(TRAIN_EMB_PATH, X_train)
        np.save(Y_TRAIN_PATH, y_train)
        print(f"✅ Saved {len(train_idxs)} training embeddings to disk.")

    # ---- TEST FEATURES ----
    if os.path.exists(TEST_EMB_PATH):
        print("✅ Found existing test embeddings. Skipping extraction.")
        X_test = np.load(TEST_EMB_PATH)
    else:
        print("🔍 Extracting test embeddings...")
        X_test, test_idxs = extract_features(test, TEST_IMG_DIR, clip_model, processor)
        np.save(TEST_EMB_PATH, X_test)
        print(f"✅ Saved {len(test_idxs)} test embeddings to disk.")

    print("\n🎯 Summary:")
    print(f"  Train embeddings: {X_train.shape}")
    print(f"  Test embeddings : {X_test.shape}")
    print("✅ All embeddings ready for downstream training!")

# -------------------------
if __name__ == "__main__":
    main()
