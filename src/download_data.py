# src/download_data.py

import os
import multiprocessing
from utils import download_images


def main():
	# Import pandas inside main to avoid heavy imports during multiprocessing spawn
	import pandas as pd

	# Define paths
	DATASET_PATH = "dataset"
	TRAIN_IMG_DIR = os.path.join(DATASET_PATH, "train_images")
	TEST_IMG_DIR = os.path.join(DATASET_PATH, "test_images")

	# Create directories if they don't exist
	os.makedirs(TRAIN_IMG_DIR, exist_ok=True)
	os.makedirs(TEST_IMG_DIR, exist_ok=True)

	# Read datasets
	train = pd.read_csv(os.path.join(DATASET_PATH, "train.csv"))
	test = pd.read_csv(os.path.join(DATASET_PATH, "test.csv"))

	# Download train and test images
	print("⬇️ Downloading training images...")
	s1, f1 = download_images(train["image_link"], TRAIN_IMG_DIR)
	print(f"Training: {s1} succeeded, {f1} failed")

	print("\n⬇️ Downloading test images...")
	s2, f2 = download_images(test["image_link"], TEST_IMG_DIR)
	print(f"Test: {s2} succeeded, {f2} failed")

	print("\n✅ All downloads attempted")

	# Display dataset information
	print(f"\nTraining set size: {len(train)}")
	print(f"Test set size: {len(test)}")


if __name__ == '__main__':
	# Required on Windows for multiprocessing with spawn; harmless otherwise
	multiprocessing.freeze_support()
	main()
