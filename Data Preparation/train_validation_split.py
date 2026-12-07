"""
Project:
FinChaPS: Synthetic Financial Chart Pattern Generation for Transfer Learning and Real-World Recognition
Description:
Split the training dataset into
90% training
10% validation

Year:
2026
"""

import os
import shutil
import random
from tqdm import tqdm

# This dataset is used as the input for creating the validation subset.
TRAIN_BASE_PATH = "path/to/train_dataset"


# Output directory where the original training data is further split into training and validation subsets.
TRAINVAL_BASE_PATH = "path/to/train_validation_dataset"


train_output_path = os.path.join(TRAINVAL_BASE_PATH, 'Train')
val_output_path = os.path.join(TRAINVAL_BASE_PATH, 'Validation')

# Validation ratio (10%)
val_split = 0.1
# Random seed for reproducible dataset splitting
random_seed = 42

class_names = [d for d in os.listdir(TRAIN_BASE_PATH) if os.path.isdir(os.path.join(TRAIN_BASE_PATH, d))]

# Create train and validation output directories
os.makedirs(train_output_path, exist_ok=True)
os.makedirs(val_output_path, exist_ok=True)

random.seed(random_seed)

for class_name in tqdm(class_names, desc="Processing classes"):
    # Define input and output paths for each candlestick class
    class_input_path = os.path.join(TRAIN_BASE_PATH, class_name)
    class_train_output = os.path.join(train_output_path, class_name)
    class_val_output = os.path.join(val_output_path, class_name)

    os.makedirs(class_train_output, exist_ok=True)
    os.makedirs(class_val_output, exist_ok=True)

    files = [f for f in os.listdir(class_input_path) if f.lower().endswith('.jpg')]

    # Shuffle images with a fixed seed for reproducibility
    random.shuffle(files)

    # Calculate the number of validation images (10% of the class)
    val_count = int(len(files) * val_split)
    # Assign the first 10% of shuffled images to validation
    val_files = files[:val_count]
    # Assign the remaining 90% to training
    train_files = files[val_count:]

    # Copy validation images
    for f in val_files:
        shutil.copy(os.path.join(class_input_path, f), os.path.join(class_val_output, f))

    # Copy training images
    for f in train_files:
        shutil.copy(os.path.join(class_input_path, f), os.path.join(class_train_output, f))

print("Training dataset successfully split into 90% training and 10% validation subsets.")
