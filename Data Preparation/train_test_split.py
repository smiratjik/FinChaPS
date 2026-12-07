"""
Project:
FinChaPS: Synthetic Financial Chart Pattern Generation for Transfer Learning and Real-World Recognition
Description:
1. Randomly shuffling all available images.
2. Splitting all images into
   80% training and
   20% testing subsets.

Year:
2026
"""

import os
import shutil
import random

# Path to the original candlestick image dataset
ORIGINAL_CANDLESTICK_PATH = "path/to/original_dataset"
# Path where the generated train/test dataset will be saved
SPLIT_CANDLESTICK_PATH = "path/to/output_dataset"

train_split_path = os.path.join(SPLIT_CANDLESTICK_PATH,'Train')
test_split_path = os.path.join(SPLIT_CANDLESTICK_PATH,'Test')

# Name of the candlestick pattern class to be processed.
# This variable should be updated for each execution to split the corresponding class.
# Available classes:
# Single, Inverse Single, Double Top, Inverse Double Top, Triple Top, Inverse Triple Top, Head and Shoulder, Inverse Head and Shoulder, and Other

class_name = 'Single'

class_path = os.path.join(
    ORIGINAL_CANDLESTICK_PATH,
    class_name
)

# Create corresponding class folders inside train and test directories
os.makedirs(
    os.path.join(train_split_path,class_name),
    exist_ok = True
)
os.makedirs(
    os.path.join(test_split_path,class_name),
    exist_ok = True
)

images = []
for i in os.listdir(class_path):
  if i.endswith('.jpg') or i.endswith('.png'):
    images.append(i)

images = sorted(images)
# Shuffle images with a fixed seed to ensure reproducible splitting
random.seed(42)
random.shuffle(images)

# Split images into training (80%) and testing (20%) subsets
total = len(images)
split_inx = int(total * 0.8)
train_images = images[:split_inx]
test_images = images[split_inx:]

print(f"Total train images for {class_name}: {len(train_images)}")
print(f"Total test images for {class_name}: {len(test_images)}")

# Copy training images to the training directory
for name in train_images:
  source_file = os.path.join(class_path, name)

  destination_file = os.path.join(
      train_split_path,
      class_name,
      name
  )
  # Copy the image only if it does not already exist
  if not os.path.exists(destination_file):
    try:
      shutil.copyfile(source_file, destination_file)
    except Exception as e:
      print(f"Error copying {name}: {e}")

# Copy testing images to the testing directory
for name in test_images:
  source_file = os.path.join(class_path, name)

  destination_file = os.path.join(
      test_split_path,
      class_name,
      name
  )
  # Copy the image only if it does not already exist
  if not os.path.exists(destination_file):
    try:
      shutil.copyfile(source_file, destination_file)
    except Exception as e:
      print(f"Error copying {name}: {e}")

print(f"Images of class {class_name} have been successfully split into train and test.")