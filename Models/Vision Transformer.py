"""
Project:
FinChaPS: Synthetic Financial Chart Pattern Generation for Transfer Learning and Real-World Recognition
Description:
Training and testing of a VisionTransformer-based classifier for candlestick pattern recognition.

The model uses ImageNet pretrained weights.
The pretrained feature extraction backbone is frozen, while the final classification layer is trained for nine candlestick pattern classes.

Pipeline:
1. Load training and validation datasets.
2. Train the classification layer of Vision Transformer.
3. Save checkpoints and training logs.
4. Test the trained model on the test dataset.

Classes:
Single,
Inverse Single,
Double Top,
Inverse Double Top,
Triple Top,
Inverse Triple Top,
Head and Shoulder,
Inverse Head and Shoulder,
Other

Year:
2026
"""
import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from transformers import ViTForImageClassification, AutoImageProcessor


# ============================================================
# Model Training with Validation Monitoring
# ============================================================
# Dataset directories for training, validation, and testing.
# Replace these paths with local dataset locations.
train_path = "path/to/train_dataset"
validation_path = "path/to/validation_dataset"
test_path = "path/to/test_dataset"
# Path to the trained model weights
model_path = "path/to/models/VisionTransformer/VisionTransformer_epoch_10.pth"
# Save model checkpoint and epoch-specific model weights.
MODEL_SAVE_PATH = "path/to/models/VisionTransformer"
# Directory for saving training logs
log_dir = "path/to/logs/VisionTransformer"
# Directory for saving the latest training checkpoint
checkpoint_path = "path/to/checkpoints/VisionTransformer_checkpoint.pth"


# Set random seeds to ensure reproducible experiments
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)


IMG_HEIGHT, IMG_WIDTH = 56, 56
BATCH_SIZE = 8
EPOCHS = 10
NUM_CLASSES = 9
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image preprocessing:
# Resize images to 56x56, convert to tensors, and normalize using ImageNet statistics.
image_processor = AutoImageProcessor.from_pretrained(
    'google/vit-base-patch16-224',
    use_fast=True
)

transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize(mean=image_processor.image_mean, std=image_processor.image_std)
])

# Datasets
train_dataset = datasets.ImageFolder(
    root=train_path,
    transform=transform
)

validation_dataset = datasets.ImageFolder(
    root=validation_path,
    transform=transform
)

print('Number of training images:', len(train_dataset))
print('Number of validation images:', len(validation_dataset))

# DataLoaders
train_load = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

validation_load = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

# Initialize ImageNet pretrained Vision Transformer backbone.
# All feature extraction layers are frozen and only the classification layer is trained.
base_model = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224'
)

base_model.classifier = torch.nn.Linear(base_model.classifier.in_features, NUM_CLASSES)
base_model = base_model.to(DEVICE)

# Freeze all layers except classifier
for param in base_model.parameters():
    param.requires_grad = False
for param in base_model.classifier.parameters():
    param.requires_grad = True

total_params = sum(p.numel() for p in base_model.parameters())
trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
non_trainable_params = total_params - trainable_params

print('Total Parameters:', total_params)
print('Trainable Parameters:', trainable_params)
print('Non-trainable Parameters:', non_trainable_params)
print()

criterion = nn.CrossEntropyLoss()

# Adam optimizer updates only the trainable classification layer since the pretrained feature extraction layers are frozen.
optimizer = optim.Adam(
    base_model.classifier.parameters(),
    lr=0.001
)

# Initialize logs and start_epoch
train_accuracy_log, train_loss_log, validation_accuracy_log, validation_loss_log = [], [], [], []
start_epoch = 0

total_previous_training_time = 0

# Resume training from a previous checkpoint if available.
if os.path.exists(checkpoint_path):
    print("Loading checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    base_model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    train_accuracy_log = checkpoint['train_accuracy_log']
    train_loss_log = checkpoint['train_loss_log']
    validation_accuracy_log = checkpoint['validation_accuracy_log']
    validation_loss_log = checkpoint['validation_loss_log']

    if 'training_time' in checkpoint:
        total_previous_training_time = checkpoint['training_time']

    print(f"Resuming training from epoch {start_epoch}")

start_training_time = time.time()

# Training loop with validation evaluation after each epoch.
for epoch in range(start_epoch, EPOCHS):

    base_model.train()

    train_correct_predict = 0
    train_loss_sum = 0
    train_total_predict = 0

    for images, labels in tqdm(train_load, desc=f"Epoch {epoch+1}/{EPOCHS} - Training"):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = base_model(
            images,
            interpolate_pos_encoding=True
            ).logits
        
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        train_total_predict += labels.size(0)
        train_correct_predict += (predicted == labels).sum().item()

    train_accuracy = train_correct_predict / train_total_predict
    train_loss = train_loss_sum / train_total_predict

    base_model.eval()

    validation_correct_predict = 0
    validation_loss_sum = 0
    validation_total_predict = 0

    with torch.no_grad():
        for images, labels in tqdm(validation_load, desc=f"Epoch {epoch+1}/{EPOCHS} - Validation"):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = base_model(
            images,
            interpolate_pos_encoding=True
            ).logits

            loss = criterion(outputs, labels)
            validation_loss_sum += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            validation_total_predict += labels.size(0)
            validation_correct_predict += (predicted == labels).sum().item()

    validation_accuracy = validation_correct_predict / validation_total_predict
    validation_loss = validation_loss_sum / validation_total_predict

    train_accuracy_log.append(train_accuracy)
    validation_accuracy_log.append(validation_accuracy)
    train_loss_log.append(train_loss)
    validation_loss_log.append(validation_loss)

    print(f"Epoch [{epoch+1}/{EPOCHS}], Train Accuracy: {train_accuracy:.4f}, Train Loss: {train_loss:.4f}, Validation Accuracy: {validation_accuracy:.4f}, Val Loss: {validation_loss:.4f}")

    current_training_time = total_previous_training_time + (time.time() - start_training_time)
    print(f"Training Time so far: {current_training_time:.2f} seconds")

    # Save checkpoint containing model state, optimizer state, and training logs.
    torch.save({
        'epoch': epoch,
        'model_state_dict': base_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_accuracy_log': train_accuracy_log,
        'train_loss_log': train_loss_log,
        'validation_accuracy_log': validation_accuracy_log,
        'validation_loss_log': validation_loss_log,
        'training_time': current_training_time
    }, checkpoint_path)

    torch.save(
        base_model.state_dict(),
        f'{MODEL_SAVE_PATH}/VisionTransformer_epoch_{epoch + 1}.pth'
    )


    print(f"Model saved after epoch {epoch+1}.")
    # Save training and validation metrics for plotting and analysis.
    log_df = pd.DataFrame({
        "train_loss": train_loss_log,
        "train_accuracy": train_accuracy_log,
        "validation_loss": validation_loss_log,
        "validation_accuracy": validation_accuracy_log
    })

    prefix = 'VisionTransformer_training_log_ep'
    existing_logs = [f for f in os.listdir(log_dir) if f.startswith(prefix) and f.endswith('.csv')]

    existing_epochs = []
    for filename in existing_logs:
        try:
            num = int(filename.replace(prefix, '').replace('.csv', ''))
            existing_epochs.append(num)
        except ValueError:
            pass

    next_epoch_num = max(existing_epochs, default=0) + 1

    log_filename = f"{prefix}{next_epoch_num}.csv"
    log_df.to_csv(os.path.join(log_dir, log_filename), index=False)

    print(f"Log saved to {log_filename}")
    print()

end_training_time = time.time()
training_time = total_previous_training_time + (end_training_time - start_training_time)


print('Training Time:', training_time, 'seconds')


# ============================================================
# Model Evaluation on the Test Dataset
# ============================================================


# Image preprocessing:
# Resize images to 56x56, convert to tensors, and normalize using ImageNet statistics.
image_processor = AutoImageProcessor.from_pretrained(
    'google/vit-base-patch16-224',
    use_fast=True
)

# Image preprocessing:
# Resize images to 56×56, convert to tensors, and normalize using ImageNet statistics.
transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize(mean=image_processor.image_mean, std=image_processor.image_std)
])

# Test Dataset
test_dataset = datasets.ImageFolder(
    root=test_path,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print('Number of testing images:', len(test_dataset))
print()

test_model = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224',
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)
# Load trained Vision Transformer weights
test_model.load_state_dict(torch.load(model_path, map_location=DEVICE))
test_model = test_model.to(DEVICE)
test_model.eval()

all_predicts = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = test_model(
            images,
            interpolate_pos_encoding=True
            ).logits
        _, preds = torch.max(outputs, 1)

        all_predicts.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Compute final testing metrics on the test dataset:
# accuracy, confusion matrix, and class-wise precision, recall, and F1-score.
test_accuracy = accuracy_score(all_labels, all_predicts)
cm = confusion_matrix(all_labels, all_predicts)
report = classification_report(all_labels, all_predicts, target_names=test_dataset.classes)

print('Test Accuracy:', test_accuracy)
print('\nConfusion Matrix:\n', cm)
print('\nClassification Report:\n', report)


# ============================================================
# Prediction Time Measurement
# ============================================================


import torch
import time

image, label = test_dataset[0]
image = image.unsqueeze(0).to(DEVICE)  # Batch size = 1

with torch.inference_mode():
    for _ in range(5):
        _ = test_model(
            image,
            interpolate_pos_encoding=True
            )

if DEVICE.type == "cuda":
    torch.cuda.synchronize(DEVICE)

num_runs = 100
start_time = time.perf_counter()

with torch.inference_mode():
    for _ in range(num_runs):
        output = test_model(
            image,
            interpolate_pos_encoding=True
            )

if DEVICE.type == "cuda":
    torch.cuda.synchronize(DEVICE)

end_time = time.perf_counter()

prediction_time = (end_time - start_time) / num_runs

print("Average Prediction Time per Image:",
      prediction_time, "seconds")
print("Average Prediction Time per Image:",
      prediction_time * 1000, "milliseconds")
