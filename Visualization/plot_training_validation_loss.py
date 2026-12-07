"""
Project:
FinChaPS: Synthetic Financial Chart Pattern Generation for Transfer Learning and Real-World Recognition

Description:
Visualize training and validation loss plots from training log files.

The script loads recorded training metrics from a selected model,
identifies the epoch with the lowest validation loss, and plots training and validation loss values across epochs.

Supported models:
- ResNet50
- EfficientNet-B0
- DenseNet121
- ConvNeXt
- Vision Transformer

Year:
2026
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# for all evaluated models (ResNet50, EfficientNet-B0, DenseNet121, ConvNeXt, and Vision Transformer) by changing the log file path.
# Path to training log file
log_path = "../logs/ResNet50/ResNet50_training_log_ep10.csv"
log_df = pd.read_csv(log_path)
epochs = range(1, len(log_df)+1)

best_epoch = np.argmin(log_df['validation_loss']) + 1
best_loss = log_df['validation_loss'][best_epoch-1]

plt.figure(figsize=(10,8))

plt.plot(epochs, log_df['train_loss'], color='red', linewidth=2.5, label='Training Loss')
plt.plot(epochs, log_df['validation_loss'], color='green', linewidth=2.0, label='Validation Loss')
plt.scatter(best_epoch, best_loss, color='blue', s=120, zorder=5, label=f'best epoch= {best_epoch}')

plt.title('Training and Validation Loss', fontsize=16)
plt.xlabel('Epoch', fontsize=14)
plt.ylabel('Loss', fontsize=14)
plt.legend(fontsize=12, loc='upper right')
plt.grid(True, linestyle='--', alpha=0.6)

plt.ylim(0, 1)
plt.yticks(np.arange(0, 1.1, 0.1))

plt.xticks(np.arange(1, len(log_df)+1, 1))
plt.show()
