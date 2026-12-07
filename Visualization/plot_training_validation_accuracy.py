"""
Project:
FinChaPS: Synthetic Financial Chart Pattern Generation for Transfer Learning and Real-World Recognition

Description:
Visualize training and validation accuracy plots from training log files.

The script loads the recorded training metrics of a selected model,
identifies the epoch with the highest validation accuracy, and plots both training and validation accuracy across epochs.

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
log_path = "path/to/training_log.csv"
log_df = pd.read_csv(log_path)
epochs = range(1, len(log_df)+1)

best_epoch = np.argmax(log_df['validation_accuracy']) + 1
best_acc = log_df['validation_accuracy'][best_epoch-1]

plt.figure(figsize=(10,8))

plt.plot(epochs, log_df['train_accuracy'], color='red', linewidth=2.5, label='Training Accuracy')
plt.plot(epochs, log_df['validation_accuracy'], color='green', linewidth=2.0, label='Validation Accuracy')
plt.scatter(best_epoch, best_acc, color='blue', s=120, zorder=5, label=f'best epoch= {best_epoch}')

plt.title('Training and Validation Accuracy', fontsize=16)
plt.xlabel('Epoch', fontsize=14)
plt.ylabel('Accuracy', fontsize=14)
plt.legend(fontsize=12, loc='lower right')
plt.grid(True, linestyle='--', alpha=0.6)

plt.ylim(0, 1)
plt.yticks(np.arange(0, 1.1, 0.1))
plt.xticks(np.arange(1, len(log_df)+1, 1))

plt.show()