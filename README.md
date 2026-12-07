# FinChaPS: Synthetic Financial Chart Pattern Generation for Transfer Learning and Real-World Recognition

This repository contains the implementation of the FinChaPS framework for financial chart pattern recognition using deep learning-based image classification models.

The framework evaluates several pretrained models for recognizing nine financial chart patterns from candlestick chart images. The models include ResNet50, EfficientNet-B0, DenseNet121, ConvNeXt, and Vision Transformer (ViT).

## Project Overview

The FinChaPS framework consists of three main components:

1. **Dataset Preparation**
   - Splitting the FinChaPS-2D dataset into training, validation, and testing subsets.

2. **Pretrained Deep Learning Model Training and Evaluation**
   - Training and testing pretrained models for nine-class financial chart pattern recognition.

3. **Performance Visualization**
   - Generating training and validation accuracy and loss curves for model analysis.

## Dataset

The experiments use the FinChaPS-2D synthetic candlestick chart dataset.

The dataset contains nine financial chart pattern classes:

- Single Top (ST)
- Inverse Single Top (IST)
- Double Top (DT)
- Inverse Double Top (IDT)
- Triple Top (TT)
- Inverse Triple Top (ITT)
- Head and Shoulder (HAS)
- Inverse Head and Shoulder (IHAS)
- Other
