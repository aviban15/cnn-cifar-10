# CNN Model for CIFAR-10 Classification

A lightweight CNN model using PyTorch for CIFAR-10 dataset classification. The model achieves over 85% test accuracy with ~156K parameters using depthwise separable convolutions and data augmentation techniques.

## 🚀 Key Features

- **Lightweight Architecture**: 155,946 trainable parameters
- **High Accuracy**: Achieves 85.85% test accuracy on CIFAR-10
- **MobileNet-Inspired**: Uses depthwise separable and dilated convolutions for efficiency
- **Advanced Augmentation**: Albumentations-based data augmentation pipeline
- **Cross-Platform**: Supports CUDA, Apple Silicon (MPS), and CPU
- **High Receptive Field**: Final receptive field of 79 pixels

## 📊 Model Performance

- **Test Accuracy**: 85.85% (best epoch)
- **Parameters**: 155,946 (all trainable)
- **Model Size**: ~0.59 MB
- **Training Time**: 80 epochs
- **Final Receptive Field**: 79 pixels

## 🏗️ Model Architecture

The model follows a MobileNet-inspired architecture with 4 main convolution blocks using depthwise separable convolutions instead of standard convolutions for efficiency.

### Architecture Overview

```
Input (3×32×32) → Stem → ConvBlock1 → ConvBlock2 → ConvBlock3 → ConvBlock4 → GAP → FC → Output (10)
```

### Detailed Layer Structure

#### 1. Input Stem Block
```
Conv2d(3→16, k=3, p=1) → BatchNorm → ReLU
Output: 32×32×16, RF: 3
```

#### 2. Convolution Block 1 (Depthwise Separable + Stride)
```
DWSeparableConv(16→32, stride=1) → DWSeparableConv(32→64, stride=2)
Output: 16×16×64, RF: 7, Jump: 2
```

#### 3. Convolution Block 2 (Depthwise Separable + Stride)
```
DWSeparableConv(64→64, stride=1) → DWSeparableConv(64→128, stride=2)
Output: 8×8×128, RF: 15, Jump: 4
```

#### 4. Convolution Block 3 (Depthwise Separable + Dilation)
```
DWSeparableConv(128→128, stride=1) → DWSeparableConv(128→192, stride=1, dilation=2)
Output: 8×8×192, RF: 39, Jump: 4
```

#### 5. Convolution Block 4 (Depthwise Separable + Stride)
```
DWSeparableConv(192→192, stride=1) → DWSeparableConv(192→256, stride=2)
Output: 4×4×256, RF: 55, Jump: 8
```

#### 6. Output Block
```
AdaptiveAvgPool2d(1×1) → Flatten → Dropout(0.1) → Linear(256→10)
Output: 10 classes, Final RF: 79
```

### Depthwise Separable Convolution

Each `DWSeparableConv` block consists of:
1. **Depthwise Convolution**: 3×3 conv with groups=input_channels
2. **BatchNorm + ReLU**
3. **Pointwise Convolution**: 1×1 conv for channel mixing
4. **BatchNorm + ReLU**

This design reduces parameters by ~8-9x compared to standard convolutions while maintaining similar performance.

### Key Design Choices

- **No Max Pooling**: Uses strided convolutions for downsampling
- **Dilated Convolution**: Applied in Block 3 to increase receptive field without spatial reduction
- **Global Average Pooling**: Reduces parameters compared to fully connected layers
- **Batch Normalization**: Applied after every convolution for stable training
- **Dropout**: 10% dropout before final classification layer

## 📈 Model Summary

```
================================================================
Total params: 155,946
Trainable params: 155,946
Non-trainable params: 0
================================================================
Input size (MB): 0.01
Forward/backward pass size (MB): 5.51
Params size (MB): 0.59
Estimated Total Size (MB): 6.12
================================================================
```

## 🔄 Data Augmentation

The model uses **Albumentations** library for advanced data augmentation:

### Training Augmentations
- **Horizontal Flip**: 50% probability
- **Shift-Scale-Rotate**: 
  - Shift: ±6.25% 
  - Scale: ±10%
  - Rotate: ±15°
  - Probability: 50%
- **CoarseDropout (Cutout)**:
  - 1 hole of 16×16 pixels
  - Filled with dataset mean values
  - Probability: 50%
- **Normalization**: 
  - Mean: (0.4914, 0.4822, 0.4465)
  - Std: (0.2470, 0.2435, 0.2616)

### Test Augmentations
- **Normalization only** (same as training)

## 🏋️ Training Configuration

### Optimizer & Scheduler
- **Optimizer**: SGD with momentum=0.9, weight_decay=1e-4
- **Initial Learning Rate**: 0.01
- **Scheduler**: CosineAnnealingLR (T_max=80, eta_min=1e-5)
- **Epochs**: 80
- **Batch Size**: 128

### Hardware Support
- **CUDA**: Full support with pin_memory optimization
- **Apple Silicon (MPS)**: Native support for M1/M2 chips
- **CPU**: Fallback support
- **Multi-processing**: 4 worker threads for data loading

## 📊 Training Results

### Training Progress
- **Epoch 0**: 42.44% → **Epoch 79**: 85.57%
- **Best Test Accuracy**: 85.85% (Epoch 77)
- **Training Accuracy**: 85.53% (final epoch)
- **Convergence**: Smooth learning curve with cosine annealing

### Learning Curve Highlights
- **Early Learning**: Rapid improvement in first 20 epochs (42% → 78%)
- **Mid Training**: Steady progress with regularization effects (78% → 83%)
- **Fine-tuning**: Final optimization phase (83% → 85.8%)

### Loss Progression
- **Initial Loss**: 1.6525 → **Final Loss**: 0.4357
- **Best Test Loss**: 0.4321 (Epoch 77)

## 🚀 Usage

### Requirements
```bash
uv sync
```
OR
```bash
uv add torch torchvision torchsummary
uv add albumentations
uv add tqdm numpy
```

### Training
```python
from train import prepare_data, train_model
from models.model import Net

# Prepare data
train_loader, test_loader = prepare_data(batch_size=128, num_workers=4)

# Initialize model
model = Net()

# Train
train_model(model=model, train_loader=train_loader, test_loader=test_loader, epochs=80)
```

### Model Architecture
```python
from models.model import Net
from torchsummary import summary

model = Net()
summary(model, input_size=(3, 32, 32))
```

## 📁 Project Structure

```
cnn-cifar-10/
├── models/
│   ├── model.py              # Model architecture
│   └── __pycache__/
├── data/
│   └── cifar-10-batches-py/  # CIFAR-10 dataset
├── docs/
│   └── model-summary.md      # Detailed model summary
├── logs/
│   └── model.log             # Training logs
├── train.py                  # Training script
├── pyproject.toml            # Project configuration
├── uv.lock                   # Dependency lock file
└── README.md                 # This file
```

## 🔬 Technical Highlights

### Receptive Field Analysis
- **Progressive Growth**: 3 → 7 → 15 → 39 → 55 → 79
- **Strategic Dilation**: Used in Block 3 to increase RF without spatial reduction
- **Final RF**: 79 pixels covers the entire 32×32 input with significant overlap

### Efficiency Optimizations
- **Parameter Reduction**: Depthwise separable convs reduce params by ~8-9x
- **Memory Efficiency**: Global Average Pooling instead of large FC layers
- **Compute Optimization**: Mixed precision ready, MPS acceleration

### Regularization Techniques
- **Batch Normalization**: After every convolution
- **Dropout**: 10% before classifier
- **Weight Decay**: L2 regularization (1e-4)
- **Data Augmentation**: Comprehensive augmentation pipeline

## 🎯 Key Achievements

1. ✅ **Under 200K Parameters**: 155,946 parameters (22% under limit)
2. ✅ **85%+ Accuracy**: 85.85% test accuracy achieved
3. ✅ **No Max Pooling**: Uses strided convolutions only
4. ✅ **High Receptive Field**: 79 > 44 pixel requirement
5. ✅ **Depthwise Separable**: Efficient convolution throughout
6. ✅ **Dilated Convolution**: Strategic use in Block 3
7. ✅ **Advanced Augmentation**: Albumentations pipeline
8. ✅ **Cross-Platform**: CUDA, MPS, and CPU support