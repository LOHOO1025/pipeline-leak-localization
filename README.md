<<<<<<< HEAD
# Hybrid Temporal-Spatial Deep Learning for Pipeline Leak Localization

**Based on LSTM-Transformer and SK-ResNet18**

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-red.svg)](https://pytorch.org)
[![Keras](https://img.shields.io/badge/Keras-2.3+-orange.svg)](https://keras.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

This repository provides the core model implementations and data processing pipeline for a hybrid deep learning approach to **water supply pipeline leak localization**. The method combines:

- **LSTM-Transformer**: Temporal feature extraction from DMA flow time series, with dynamic residual thresholds for coarse anomaly zone identification.
- **SK-ResNet18**: Spatial visual feature extraction from in-pipe images using Selective Kernel attention for fine-grained leak point classification.

> **Key Result**: SK-ResNet18 achieves **91.08% accuracy** — a ~5.4% improvement over baseline ResNet18. The LSTM-Transformer achieves **RMSE 3.4746, R² 0.9216** on real residential community data.

## Repository Structure

```
├── README.md
├── requirements.txt
├── models/
│   ├── __init__.py
│   ├── sk_resnet.py              # SK-ResNet18/34 model architecture
│   ├── attention_modules.py      # CA, ECA, CBAM, SK attention blocks
│   └── lstm_transformer.py       # LSTM time series prediction model
└── data_processing/
    ├── __init__.py
    ├── anomaly_detection.py      # Isolation Forest outlier detection
    ├── missing_value_fill.py     # Time series missing value imputation
    ├── split_csv.py              # Large CSV file segmentation
    └── rename_images.py          # Batch image file renaming
```

## Models

### 1. SK-ResNet (Selective Kernel ResNet)

Selective Kernel Convolution dynamically selects receptive field sizes via channel-wise attention, enhancing the model's ability to capture multi-scale spatial features in pipeline defect images.

**Key components** (`models/sk_resnet.py`):

| Component | Description |
|-----------|-------------|
| `SKConv` | Multi-branch convolution with learnable kernel selection (CVPR 2019) |
| `SKBasicBlock` | ResNet BasicBlock variant with SKConv replacing the second conv layer |
| `replace_resnet_blocks()` | Utility to upgrade any ResNet's BasicBlocks to SKBasicBlocks |
| `sk_resnet18()` / `sk_resnet34()` | Ready-to-use SK-ResNet builders |

**Usage:**

```python
from models.sk_resnet import sk_resnet18

model = sk_resnet18(num_classes=2, pretrained=True, M=2, r=16)
```

### 2. Attention Modules

Plug-and-play attention blocks for CNN enhancement (`models/attention_modules.py`):

| Module | Paper | Description |
|--------|-------|-------------|
| `CoordAtt` | CA (CVPR 2021) | Coordinate attention encoding spatial-direction dependencies |
| `ECA` | ECA (CVPR 2020) | Efficient channel attention via fast 1D convolution |
| `CBAM` | CBAM (ECCV 2018) | Sequential channel + spatial attention |
| `SKAttention` | SKNet (CVPR 2019) | Standalone selective kernel attention |

**Usage:**

```python
from models.attention_modules import insert_attention_to_resnet
import torchvision

model = torchvision.models.resnet18(pretrained=True)
model = insert_attention_to_resnet(model, 'CBAM')
```

### 3. LSTM-Transformer Model

Configurable LSTM architecture for time series flow prediction (`models/lstm_transformer.py`). The model architecture is defined via JSON configuration, supporting stacked LSTM, Dense, and Dropout layers. Prediction residuals are used with dynamic thresholds for anomaly detection.

**Key components:**

| Component | Description |
|-----------|-------------|
| `Model` | Configurable LSTM with build/train/predict methods |
| `DataLoader` | Sliding-window data preparation with percentage-change normalization |
| `Timer` | Simple elapsed-time measurement utility |

**Usage:**

```python
import json
from models.lstm_transformer import Model, DataLoader

configs = json.load(open('config.json', 'r'))
data = DataLoader('data/flow.csv', split=0.8, cols=['flow'])

model = Model()
model.build_model(configs)

x, y = data.get_train_data(seq_len=30, normalise=True)
model.train(x, y, epochs=50, batch_size=32, save_dir='./saved_models')

predictions = model.predict_point_by_point(x_test)
```

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| AlexNet | 83.62% | — | — | — |
| GoogLeNet | 85.17% | — | — | — |
| MobileNetV3 | 86.33% | — | — | — |
| EfficientNet | 87.45% | — | — | — |
| ResNet18 (baseline) | 86.41% | — | — | — |
| **SK-ResNet18** | **91.08%** | — | — | — |

| Time Series Model | RMSE | R² |
|-------------------|------|-----|
| GRU | 4.8213 | 0.8524 |
| ANN | 5.1032 | 0.8347 |
| RNN | 4.9567 | 0.8432 |
| LSTM | 3.8512 | 0.9035 |
| **LSTM-Transformer** | **3.4746** | **0.9216** |

## Data Processing Tools

### Anomaly Detection (`data_processing/anomaly_detection.py`)

Uses **Isolation Forest** to detect anomalous flow values in time series data:

```python
from data_processing.anomaly_detection import detect_anomalies, plot_anomalies

df, anomalies = detect_anomalies('flow_data.xlsx', contamination=0.005)
plot_anomalies(df, anomalies)
```

### Missing Value Imputation (`data_processing/missing_value_fill.py`)

Generates a complete regular-interval time index and fills gaps using forward-fill, backward-fill, and linear interpolation:

```python
from data_processing.missing_value_fill import fill_missing_values

df = fill_missing_values('flow_data.xlsx', freq='5T')
```

### CSV Splitter (`data_processing/split_csv.py`)

Splits large CSV files into manageable chunks:

```python
from data_processing.split_csv import split_csv

split_csv('large_dataset.csv', chunk_size=500000)
```

### Image Renamer (`data_processing/rename_images.py`)

Batch renames images using natural sort order:

```python
from data_processing.rename_images import rename_images

rename_images('path/to/image/folder')
```

## Installation

```bash
pip install -r requirements.txt
```

## Citation

If you use this code in your research, please consider citing our work.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Contact

For questions or collaboration, please open an issue on this repository.
=======
# pipeline-leak-localization
A hybrid temporal-spatial deep learning framework for residential water supply pipeline leak localization, integrating LSTM-Transformer for flow anomaly detection and SK-ResNet18 for in-pipe image defect classification.
>>>>>>> 4fe931fc087d2743dba8e43168c092ef9cc02ef0
