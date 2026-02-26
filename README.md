# Beyond Single-Channel: Multichannel Signal Imaging for PPG-to-ECG Reconstruction with Vision Transformers

## Requirements

- **Python**: >= 3.10
- See `requirements.txt` for Python package dependencies
  
## Installation
Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Preprocessing
Preprocess raw physiological signals before training or evaluation:

```bash
python data_processing.py
```
### 2. PPG-to-ECG Reconstruction 
Train or evaluate the model on the processed data:

```bash
python ppg2ecg.py
```
