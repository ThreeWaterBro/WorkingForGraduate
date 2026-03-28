#!/bin/bash
# ============================================================
# SplitFM Conda Environment Setup Script
# Target: Python 3.10 + CUDA 13.0 (system) + PyTorch (latest)
# ============================================================

set -e

ENV_NAME="SplitFM"

echo "============================================================"
echo "Setting up SplitFM conda environment: ${ENV_NAME}"
echo "============================================================"

# Step 1: Create conda environment with Python 3.10
echo "[1/5] Creating conda environment with Python 3.10..."
conda create -n ${ENV_NAME} python=3.10 -y

# Step 2: Activate environment
echo "[2/5] Activating environment..."
eval "$(conda shell.bash hook)"
conda activate ${ENV_NAME}

# Step 3: Install PyTorch (using system CUDA 13.0)
echo "[3/5] Installing PyTorch..."
pip install torch

# Step 4: Install all dependencies from requirements.txt
echo "[4/5] Installing pip dependencies..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pip install -r "${SCRIPT_DIR}/requirements.txt"

# Step 5: Download NLTK data for evaluation metrics
echo "[5/5] Downloading NLTK data..."
python -c "
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)
print('NLTK data downloaded.')
"

# Verify installation
echo ""
echo "============================================================"
echo "Verifying installation..."
echo "============================================================"
python -c "
import torch
import transformers
import loralib
import peft
import numpy
import pandas
import nltk
import tqdm

print(f'Python:       {__import__(\"sys\").version}')
print(f'PyTorch:      {torch.__version__}')
print(f'CUDA:         {torch.version.cuda}')
print(f'cuDNN:        {torch.backends.cudnn.version()}')
print(f'GPU:          {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')
print(f'Transformers: {transformers.__version__}')
print(f'LoRA:         {loralib.__version__}')
print(f'PEFT:         {peft.__version__}')
print(f'NumPy:        {numpy.__version__}')
print(f'Pandas:       {pandas.__version__}')
print(f'NLTK:         {nltk.__version__}')
print()
print('All dependencies installed successfully!')
"

echo ""
echo "============================================================"
echo "Setup complete! Activate with:"
echo "  conda activate ${ENV_NAME}"
echo "============================================================"
