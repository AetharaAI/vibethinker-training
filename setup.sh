#!/bin/bash
# VibeThinker Training - Initial Setup
# Run this once after cloning the repo

set -e

echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║  VibeThinker Training - Initial Setup                              ║"
echo "║  AetherPro Technologies LLC                                        ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo ""

# ============================================================================
# Check Requirements
# ============================================================================

echo "🔍 Checking system requirements..."

# Check CUDA
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ nvidia-smi not found. CUDA required!"
    exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "✅ GPU: $GPU_NAME (${GPU_MEM}MB)"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
echo "✅ Python: $PYTHON_VERSION"

# Check disk space
DISK_FREE=$(df -BG . | tail -1 | awk '{print $4}' | sed 's/G//')
if [ "$DISK_FREE" -lt 100 ]; then
    echo "⚠️  Warning: Low disk space (${DISK_FREE}GB available)"
    echo "   Recommended: 100GB+"
fi
echo "✅ Disk: ${DISK_FREE}GB available"

# ============================================================================
# Create Directory Structure
# ============================================================================

echo ""
echo "📁 Creating directory structure..."

# Create directories
mkdir -p data/raw
mkdir -p data/processed
mkdir -p models
mkdir -p outputs/checkpoints
mkdir -p outputs/logs
mkdir -p outputs/final

echo "✅ Directories created"

# ============================================================================
# Environment Setup
# ============================================================================

echo ""
echo "🐍 Setting up Python environment..."

# Check if venv exists
if [ -d "venv" ]; then
    echo "⚠️  Virtual environment already exists"
    read -p "Recreate it? [y/N] " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf venv
        python3 -m venv venv
        echo "✅ Virtual environment recreated"
    fi
else
    python3 -m venv venv
    echo "✅ Virtual environment created"
fi

# Activate venv
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip --quiet

# Install dependencies
echo "Installing dependencies..."
echo "(This may take 5-10 minutes)"
pip install -r requirements.txt --quiet

echo "✅ Dependencies installed"

# ============================================================================
# Environment Configuration
# ============================================================================

echo ""
echo "⚙️  Environment configuration..."

if [ ! -f ".env" ]; then
    echo "Creating .env from template..."
    cp .env.example .env
    echo "✅ .env file created"
    echo ""
    echo "⚠️  IMPORTANT: Edit .env file with your settings:"
    echo "   - HF_TOKEN (Hugging Face token)"
    echo "   - VLLM_API_KEY (generate with: openssl rand -hex 32)"
    echo "   - Other configuration as needed"
    echo ""
    read -p "Press Enter to continue..."
else
    echo "✅ .env file already exists"
fi

# ============================================================================
# Download Model
# ============================================================================

echo ""
echo "📥 Model download..."

MODEL_DIR="./models/VibeThinker-1.5B"

if [ -d "$MODEL_DIR" ] && [ "$(ls -A $MODEL_DIR)" ]; then
    echo "✅ Model already downloaded at $MODEL_DIR"
else
    echo ""
    echo "VibeThinker-1.5B needs to be downloaded."
    echo "This will take ~5-10 minutes and use ~3GB disk space."
    echo ""
    read -p "Download now? [Y/n] " -n 1 -r
    echo
    
    if [[ ! $REPLY =~ ^[Nn]$ ]]; then
        # Load HF token from .env if exists
        if [ -f ".env" ]; then
            source .env
        fi
        
        # Check if HF_TOKEN is set
        if [ -z "$HF_TOKEN" ] || [ "$HF_TOKEN" = "your_huggingface_token_here" ]; then
            echo "⚠️  HF_TOKEN not set in .env"
            read -p "Enter your Hugging Face token: " HF_TOKEN
            echo "HF_TOKEN=$HF_TOKEN" >> .env
        fi
        
        echo "Downloading model..."
        pip install -U "huggingface_hub[cli]" --quiet
        
        # Download model
        huggingface-cli download VibeThinker/VibeThinker-1.5B \
            --local-dir "$MODEL_DIR" \
            --local-dir-use-symlinks False \
            --token "$HF_TOKEN"
        
        echo "✅ Model downloaded"
    else
        echo "⚠️  Model download skipped"
        echo "   Download later with: ./scripts/download_model.sh"
    fi
fi

# ============================================================================
# Dataset Setup
# ============================================================================

echo ""
echo "📚 Dataset setup..."

echo ""
echo "Your raw datasets should be placed in: data/raw/"
echo ""
echo "Expected files:"
echo "  - data/raw/Cory-style-debugging-personailty-guide.md"
echo "  - data/raw/automation-real-world-dataset.json"
echo "  - data/raw/aetherpro-knowledge.json (if available)"
echo ""

RAW_DATA_COUNT=$(find data/raw -type f 2>/dev/null | wc -l)

if [ "$RAW_DATA_COUNT" -gt 0 ]; then
    echo "✅ Found $RAW_DATA_COUNT files in data/raw/"
else
    echo "⚠️  No files found in data/raw/"
    echo "   Copy your datasets there before training"
fi

# ============================================================================
# Verify Setup
# ============================================================================

echo ""
echo "🧪 Verifying setup..."

# Test imports
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" && echo "✅ PyTorch + CUDA working" || echo "❌ PyTorch/CUDA issue"
python3 -c "import transformers; print('✅ Transformers', transformers.__version__)"
python3 -c "import peft; print('✅ PEFT', peft.__version__)"
python3 -c "from bitsandbytes import nn as bnb; print('✅ BitsAndBytes working')"

# ============================================================================
# Summary
# ============================================================================

echo ""
echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║  ✅ SETUP COMPLETE                                                 ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo ""
echo "Environment ready at: $(pwd)"
echo ""
echo "Next steps:"
echo ""
echo "1. Verify .env configuration:"
echo "   nano .env"
echo ""
echo "2. Copy your datasets to data/raw/"
echo ""
echo "3. Prepare datasets:"
echo "   source venv/bin/activate"
echo "   python src/prepare_datasets.py"
echo ""
echo "4. Start training:"
echo "   ./train.sh"
echo ""
echo "Or use the quick launcher:"
echo "   ./QUICKSTART.sh"
echo ""
echo "Documentation:"
echo "  - README.md - Complete guide"
echo "  - DEPLOYMENT_CHECKLIST.md - Quick reference"
echo "  - EXECUTIVE_SUMMARY.md - Project overview"
echo ""