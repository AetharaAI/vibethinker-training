#!/bin/bash
# VibeThinker-1.5B Training Deployment Script
# AetherPro Technologies LLC
# Target: OVHcloud L40S-180 (NVIDIA L40S GPU)

set -e  # Exit on error

echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║  VibeThinker-1.5B Fine-Tuning Setup                                ║"
echo "║  AetherPro Technologies LLC                                        ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo ""

# ============================================================================
# System Check
# ============================================================================

echo "🔍 Checking system requirements..."

# Check CUDA
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ nvidia-smi not found. CUDA required!"
    exit 1
fi

echo "✅ CUDA available"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found"
    exit 1
fi

echo "✅ Python $(python3 --version)"

# ============================================================================
# Virtual Environment Setup
# ============================================================================

echo ""
echo "🐍 Setting up Python environment..."

if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✅ Virtual environment created"
else
    echo "✅ Virtual environment exists"
fi

source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# ============================================================================
# Install Dependencies
# ============================================================================

echo ""
echo "📦 Installing dependencies..."

pip install -r requirements.txt

echo "✅ Dependencies installed"

# ============================================================================
# Download VibeThinker Model
# ============================================================================

echo ""
echo "📥 Setting up VibeThinker-1.5B..."

MODEL_DIR="./models/VibeThinker-1.5B"

if [ ! -d "$MODEL_DIR" ]; then
    echo "Downloading VibeThinker-1.5B from Hugging Face..."
    mkdir -p ./models
    
    # Install huggingface-cli if not present
    pip install -U "huggingface_hub[cli]"
    
    # Download model (update with actual model repo)
    huggingface-cli download VibeThinker/VibeThinker-1.5B \
        --local-dir "$MODEL_DIR" \
        --local-dir-use-symlinks False
    
    echo "✅ Model downloaded to $MODEL_DIR"
else
    echo "✅ Model already present at $MODEL_DIR"
fi

# ============================================================================
# Prepare Datasets
# ============================================================================

echo ""
echo "📚 Preparing training datasets..."

python3 prepare_datasets.py

if [ ! -f "./datasets/training_data.jsonl" ]; then
    echo "❌ Dataset preparation failed"
    exit 1
fi

echo "✅ Datasets prepared"

# ============================================================================
# Training Configuration
# ============================================================================

echo ""
echo "⚙️  Configuring training..."

# Update config with actual model path
sed -i "s|path/to/VibeThinker-1.5B|$MODEL_DIR|g" train_vibethinker.py

echo "✅ Configuration updated"

# ============================================================================
# Launch Training
# ============================================================================

echo ""
echo "════════════════════════════════════════════════════════════════════"
echo "🚀 READY TO TRAIN"
echo "════════════════════════════════════════════════════════════════════"
echo ""
echo "Training configuration:"
echo "  Model: VibeThinker-1.5B"
echo "  Strategy: QLoRA (4-bit)"
echo "  LoRA rank: 8"
echo "  Batch size: 1 (effective: 32 with gradient accumulation)"
echo "  Epochs: 1 (with continuous evaluation)"
echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo ""
echo "⚠️  CRITICAL REMINDERS:"
echo "  1. Watch tensorboard for loss curves"
echo "  2. Stop if reasoning quality degrades"
echo "  3. Model will auto-evaluate every 50 steps"
echo "  4. Checkpoints saved every 50 steps"
echo ""
echo "Starting training in 5 seconds..."
echo "Press Ctrl+C to abort"
sleep 5

# Launch training
python3 train_vibethinker.py

# ============================================================================
# Post-Training
# ============================================================================

echo ""
echo "════════════════════════════════════════════════════════════════════"
echo "✅ TRAINING COMPLETE"
echo "════════════════════════════════════════════════════════════════════"
echo ""
echo "Next steps:"
echo ""
echo "1. Test the fine-tuned model:"
echo "   python3 test_model.py"
echo ""
echo "2. Deploy with vLLM:"
echo "   python3 deploy_vllm.py"
echo ""
echo "3. Merge LoRA weights (optional):"
echo "   python3 merge_lora.py"
echo ""
echo "Model location: ./vibethinker-cory-method/final/"
echo ""
