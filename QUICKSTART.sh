#!/bin/bash
# VibeThinker-1.5B - Ultimate Quick Start
# For when you just want to GO

set -e

echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║                                                                    ║"
echo "║  VibeThinker-1.5B Fine-Tuning                                      ║"
echo "║  'The Cory Method Injection'                                       ║"
echo "║                                                                    ║"
echo "║  AetherPro Technologies LLC                                        ║"
echo "║                                                                    ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo ""
echo "This script will:"
echo "  1. Verify your system"
echo "  2. Set up environment"
echo "  3. Download model"
echo "  4. Prepare datasets"
echo "  5. Train model"
echo "  6. Test results"
echo "  7. Deploy API"
echo ""
echo "Expected time: 2-3 hours"
echo "Expected cost: \$6-15 on L40S"
echo ""
read -p "Ready to begin? [y/N] " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Cancelled."
    exit 1
fi

# Quick system check
echo ""
echo "1/7: System Check..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ CUDA not available. GPU required!"
    exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "✅ GPU: $GPU_NAME ($GPU_MEM MB)"

if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
echo "✅ Python: $PYTHON_VERSION"

DISK_FREE=$(df -BG . | tail -1 | awk '{print $4}' | sed 's/G//')
if [ "$DISK_FREE" -lt 100 ]; then
    echo "⚠️  Warning: Low disk space ($DISK_FREE GB available)"
    read -p "Continue anyway? [y/N] " -n 1 -r
    echo
    [[ ! $REPLY =~ ^[Yy]$ ]] && exit 1
fi
echo "✅ Disk: ${DISK_FREE}GB available"

# Environment setup
echo ""
echo "2/7: Environment Setup..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate
pip install --upgrade pip --quiet

echo "Installing dependencies..."
pip install -r requirements.txt --quiet

echo "✅ Environment ready"

# Model download
echo ""
echo "3/7: Model Download..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

MODEL_DIR="./models/VibeThinker-1.5B"

if [ -d "$MODEL_DIR" ]; then
    echo "✅ Model already downloaded"
else
    echo "Downloading VibeThinker-1.5B..."
    echo "⚠️  This may take 5-10 minutes"
    
    mkdir -p ./models
    pip install -U "huggingface_hub[cli]" --quiet
    
    # Update with actual model repo when available
    echo "⚠️  Note: Update model repo in deploy_training.sh"
    echo "For now, please manually download VibeThinker-1.5B to ./models/"
    
    if [ ! -d "$MODEL_DIR" ]; then
        echo "❌ Model not found. Please download manually."
        echo "Expected location: $MODEL_DIR"
        exit 1
    fi
fi

# Dataset preparation
echo ""
echo "4/7: Dataset Preparation..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python3 prepare_datasets.py

if [ ! -f "./datasets/training_data.jsonl" ]; then
    echo "❌ Dataset preparation failed"
    exit 1
fi

echo "✅ Datasets ready"

# Update training script with model path
sed -i "s|path/to/VibeThinker-1.5B|$MODEL_DIR|g" train_vibethinker.py

# Training
echo ""
echo "5/7: Training..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "⚠️  IMPORTANT: Watch for these during training:"
echo ""
echo "  ✅ GOOD SIGNS:"
echo "    - Loss decreasing steadily"
echo "    - Eval loss tracking train loss"
echo "    - Reasoning checks passing"
echo "    - Math problems solved correctly"
echo ""
echo "  ❌ BAD SIGNS (STOP TRAINING):"
echo "    - Loss increases or plateaus"
echo "    - Eval loss diverges"
echo "    - Reasoning outputs become nonsense"
echo "    - Math problems fail"
echo ""
echo "  If you see bad signs:"
echo "    1. Press Ctrl+C to stop"
echo "    2. Run: python3 checkpoint_manager.py"
echo "    3. Rollback to best checkpoint"
echo ""
echo "Monitor in another terminal:"
echo "  tensorboard --logdir ./logs"
echo "  (then open http://localhost:6006)"
echo ""
read -p "Ready to start training? [y/N] " -n 1 -r
echo

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Training cancelled. You can run it manually:"
    echo "  python3 train_vibethinker.py"
    exit 0
fi

echo ""
echo "Starting training..."
echo "This will take 30-120 minutes"
echo ""

python3 train_vibethinker.py

# Testing
echo ""
echo "6/7: Testing..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ ! -d "./vibethinker-cory-method/final" ]; then
    echo "❌ Training did not produce final model"
    echo "Check logs and use checkpoint_manager.py to rollback"
    exit 1
fi

echo "Running validation tests..."
python3 test_model.py

echo ""
echo "Review test results:"
cat test_results.json | python3 -m json.tool | head -50

echo ""
read -p "Do test results look good? [y/N] " -n 1 -r
echo

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "Tests failed. Options:"
    echo "  1. Rollback: python3 checkpoint_manager.py"
    echo "  2. Check logs: cat test_results.json"
    echo "  3. Review training: tensorboard --logdir ./logs"
    exit 1
fi

# Deployment
echo ""
echo "7/7: Deployment..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

echo ""
echo "Choose deployment mode:"
echo "  1) Development (interactive, this terminal)"
echo "  2) Production (systemd service)"
echo "  3) Skip deployment (deploy later)"
echo ""
read -p "Choice [1-3]: " -n 1 -r
echo

case $REPLY in
    1)
        echo ""
        echo "Starting vLLM server..."
        echo "Press Ctrl+C to stop"
        echo ""
        python3 deploy_vllm.py --mode dev
        ;;
    2)
        echo ""
        echo "Generating systemd service..."
        python3 deploy_vllm.py --mode systemd
        echo ""
        echo "Service file created: vibethinker-vllm.service"
        echo ""
        echo "Install with:"
        echo "  sudo cp vibethinker-vllm.service /etc/systemd/system/"
        echo "  sudo systemctl daemon-reload"
        echo "  sudo systemctl enable vibethinker-vllm"
        echo "  sudo systemctl start vibethinker-vllm"
        ;;
    3)
        echo ""
        echo "Deployment skipped. Deploy later with:"
        echo "  python3 deploy_vllm.py --mode dev"
        ;;
    *)
        echo "Invalid choice. Deploy later with:"
        echo "  python3 deploy_vllm.py --mode dev"
        ;;
esac

# Success
echo ""
echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║                                                                    ║"
echo "║  ✅ DEPLOYMENT COMPLETE                                            ║"
echo "║                                                                    ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo ""
echo "Your fine-tuned VibeThinker model is ready!"
echo ""
echo "Model location: ./vibethinker-cory-method/final/"
echo "Test results: ./test_results.json"
echo "Logs: ./logs/"
echo ""
echo "Next steps:"
echo "  • Deploy API: python3 deploy_vllm.py --mode dev"
echo "  • Test endpoint: curl http://localhost:8000/health"
echo "  • View logs: tensorboard --logdir ./logs"
echo "  • If issues: python3 checkpoint_manager.py"
echo ""
echo "Documentation:"
echo "  • README.md - Complete guide"
echo "  • DEPLOYMENT_CHECKLIST.md - Step-by-step"
echo "  • EXECUTIVE_SUMMARY.md - Overview"
echo ""
echo "Congratulations! 🎉"
echo ""
