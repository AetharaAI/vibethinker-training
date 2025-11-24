#!/bin/bash
# VibeThinker Training - Simple Launcher
# Assumes setup.sh has been run

set -e

echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║  VibeThinker Training Launcher                                     ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo ""

# ============================================================================
# Load Environment
# ============================================================================

if [ ! -f ".env" ]; then
    echo "❌ .env file not found. Run setup.sh first."
    exit 1
fi

source .env

# Activate venv
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Run setup.sh first."
    exit 1
fi

source venv/bin/activate

# ============================================================================
# Pre-flight Checks
# ============================================================================

echo "🔍 Pre-flight checks..."

# Check GPU
if ! nvidia-smi &> /dev/null; then
    echo "❌ GPU not accessible"
    exit 1
fi

# Check model
if [ ! -d "$BASE_MODEL_PATH" ]; then
    echo "❌ Model not found at: $BASE_MODEL_PATH"
    echo "   Run setup.sh to download the model"
    exit 1
fi

# Check datasets
if [ ! -f "data/processed/training_data.jsonl" ]; then
    echo "⚠️  Processed datasets not found"
    echo "   Running dataset preparation..."
    python src/prepare_datasets.py
    
    if [ ! -f "data/processed/training_data.jsonl" ]; then
        echo "❌ Dataset preparation failed"
        exit 1
    fi
fi

echo "✅ All checks passed"

# ============================================================================
# Training Info
# ============================================================================

echo ""
echo "Training Configuration:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Model: $BASE_MODEL_NAME"
echo "  Output: $OUTPUT_DIR"
echo "  Epochs: $NUM_EPOCHS"
echo "  Batch size: $BATCH_SIZE (effective: $((BATCH_SIZE * GRAD_ACCUM_STEPS)))"
echo "  Learning rate: $LEARNING_RATE"
echo "  LoRA rank: $LORA_R"
echo "  Max sequence length: $MAX_SEQ_LENGTH"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

DATASET_SIZE=$(wc -l < data/processed/training_data.jsonl)
VAL_SIZE=$(wc -l < data/processed/validation_data.jsonl)
STEPS_PER_EPOCH=$((DATASET_SIZE / (BATCH_SIZE * GRAD_ACCUM_STEPS)))
TOTAL_STEPS=$((STEPS_PER_EPOCH * NUM_EPOCHS))

echo "Dataset Info:"
echo "  Training samples: $DATASET_SIZE"
echo "  Validation samples: $VAL_SIZE"
echo "  Steps per epoch: ~$STEPS_PER_EPOCH"
echo "  Total training steps: ~$TOTAL_STEPS"
echo "  Checkpoints saved every: $SAVE_STEPS steps"
echo ""

ESTIMATED_TIME=$((TOTAL_STEPS * 3 / 60))  # ~3 seconds per step
echo "Estimated time: ~$ESTIMATED_TIME minutes"
echo ""

# ============================================================================
# Launch Training
# ============================================================================

echo "⚠️  IMPORTANT REMINDERS:"
echo ""
echo "  Monitor in another terminal:"
echo "    tensorboard --logdir $TENSORBOARD_DIR"
echo ""
echo "  Watch for:"
echo "    ✅ Loss decreasing steadily"
echo "    ✅ Eval loss tracking train loss"
echo "    ✅ Reasoning checks passing"
echo ""
echo "  Stop if you see:"
echo "    ❌ Loss increases or plateaus"
echo "    ❌ Eval loss diverges"
echo "    ❌ Nonsense outputs"
echo ""
echo "  Emergency rollback:"
echo "    python src/checkpoint_manager.py"
echo ""

read -p "Ready to start training? [y/N] " -n 1 -r
echo
echo

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Training cancelled."
    exit 0
fi

echo "🚀 Starting training..."
echo ""

# Start training
python src/train_vibethinker.py

# ============================================================================
# Post-Training
# ============================================================================

if [ -d "$OUTPUT_DIR/final" ]; then
    echo ""
    echo "╔════════════════════════════════════════════════════════════════════╗"
    echo "║  ✅ TRAINING COMPLETE                                              ║"
    echo "╚════════════════════════════════════════════════════════════════════╝"
    echo ""
    echo "Model saved to: $OUTPUT_DIR/final"
    echo ""
    
    read -p "Run validation tests now? [Y/n] " -n 1 -r
    echo
    
    if [[ ! $REPLY =~ ^[Nn]$ ]]; then
        echo ""
        echo "🧪 Running validation tests..."
        python src/test_model.py
        
        echo ""
        echo "Test results saved to: test_results.json"
        echo ""
        
        read -p "Deploy to vLLM? [y/N] " -n 1 -r
        echo
        
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            echo ""
            python src/deploy_vllm.py --mode dev
        fi
    fi
else
    echo ""
    echo "❌ Training did not produce final model"
    echo "Check logs: $TENSORBOARD_DIR"
    echo "Use checkpoint manager to recover: python src/checkpoint_manager.py"
    exit 1
fi

echo ""
echo "Next steps:"
echo "  • View logs: tensorboard --logdir $TENSORBOARD_DIR"
echo "  • Test model: python src/test_model.py"
echo "  • Deploy: python src/deploy_vllm.py --mode dev"
echo "  • Rollback: python src/checkpoint_manager.py"
echo ""