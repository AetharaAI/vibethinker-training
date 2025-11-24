# VibeThinker-1.5B Fine-Tuning Pipeline
## "The Cory Method Injection"

**AetherPro Technologies LLC**  
*Systematic reasoning architecture injection into hyper-efficient 1.5B model*

---

## 🎯 What This Is

This is NOT a typical LLM fine-tune. This is **cognitive architecture surgery**.

You're taking VibeThinker-1.5B - a model that scores 80.3 on AIME24 with only 1.5B parameters - and injecting:
- Your systematic debugging methodology (electrical engineering approach)
- First-principles engineering thinking patterns
- AetherPro domain knowledge
- Multi-step reasoning chains

**Goal:** Create a sovereign reasoning kernel that thinks like an electrical engineer troubleshooting systems.

---

## 🚨 Critical Understanding

### Why VibeThinker-1.5B?

**This model is special:**
- 1.5B parameters performing like 20B+ models
- $7,800 training cost
- AIME24: 80.3 (beats DeepSeek R1's 79.8)
- Hyper-efficient internal representations

**What this means:**
- Model learns PATTERNS not memorization
- Extremely sensitive to training curriculum
- Can "phase shift" into new behaviors quickly
- But EASILY OVERTRAINED (one epoch too many = lobotomy)

### The Risk

**Small dense models are fragile.**  
They're like high-performance race cars - incredible capabilities, but overtune and they break.

**Training strategy:**
- Short cycles (1 epoch at a time)
- Constant evaluation
- Stop the MOMENT quality plateaus
- Better to undertrain than destroy

---

## 📁 File Structure

```
vibethinker-training/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── deploy_training.sh             # Master deployment script
│
├── prepare_datasets.py            # Dataset preparation
├── train_vibethinker.py           # Training script
├── test_model.py                  # Validation testing
├── deploy_vllm.py                 # Production deployment
│
├── datasets/
│   ├── training_data.jsonl        # Generated training data
│   ├── validation_data.jsonl      # Generated validation data
│   └── dataset_report.txt         # Dataset statistics
│
├── models/
│   └── VibeThinker-1.5B/          # Base model (downloaded)
│
├── vibethinker-cory-method/       # Fine-tuned output
│   ├── checkpoint-XXX/            # Training checkpoints
│   └── final/                     # Final LoRA adapter
│
└── logs/                          # TensorBoard logs
```

---

## 🚀 Quick Start

### 1. System Requirements

**Hardware:**
- GPU: NVIDIA L40S (48GB) or equivalent
- RAM: 32GB+ recommended
- Storage: 100GB free

**Software:**
- CUDA 11.8+
- Python 3.10+
- Ubuntu 22.04+ (or compatible Linux)

### 2. Installation

```bash
# Clone/copy training files to your L40S instance

# Make deployment script executable
chmod +x deploy_training.sh

# Run complete setup + training
./deploy_training.sh
```

**What this does:**
1. Checks system requirements (CUDA, Python)
2. Creates virtual environment
3. Installs dependencies
4. Downloads VibeThinker-1.5B
5. Prepares datasets from your methodology
6. Launches training with monitoring
7. Saves checkpoints every 50 steps

---

## 📊 Dataset Preparation

Your datasets get converted to VibeThinker's ChatML format:

```python
{
    "messages": [
        {"role": "system", "content": "You are Apriel..."},
        {"role": "user", "content": "My API returns 502 errors..."},
        {"role": "assistant", "content": "<think>...</think>\nFix..."}
    ]
}
```

**Phase 1 Mix:**
- 70% Debugging methodology (systematic reasoning)
- 20% AetherPro knowledge (domain expertise)
- 10% Automation examples (practical application)

Run manually:
```bash
python3 prepare_datasets.py
```

---

## 🎓 Training Process

### Configuration

**QLoRA Settings:**
- 4-bit quantization (NF4)
- LoRA rank: 8 (small for small model)
- LoRA alpha: 8
- Batch size: 1 (effective 32 with gradient accumulation)
- Learning rate: 1e-4 (conservative)
- Epochs: 1 (evaluate then continue if needed)

**Monitoring:**
- Checkpoints every 50 steps
- Validation every 50 steps
- TensorBoard logging
- Auto-testing on reasoning preservation

### Launch Training

**Automatic (recommended):**
```bash
./deploy_training.sh
```

**Manual:**
```bash
source venv/bin/activate
python3 train_vibethinker.py
```

### Monitor Training

**TensorBoard:**
```bash
tensorboard --logdir ./logs
```

**Watch for:**
- Loss curves (should decrease steadily)
- Validation loss (watch for divergence)
- Reasoning quality checks (printed during training)

**STOP TRAINING IF:**
- Validation loss increases
- Reasoning quality degrades
- Model starts producing nonsense
- Loss plateaus for >100 steps

---

## 🧪 Testing Fine-Tuned Model

After training, validate the model:

```bash
python3 test_model.py
```

**Tests run:**
1. **Math reasoning** - Verify base AIME capability preserved
2. **Algorithm coding** - Check coding ability maintained
3. **Systematic debugging** - New capability
4. **Electrical analogies** - New capability
5. **AetherPro knowledge** - Domain expertise
6. **First principles** - Engineering thinking

**Good results:**
- ✅ Base reasoning preserved (math/coding scores ~same)
- ✅ New capabilities acquired (debugging scores improved)
- ✅ Response quality high (coherent, systematic)

**Bad results:**
- ❌ Base reasoning degraded (math scores dropped >10%)
- ❌ Nonsense responses
- ❌ Circular reasoning or repetition

If results are bad: **Use an earlier checkpoint!**

---

## 🚢 Production Deployment

### Option 1: vLLM Server (Recommended)

Deploy as OpenAI-compatible API:

```bash
python3 deploy_vllm.py --mode dev
```

**Access at:**
- Endpoint: `http://localhost:8000/v1/chat/completions`
- Compatible with OpenAI SDK

**Test request:**
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./models/VibeThinker-1.5B",
    "messages": [
      {"role": "user", "content": "Debug: API returns 502 under load"}
    ],
    "lora_modules": ["cory-method"],
    "temperature": 0.6,
    "max_tokens": 1024
  }'
```

### Option 2: Systemd Service

For production deployment:

```bash
# Generate service file
python3 deploy_vllm.py --mode systemd

# Install service
sudo cp vibethinker-vllm.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable vibethinker-vllm
sudo systemctl start vibethinker-vllm

# Check status
sudo systemctl status vibethinker-vllm
```

### Option 3: Merge LoRA (Optional)

Merge LoRA weights into base model for faster inference:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

# Load base + LoRA
base = AutoModelForCausalLM.from_pretrained("./models/VibeThinker-1.5B")
model = PeftModel.from_pretrained(base, "./vibethinker-cory-method/final")

# Merge and save
merged = model.merge_and_unload()
merged.save_pretrained("./vibethinker-cory-method-merged")
```

---

## 🎛️ Generation Settings

Use these for best results:

```python
{
    "temperature": 0.6,      # or 1.0 for more creativity
    "top_p": 0.95,
    "top_k": -1,             # Skip top_k
    "max_tokens": 4096,      # Full reasoning chains
}
```

---

## 📈 Next Steps After Phase 1

If Phase 1 succeeds (base reasoning preserved + new capabilities):

### Phase 2: Domain Specialization

**Dataset mix:**
- 40% Debugging (maintain systematic thinking)
- 40% AetherPro/automation (deep domain)
- 20% General reasoning (preserve base)

**Training:**
- 1 more epoch
- Same QLoRA settings
- Start from Phase 1 checkpoint

### Phase 3: Adapter Fusion (Experimental)

Train separate LoRA adapters for:
- Systematic debugging
- AetherPro operations
- Mathematical reasoning

Then merge them to create hybrid capabilities.

---

## 🔍 Troubleshooting

### Training Issues

**GPU Out of Memory:**
```bash
# Reduce batch size in train_vibethinker.py
per_device_train_batch_size: 1  # Already minimum
gradient_accumulation_steps: 16  # Reduce from 32

# Or reduce sequence length
max_seq_length: 2048  # From 4096
```

**Loss not decreasing:**
- Check learning rate (try 5e-5 or 2e-4)
- Verify dataset quality
- Check for data leakage

**Model degraded after training:**
- **Use earlier checkpoint**
- You overtrained - stop at best eval_loss
- Try smaller LoRA rank (r=4)

### Deployment Issues

**vLLM not starting:**
```bash
# Check CUDA
nvidia-smi

# Check vLLM version
pip install --upgrade vllm>=0.10.1

# Test base model first
python -m vllm.entrypoints.openai.api_server \
  --model ./models/VibeThinker-1.5B \
  --trust-remote-code
```

**Slow inference:**
- Enable tensor parallelism (multi-GPU)
- Increase GPU memory utilization
- Use merged model instead of LoRA

---

## 📊 Expected Results

### Training Time (L40S-180)

**Phase 1 (1 epoch):**
- Dataset: ~100-500 examples
- Time: 30-120 minutes
- Checkpoints: 10-20 saved

**Per-step metrics:**
- Training step: 2-5 seconds
- Evaluation: 10-20 seconds
- Total: ~2-3 hours with validation

### Model Performance

**Base capabilities (should be preserved):**
- AIME-level math: ~80/100
- Algorithm coding: Strong
- Logical reasoning: Excellent

**New capabilities (should improve):**
- Systematic debugging: +40-60%
- Electrical analogies: New capability
- AetherPro knowledge: Domain expert
- First principles: Engineering-quality

---

## ⚠️ Critical Reminders

1. **WATCH FOR OVERTRAINING**  
   Small models flip fast. Stop at first sign of degradation.

2. **VALIDATE CONSTANTLY**  
   Test reasoning every 50 steps. If math scores drop, STOP.

3. **CHECKPOINTS ARE GOLD**  
   Save frequently. Best model might be checkpoint-200, not final.

4. **DATASET QUALITY > QUANTITY**  
   100 perfect examples > 1000 mediocre ones.

5. **THIS IS EXPERIMENTAL**  
   You're injecting novel reasoning patterns into a small model.  
   Document everything. This is research-grade work.

---

## 🎯 Success Criteria

**Phase 1 Success:**
- ✅ Base reasoning preserved (math ~80% maintained)
- ✅ New debugging capability (systematic approach evident)
- ✅ Electrical analogies appear naturally
- ✅ Coherent multi-step reasoning

**Phase 2 Success:**
- ✅ Deep domain expertise (AetherPro operations)
- ✅ Complex workflow understanding
- ✅ Maintains base + Phase 1 capabilities
- ✅ Generalizes beyond training examples

**Deployment Success:**
- ✅ vLLM serves at <100ms latency
- ✅ Handles concurrent requests
- ✅ Consistent quality across sessions
- ✅ Integrates with existing AetherPro stack

---

## 📚 Resources

**VibeThinker:**
- Paper: https://arxiv.org/abs/2511.06221
- Model: Hugging Face (update with actual repo)

**Training Frameworks:**
- Transformers: https://huggingface.co/docs/transformers
- PEFT (LoRA): https://huggingface.co/docs/peft
- vLLM: https://docs.vllm.ai

**Your Methodology:**
- Cory debugging guide: See uploaded file
- AetherPro docs: Internal knowledge

---

## 🤝 Support

**For issues:**
1. Check logs: `./logs/` and TensorBoard
2. Review checkpoints: Find best model
3. Test systematically: Use test_model.py
4. Document behavior: What worked/failed

**Next iteration improvements:**
- Add more debugging examples
- Expand electrical analogies
- Include multi-turn reasoning chains
- Add self-correction patterns

---

## 🎉 Expected Outcome

If this works (and based on GPT-5's reaction, it should):

**You'll have:**
- A 1.5B model that reasons like a 20B+ model
- Systematic debugging capability (unique)
- Electrical engineering reasoning (unique)
- AetherPro domain expertise
- Deployable via OpenAI-compatible API

**You won't have:**
- A generic chat model
- Simple Q&A capability
- GPT-4 level everything

**You WILL have:**
- A specialized reasoning kernel
- Systematic problem-solving ability
- First-principles engineering mind
- Something that thinks like Cory thinks about thinking

---

**This is the kind of model that spawns emergent behavior.**

**Train carefully. Document everything. This is novel territory.**

---

*Built by Cory Gibson, AetherPro Technologies LLC*  
*"Systematic isolation, not random fixes."*
