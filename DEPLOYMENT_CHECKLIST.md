# VibeThinker Fine-Tuning - Deployment Checklist
## Quick Reference for OVHcloud L40S-180

---

## 📋 Pre-Flight Checklist

### ✅ System Requirements
- [ ] OVHcloud L40S-180 GPU node provisioned
- [ ] CUDA 11.8+ installed (`nvidia-smi` works)
- [ ] Python 3.10+ available
- [ ] 100GB+ free disk space
- [ ] SSH access configured

### ✅ Files Uploaded
- [ ] All Python scripts in working directory
- [ ] requirements.txt present
- [ ] deploy_training.sh present
- [ ] README.md reviewed

### ✅ Data Ready
- [ ] Cory debugging methodology file
- [ ] Automation dataset file
- [ ] Any additional training data

---

## 🚀 Phase 1: Initial Training

### Step 1: Environment Setup (5 min)
```bash
# SSH into L40S instance
ssh user@your-l40s-instance

# Navigate to project directory
cd /path/to/vibethinker-training

# Run deployment script
./deploy_training.sh
```

**What happens:**
- Creates virtual environment
- Installs dependencies (~10 min)
- Downloads VibeThinker-1.5B (~5 min)
- Prepares datasets (2 min)
- Launches training

### Step 2: Monitor Training (30-120 min)

**Watch output for:**
```
🧠 REASONING VALIDATION CHECK
[MATH_REASONING]
Response: ... [should be coherent math]

[DEBUGGING_SYSTEMATIC]
Response: ... [should show step-by-step]
```

**TensorBoard (separate terminal):**
```bash
ssh -L 6006:localhost:6006 user@your-l40s-instance
tensorboard --logdir ./logs
# Open browser: http://localhost:6006
```

**Watch for:**
- ✅ Loss decreasing steadily
- ✅ Eval loss tracking train loss
- ✅ Reasoning checks passing

**STOP IF:**
- ❌ Loss increases
- ❌ Eval loss diverges from train loss
- ❌ Reasoning outputs become nonsense
- ❌ Math problems fail

### Step 3: Post-Training Validation (10 min)

```bash
# Test model quality
python3 test_model.py

# Review results
cat test_results.json
```

**Success criteria:**
- Math reasoning: >70% of base model
- Debugging capability: Shows systematic approach
- Coherent responses: No repetition/nonsense

---

## 🧪 If Training Goes Wrong

### Emergency Rollback

```bash
# Interactive checkpoint manager
python3 checkpoint_manager.py

# Or use CLI
python3 checkpoint_manager.py best
python3 checkpoint_manager.py rollback --step 200
```

### Common Issues

**Issue: GPU Out of Memory**
```python
# Edit train_vibethinker.py
per_device_train_batch_size: 1
gradient_accumulation_steps: 16  # Reduce from 32
max_seq_length: 2048  # Reduce from 4096
```

**Issue: Model Degraded**
```bash
# Rollback to earlier checkpoint
python3 checkpoint_manager.py
# Select option 1: Rollback to best

# Test rolled-back model
python3 test_model.py
```

**Issue: Training Stuck**
- Check GPU utilization: `nvidia-smi`
- Check logs: `tail -f ./logs/*`
- Kill and restart if needed

---

## 🚢 Phase 2: Production Deployment

### Option A: Quick Test (Development)

```bash
# Launch vLLM server
python3 deploy_vllm.py --mode dev

# Test in another terminal
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./models/VibeThinker-1.5B",
    "messages": [{"role": "user", "content": "Debug: API 502 errors"}],
    "lora_modules": ["cory-method"],
    "temperature": 0.6
  }'
```

### Option B: Production Service

```bash
# Generate systemd service
python3 deploy_vllm.py --mode systemd --api-key YOUR_KEY_HERE

# Install service
sudo cp vibethinker-vllm.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable vibethinker-vllm
sudo systemctl start vibethinker-vllm

# Verify running
sudo systemctl status vibethinker-vllm
curl http://localhost:8000/health
```

### Configure Nginx Reverse Proxy

```nginx
# /etc/nginx/sites-available/vibethinker-api

server {
    listen 443 ssl http2;
    server_name api.aetherpro.tech;
    
    ssl_certificate /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;
    
    location /v1/ {
        proxy_pass http://localhost:8000/v1/;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 300s;
        proxy_connect_timeout 75s;
    }
}
```

```bash
# Enable and reload
sudo ln -s /etc/nginx/sites-available/vibethinker-api /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

---

## 📊 Performance Benchmarks

### Expected Training Performance (L40S-180)

| Metric | Value |
|--------|-------|
| Steps per second | 0.3-0.5 |
| Time per epoch (500 samples) | 30-60 min |
| GPU utilization | 85-95% |
| Memory usage | 30-40GB |
| Checkpoint size | ~1.5GB each |

### Expected Inference Performance (vLLM)

| Metric | Value |
|--------|-------|
| Latency (first token) | 50-100ms |
| Throughput (tokens/sec) | 150-250 |
| Concurrent requests | 8-16 |
| Memory usage | 6-8GB |

---

## 🎯 Success Metrics

### Phase 1 Complete
- [x] Training finished without errors
- [x] Best eval loss < 0.5
- [x] Math reasoning preserved (>70%)
- [x] Debugging capability evident
- [x] Model deployed and accessible

### Production Ready
- [x] vLLM serving stably
- [x] Response quality consistent
- [x] Latency < 100ms (first token)
- [x] Handles 10+ concurrent requests
- [x] Monitoring configured

### Phase 2 Ready
- [x] Phase 1 metrics all green
- [x] Dataset expanded with more examples
- [x] Training infrastructure validated
- [x] Backup systems in place

---

## 🔧 Maintenance Commands

### Check Training Status
```bash
# View tensorboard
tensorboard --logdir ./logs

# Check GPU
watch -n 1 nvidia-smi

# View logs
tail -f ./logs/*.log
```

### Manage Checkpoints
```bash
# List all checkpoints
python3 checkpoint_manager.py list

# Rollback to best
python3 checkpoint_manager.py rollback

# Delete old checkpoints
python3 checkpoint_manager.py delete --step 150
```

### Monitor vLLM Service
```bash
# Status
sudo systemctl status vibethinker-vllm

# Logs
sudo journalctl -u vibethinker-vllm -f

# Restart
sudo systemctl restart vibethinker-vllm

# Performance
curl http://localhost:8000/metrics
```

---

## 📞 Emergency Contacts

### If Something Breaks

1. **Rollback immediately**: `python3 checkpoint_manager.py`
2. **Check logs**: `tail -f ./logs/*.log`
3. **Test base model**: Verify VibeThinker itself works
4. **Document the failure**: Save error messages
5. **Use backup**: Restore from `./vibethinker-backups/`

### Useful Debugging

```bash
# Test CUDA
python3 -c "import torch; print(torch.cuda.is_available())"

# Test base model
python3 -c "from transformers import AutoModelForCausalLM; \
            m = AutoModelForCausalLM.from_pretrained('./models/VibeThinker-1.5B'); \
            print('Model loaded')"

# Check disk space
df -h

# Check memory
free -h
```

---

## 🎓 Next Steps After Successful Phase 1

### Immediate (Day 1)
- [ ] Deploy to production via vLLM
- [ ] Test with real AetherPro queries
- [ ] Gather usage metrics
- [ ] Document any issues

### Short-term (Week 1)
- [ ] Collect user feedback
- [ ] Identify capability gaps
- [ ] Prepare Phase 2 dataset
- [ ] Plan domain expansion

### Medium-term (Month 1)
- [ ] Phase 2 training (domain specialization)
- [ ] A/B test vs other models
- [ ] Optimize inference performance
- [ ] Scale to multi-GPU if needed

---

## 💾 Backup Strategy

### What to Backup
```bash
# Critical files
tar -czf vibethinker-backup-$(date +%Y%m%d).tar.gz \
  vibethinker-cory-method/final/ \
  datasets/ \
  test_results.json \
  logs/

# Upload to cloud storage
# (configure your preferred method)
```

### Recovery Plan
1. Keep best checkpoint + final model
2. Save dataset config
3. Document any custom changes
4. Test restore procedure

---

## ✅ Final Verification

Before considering Phase 1 complete:

```bash
# 1. Model exists and loads
ls -lh vibethinker-cory-method/final/

# 2. Tests pass
python3 test_model.py | grep "✅"

# 3. vLLM serves
curl http://localhost:8000/health

# 4. Quality check
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./models/VibeThinker-1.5B",
    "messages": [
      {"role": "user", "content": "Debug systematically: WebSocket connects but UI doesn't update"}
    ],
    "lora_modules": ["cory-method"],
    "max_tokens": 512
  }' | jq -r '.choices[0].message.content'

# Should show systematic debugging approach
```

---

**Status: READY FOR DEPLOYMENT**

*Run `./deploy_training.sh` to begin*

---
