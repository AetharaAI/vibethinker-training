# Training Data Directory

Place your source training datasets in this directory.

## Required Files

1. **Cory-style-debugging-personailty-guide.md**
   - Your systematic debugging methodology
   - Electrical engineering troubleshooting patterns
   - First-principles thinking examples

2. **automation-real-world-dataset.json**
   - n8n workflow automation examples
   - AetherPro domain knowledge
   - Real-world automation patterns

3. **aetherpro-knowledge.json** (optional)
   - Additional AetherPro-specific knowledge
   - Platform documentation
   - API examples

## File Format

Datasets should be in JSON or JSONL format with this structure:

```json
{
  "messages": [
    {"role": "system", "content": "System prompt..."},
    {"role": "user", "content": "User question..."},
    {"role": "assistant", "content": "Assistant response..."}
  ]
}
```

Or markdown files that will be converted during dataset preparation.

## Syncing Data to Instance

### Via SCP (Simple)
```bash
scp data/raw/* user@blackboxaudio.tech:~/vibethinker-training/data/raw/
```

### Via Cloud Storage (Recommended for large datasets)
```bash
# Upload once
aws s3 sync data/raw/ s3://your-bucket/vibethinker-data/

# Download on any instance
aws s3 sync s3://your-bucket/vibethinker-data/ data/raw/
```

### Via Git LFS (If files <100MB and want versioning)
```bash
# Setup (run once)
git lfs install
git lfs track "data/raw/*.json"
git lfs track "data/raw/*.md"

# Commit
git add .gitattributes data/raw/
git commit -m "Add training datasets"
git push
```

## Privacy Note

These files are included in `.gitignore` by default to protect your proprietary methodology and data. Choose your syncing method based on:

- **SCP**: Simple, direct, good for initial setup
- **Cloud Storage**: Best for multiple instances, automated backups
- **Git LFS**: Good if you want version control and files are <100MB

## After Adding Data

Run dataset preparation:
```bash
source venv/bin/activate
python src/prepare_datasets.py
```

This will create processed datasets in `data/processed/`.