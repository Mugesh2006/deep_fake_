# 🚀 Training with 2000+ Images - Quick Start Guide

## Your Goal: Download 1000 real + 1000 fake images and train

### Option 1: Download from Kaggle (RECOMMENDED - Best for production)

**Step 1: Get Kaggle Credentials** (5 minutes)
```bash
# Go to: https://www.kaggle.com/settings/account
# Click "Create New API Token" 
# This downloads kaggle.json to your Downloads folder

mkdir -p ~/.kaggle
cp ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Verify:
kaggle datasets list | head -5
```

**Step 2: Download & Train** (30-60 minutes)
```bash
cd /Users/reena/deepfake/deepfake-detector
source /Users/reena/deepfake/.venv/bin/activate

# Option A: Complete workflow (download → preprocess → train)
python train_workflow.py --mode kaggle --epochs 20

# Option B: Manual steps
python download_large_dataset.py         # Download 2000+ images
python preprocess_data.py                # Extract faces
python train_fresh.py --epochs 20        # Train model
```

### Option 2: Quick Test with Synthetic Data (FAST - 10 minutes)

For testing without Kaggle credentials:
```bash
cd /Users/reena/deepfake/deepfake-detector
source /Users/reena/deepfake/.venv/bin/activate

# Generate synthetic faces (500 real + 500 fake) + train
python train_workflow.py --mode synthetic --epochs 15
```

### Option 3: Train with Current Data Only (2 minutes)

Use existing 60 images:
```bash
cd /Users/reena/deepfake/deepfake-detector
source /Users/reena/deepfake/.venv/bin/activate

python train_workflow.py --mode current --epochs 20
```

---

## Recommended Workflow

```
┌─────────────────────────────┐
│  1. Set up Kaggle (one-time │
│     5 min setup)            │
└──────────────┬──────────────┘
               │
┌──────────────▼──────────────┐
│  2. Download 2000 images    │
│     (30 min download time)  │
└──────────────┬──────────────┘
               │
┌──────────────▼──────────────┐
│  3. Preprocess faces        │
│     (5-10 min extraction)   │
└──────────────┬──────────────┘
               │
┌──────────────▼──────────────┐
│  4. Train model (20 epochs) │
│     (30-60 min training)    │
└──────────────┬──────────────┘
               │
┌──────────────▼──────────────┐
│  5. Evaluate & Deploy!      │
│     Use show_results.py     │
└─────────────────────────────┘
```

---

## Current Status

```
📊 Current Dataset:
   ✅ Real images: 30
   ✅ Fake images: 30
   ✅ Total: 60 images
   ✅ Processed: 60 faces

📈 Previous Training:
   ✅ 10 epochs completed
   ✅ Best accuracy: 75%
   
🎯 New Goal:
   📥 Download: 1000 real + 1000 fake
   🎨 Preprocess: Extract all faces
   🚂 Train: 20+ epochs
   📊 Target: 85-90%+ accuracy
```

---

## Common Issues & Solutions

### "Kaggle API credentials not found"
```bash
# Solution: Follow Step 1 under "Option 1"
# Make sure ~/.kaggle/kaggle.json exists
ls ~/.kaggle/kaggle.json
```

### "ModuleNotFoundError" or dependency issues
```bash
# Solution: Reinstall dependencies
source /Users/reena/deepfake/.venv/bin/activate
pip install -r requirements.txt
pip install kaggle
```

### "Download too slow"
```bash
# You can still use synthetic data for testing:
python train_workflow.py --mode synthetic --epochs 15
```

### "Not enough disk space"
```bash
# Check available space:
df -h /Users/reena/
# You have: ~162GB available (from earlier check) ✅
```

---

## Monitoring Training

While training, check progress in another terminal:
```bash
# Watch real-time logs
tail -f training_full.log

# Check GPU/CPU usage (if monitoring needed)
top

# Check disk usage
du -sh models/ processed/ data/
```

---

## After Training

Once training completes:

```bash
# View results
python show_results.py

# Launch Django web app
python manage.py runserver
# Open: http://127.0.0.1:8000

# Test on video file
python src/inference.py --video path/to/video.mp4
```

---

## Advanced Options

### Train with more epochs / different batch size
```bash
python train_fresh.py --epochs 30 --batch_size 32 --data_dir ./processed
```

### Use different model architecture
```bash
# Edit src/model.py to change:
# - efficientnet_b0 → efficientnet_b1
# - different backbones available
python train_fresh.py --epochs 20
```

### Data augmentation
```bash
# Edit preprocess_data.py to enable:
# - Rotation, flipping, brightness adjustments
# - Color jittering
python preprocess_data.py --augment
```

---

## Questions?

Check these files for more info:
- `KAGGLE_SETUP.md` - Detailed Kaggle setup
- `README.md` - Project overview
- `DATA_COLLECTION_GUIDE.md` - Data collection tips
- `download_large_dataset.py` - Data download script
- `generate_synthetic_data.py` - Synthetic data generator
- `train_workflow.py` - Complete workflow orchestrator

---

**🎯 Ready to start? Choose your option above and run the command!**
