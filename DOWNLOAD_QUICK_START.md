# 📥 DOWNLOAD & TRAIN GUIDE - 2000 Fresh Images

## ✅ What We Just Did

1. ✅ **Deleted old corrupted data** - Fresh start
2. ✅ **Created proper folder structure:**
   ```
   data/
   ├── raw/
   │   ├── fake/       ← Download here
   │   └── real/       ← Download here
   └── processed/      ← Auto-created after preprocessing
       ├── fake/
       └── real/
   ```

3. ✅ **Created download scripts** ready to use

---

## 🚀 STEP 1: Setup Kaggle API (ONCE - 5 minutes)

### Option A: Web Browser Setup (EASIEST)
```bash
# 1. Open: https://www.kaggle.com/settings/account
# 2. Scroll to "API" section
# 3. Click "Create New API Token"
#    → Downloads kaggle.json to Downloads folder
# 4. In Terminal, run:
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Verify it worked:
cat ~/.kaggle/kaggle.json
```

Should show something like:
```json
{"username":"yourname","key":"abc123xyz..."}
```

---

## 📥 STEP 2: Download 2000 Images (Choose One)

### RECOMMENDED: Option A - Fast 140k Dataset (5GB)
**Best for beginners - includes 1000+ faces automatically split**

```bash
cd /Users/reena/deepfake/deepfake-detector
source /Users/reena/deepfake/.venv/bin/activate

python download_kaggle_fast.py
# Select: 1 (140k Real & Fake Faces)
# Wait: 5-30 minutes
```

✅ **Pros:**
- Fast (5-30 min)
- Already split into real/fake
- 140,000 total images to choose from
- Perfect file size

❌ **Cons:** 
- AI-generated faces (not deepfakes, but good for demo)

---

### Option B - Real Deepfakes Celeb-DF (10GB)
**Actual deepfake videos → extract 1000+ frames**

```bash
cd /Users/reena/deepfake/deepfake-detector
source /Users/reena/deepfake/.venv/bin/activate

python download_kaggle_fast.py
# Select: 2 (Celeb-DF with DeepFakes)
# Wait: 1-3 hours
```

✅ **Pros:**
- Real deepfakes (not synthetic)
- 150,000+ video frames
- Highest quality

❌ **Cons:**
- Takes much longer
- Larger files

---

### Option C - Professional Grade FaceForensics++ (100GB)
**Industry standard - massive dataset**

```bash
cd /Users/reena/deepfake/deepfake-detector
python download_kaggle_fast.py
# Select: 3 (FaceForensics++)
# Wait: 12+ hours
```

✅ **Pros:**
- Official benchmark dataset
- 1000+ pristine videos
- Best for research

❌ **Cons:**
- VERY large (100GB+)
- Very long download

---

## 📊 STEP 3: Check Your Downloaded Data

```bash
cd /Users/reena/deepfake/deepfake-detector

# See what you have
python download_kaggle_fast.py
# Select: 5 (Show Status)
```

You should see:
```
Fake images: 1000+
Real images: 1000+
Total: 2000+
✅ READY FOR TRAINING!
```

---

## 🎯 STEP 4: Preprocess Images (Extract Faces)

This extracts faces from images (makes training faster + better):

```bash
cd /Users/reena/deepfake/deepfake-detector
source /Users/reena/deepfake/.venv/bin/activate

python preprocess_data.py --input_dir data/raw --output_dir data/processed
```

⏱️ **Time:** 10-30 minutes (depends on image count)

**What happens:**
- Reads all images from `data/raw/fake/` and `data/raw/real/`
- Detects faces
- Extracts and saves to `data/processed/fake/` and `data/processed/real/`
- Creates face-only images (better for training)

---

## 🏋️ STEP 5: Train Model on Fresh Data

### Train on 2000 images with 20 epochs:
```bash
cd /Users/reena/deepfake/deepfake-detector
source /Users/reena/deepfake/.venv/bin/activate

python train_fresh.py \
  --epochs 20 \
  --batch_size 32 \
  --data_dir data/processed \
  --model efficientnet_b0 \
  --learning_rate 0.001
```

⏱️ **Time:** 30 minutes - 2 hours (depends on your GPU)

**Expected Results:**
- With 2000 images: **85-92% accuracy** ⭐
- With current 60 images: ~75% accuracy
- **Better data = Better accuracy!**

---

## 📝 QUICK REFERENCE COMMANDS

```bash
# 1. Setup Kaggle (one-time)
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# 2. Download data
cd /Users/reena/deepfake/deepfake-detector
source /Users/reena/deepfake/.venv/bin/activate
python download_kaggle_fast.py

# 3. Check status
python download_kaggle_fast.py
# Then select option 5

# 4. Preprocess
python preprocess_data.py --input_dir data/raw --output_dir data/processed

# 5. Train
python train_fresh.py --epochs 20 --data_dir data/processed
```

---

## ⚠️ TROUBLESHOOTING

### "Kaggle API not configured"
```bash
# Make sure kaggle.json is moved correctly:
ls -la ~/.kaggle/kaggle.json

# Should show the file exists
# If not: https://www.kaggle.com/settings/account → Create API Token
```

### "Dataset not found on Kaggle"
- Make sure you have **accepted the dataset terms** on Kaggle website
- Visit: https://www.kaggle.com/xhlulu/140k-real-and-fake-faces
- Click "Join" or "Accept"

### "Download too slow"
- Try Option A (140k faces) - fastest option
- Check your internet speed
- Large datasets are normal (5-100GB)

---

## 📱 NEXT STEPS AFTER TRAINING

1. **Test the model** on real videos
2. **Fine-tune hyperparameters** for higher accuracy
3. **Deploy as API** or web app
4. **Compare with other models** (ResNet, VGG, etc.)

---

## 💡 RECOMMENDED WORKFLOW

**Best combination for fast results:**

```bash
# 1. Setup (5 min)
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# 2. Download (20-30 min for 5GB dataset)
cd /Users/reena/deepfake/deepfake-detector
source /Users/reena/deepfake/.venv/bin/activate
python download_kaggle_fast.py  # Choose option 1

# 3. Preprocess (15 min)
python preprocess_data.py --input_dir data/raw --output_dir data/processed

# 4. Train (45 min)
python train_fresh.py --epochs 20 --data_dir data/processed

# 5. Total time: ~2 HOURS for 85%+ accuracy model! ⭐
```

---

**You're all set! Ready to download?** 🚀
