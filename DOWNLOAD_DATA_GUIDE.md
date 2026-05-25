# 📥 Complete Guide: Download & Prepare Deepfake Datasets

## Option 1: Manual Download from Kaggle (Easy)

### Step 1: Setup Kaggle API
```bash
# 1. Go to https://www.kaggle.com/settings/account
# 2. Click "Create New API Token" (downloads kaggle.json)
# 3. Move the file:
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### Step 2: Download Datasets
```bash
# Download to raw folder
mkdir -p data/raw/{fake,real}

# Download Celeb-DF dataset
kaggle datasets download -d deepfakes/celeb-df -p data/raw/

# OR download FaceForensics
kaggle datasets download -d soumikrakshit/face-forensics -p data/raw/

# Extract the downloaded zip
unzip -q data/raw/\*.zip -d data/raw/
```

### Step 3: Organize Downloaded Files
```bash
# Move videos/images to appropriate folders
# Fake videos → data/raw/fake/
# Real videos → data/raw/real/
```

---

## Option 2: Quick Setup with Synthetic + Sample Data

If you can't access Kaggle, generate test data:

```bash
# Activate environment
source ~/.venv/bin/activate

# Generate synthetic training data (1000 images)
python generate_synthetic_data.py --output_dir data/raw --num_fake 500 --num_real 500
```

---

## 🎬 Step 4: Extract Faces from Videos

If you downloaded **videos**, extract face frames:

```bash
# Activate environment
source ~/.venv/bin/activate

# Extract faces from videos
python preprocess_data.py \
  --input_dir data/raw \
  --output_dir data/processed \
  --num_processes 4 \
  --frame_interval 10
```

---

## 🖼️ Step 5: Verify Data Quality

```bash
# Check image count
echo "Real images:"
ls data/processed/real/ | wc -l

echo "Fake images:"
ls data/processed/fake/ | wc -l

# View sample image
open data/processed/real/sample_0.jpg
open data/processed/fake/sample_0.jpg
```

---

## 🚀 Step 6: Train Model with New Data

```bash
# Activate environment
source ~/.venv/bin/activate

# Train with full dataset
python train_fresh.py \
  --epochs 20 \
  --batch_size 32 \
  --data_dir ./data/processed \
  --lr 0.001
```

---

## 📊 Expected Dataset Sizes After Download

| Dataset | Real Videos | Fake Videos | Size | Time |
|---------|------------|-------------|------|------|
| Celeb-DF | ~1,000 | ~1,000 | 50GB | 2-3 hrs |
| FaceForensics | ~1,000 | ~5,000 | 100GB | 3-4 hrs |
| DFDC Challenge | ~20,000 | ~20,000 | 400GB | 8-10 hrs |

---

## 💾 Alternative: Download Smaller Sample

For quick testing with real data (500MB):

```bash
# Download sample dataset
wget https://github.com/ondyari/FaceForensics/releases/download/v1/sample.zip
unzip sample.zip -d data/raw/

# Extract faces
python preprocess_data.py --input_dir data/raw --output_dir data/processed
```

---

## ❓ Questions?

**Q: How long to extract faces?**
A: ~10 minutes for 1000 videos (depends on CPU cores)

**Q: Can I train while downloading?**
A: Yes! Use `--num_processes` to limit extraction speed

**Q: What if I have limited storage?**
A: Use `--frame_interval 30` to extract fewer frames per video

---

## 📋 Checklist

- [ ] Setup Kaggle API (if using Kaggle)
- [ ] Download dataset (~50-100GB)
- [ ] Extract to `data/raw/{fake,real}`
- [ ] Run preprocessing
- [ ] Verify images in `data/processed/{fake,real}`
- [ ] Train model with `train_fresh.py`

Let me know once data is ready! 🎬
