# Kaggle Setup Instructions

## Step 1: Get Kaggle API Credentials

1. Go to: https://www.kaggle.com/settings/account
2. Click **"Create New API Token"**
3. This downloads `kaggle.json` to your Downloads folder

## Step 2: Install Kaggle Credentials

```bash
mkdir -p ~/.kaggle
cp ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

## Step 3: Verify Setup

```bash
kaggle datasets list | head -5
```

If you see datasets, you're good to go!

## Step 4: Download Training Data

Once credentials are set, run:

```bash
cd /Users/reena/deepfake/deepfake-detector
source /Users/reena/deepfake/.venv/bin/activate
python download_large_dataset.py
```

This will download ~1000 real + ~1000 fake images and prepare them for training.
