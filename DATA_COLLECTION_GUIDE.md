#!/usr/bin/env python3
"""
Guide: Data Collection for Deepfake Detection Training

This script helps you understand and organize datasets for training.
"""

# POPULAR DATA SOURCES FOR DEEPFAKE DETECTION:

data_sources = {
    "Kaggle": {
        "DFDC": {
            "name": "DFDC Deepfake Detection Challenge",
            "size": "~100GB",
            "quality": "High",
            "cmd": "kaggle competitions download -c deepfake-detection-challenge",
            "url": "https://www.kaggle.com/c/deepfake-detection-challenge/data"
        },
        "Small Deepfake": {
            "name": "Deepfake Detection",
            "size": "~10GB", 
            "quality": "Good",
            "cmd": "kaggle datasets download -d pranav19881 deepfakes",
            "url": "https://www.kaggle.com/datasets/pranav19881/deepfakes"
        },
        "FaceForensics++": {
            "name": "FaceForensics++ (C23 Compressed)",
            "size": "~7GB",
            "quality": "High",
            "cmd": "kaggle datasets download -d soumikrakshit/faceforensics",
            "url": "https://www.kaggle.com/datasets/soumikrakshit/faceforensics"
        }
    },
    "Free Sources": {
        "YouTube-Faces": {
            "name": "YouTube Faces DB (Real faces)",
            "size": "~1.8GB",
            "quality": "Good",
            "url": "https://www.cs.tau.ac.il/~wolf/ytfaces/"
        },
        "LFW": {
            "name": "Labeled Faces in the Wild (Real faces)",
            "size": "~200MB",
            "quality": "Good", 
            "url": "http://vis-www.cs.umass.edu/lfw/"
        },
        "CelebA": {
            "name": "CelebA (Real celebrity faces)",
            "size": "~1.3GB",
            "quality": "High",
            "url": "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html"
        }
    }
}

print("""
╔════════════════════════════════════════════════════════════════╗
║     DEEPFAKE DATASET COLLECTION GUIDE                          ║
╚════════════════════════════════════════════════════════════════╝

CURRENT DATASET STATUS:
  • Real images: 31
  • Fake images: 31  
  • Processed faces: 30 real + 30 fake
  
✅ SUFFICIENT FOR: Testing/debugging code
❌ INSUFFICIENT FOR: Production model training
   
RECOMMENDED DATASET SIZES:
  • Minimum: 500+ per class (real/fake)
  • Good: 2,000+ per class
  • Excellent: 10,000+ per class
  
═══════════════════════════════════════════════════════════════════

OPTION 1: KAGGLE DATASETS (Recommended)
─────────────────────────────────────────

Quick Setup:
1. Install Kaggle API: pip install kaggle
2. Get API token: https://www.kaggle.com/settings/account
   - Click "Create New API Token"
3. Setup credentials:
   mkdir -p ~/.kaggle
   # Copy downloaded kaggle.json to ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json

Then download:
   # Small dataset (~10GB) - RECOMMENDED TO START
   kaggle datasets download -d pranav19881/deepfakes -p ./data_raw

   # FaceForensics++ C23 (~7GB)
   kaggle datasets download -d soumikrakshit/faceforensics -p ./data_raw

═══════════════════════════════════════════════════════════════════

OPTION 2: MANUAL DOWNLOAD
─────────────────────────

1. CelebA (Real faces):
   https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
   
2. LFW (Real faces):
   http://vis-www.cs.umass.edu/lfw/
   
3. FaceForensics++ (Free for research):
   https://github.com/ondyari/FaceForensics
   
4. DeepFaceLab Datasets:
   https://github.com/iperov/DeepFaceLab

═══════════════════════════════════════════════════════════════════

DATA ORGANIZATION:
─────────────────

After downloading, organize in this structure:

data/
├── real/              # Real face images
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── fake/              # Deepfake images  
    ├── deepfake1.jpg
    ├── deepfake2.jpg
    └── ...

Then preprocess:
python preprocess_data.py --input data/ --output processed/

═══════════════════════════════════════════════════════════════════

QUICK START (For Testing):
──────────────────────────

If you want to start training immediately with current data:
python src/train.py --epochs 10 --batch_size 16

This will train on the 30x2 images you have (good for testing).

═══════════════════════════════════════════════════════════════════
""")

print("\nRUN THIS TO CHECK AVAILABLE SPACE:")
print("df -h ~/ | head -2  # Check free disk space")
print("\nRUN THIS TO DOWNLOAD KAGGLE DATASET (if credentials set up):")
print("kaggle datasets download -d pranav19881/deepfakes -p ./data_raw --unzip")
