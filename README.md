# Deepfake Detection System

A comprehensive deepfake detection system for images and videos using PyTorch and EfficientNet-B0, featuring explainable AI with Grad-CAM visualizations.

## 🚀 Features

- **Binary Classification**: Detect REAL vs FAKE content with high accuracy
- **Multi-Modal Support**: Process both single images and short video clips
- **Explainable AI**: Grad-CAM visualizations highlight suspicious artifacts
- **Face Detection**: Automatic face extraction using MTCNN
- **Web Interface**: Django web application
- **Transfer Learning**: Pre-trained EfficientNet-B0 with fine-tuning
- **Video Analysis**: Frame-level analysis with temporal consistency

## 📊 Performance

- **Target Accuracy**: 88-94% on Celeb-DF v2 and FaceForensics++ datasets
- **Model**: EfficientNet-B0 (5.3M parameters)
- **Alternative**: MesoNet (lightweight option)
- **Input Size**: 224x224 pixels
- **Video Support**: Up to 10 seconds, 15-20 frames analysis

## 🏗️ Architecture

```
deepfake-detector/
├── data/                  # Raw videos/images (real/, fake/)
├── processed/             # Preprocessed face crops
├── models/                # Trained model weights
├── src/
│   ├── model.py          # EfficientNet/MesoNet architectures
│   ├── dataset.py        # Data loading and preprocessing
│   ├── train.py          # Training script with early stopping
│   ├── inference.py      # Detection with Grad-CAM
│   └── utils.py          # Helper functions
├── manage.py              # Django project runner
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── notebooks/            # Jupyter notebooks for exploration
```

## 🛠️ Installation

1. **Clone and setup**:
   ```bash
   git clone <repository-url>
   cd deepfake-detector
   pip install -r requirements.txt
   ```

2. **Download datasets** (choose one or both):
   - **Celeb-DF v2**: Download from [official source](https://github.com/yuezunli/celeb-deepfakeforensics)
   - **FaceForensics++**: Download C23 compressed version

3. **Organize data**:
   ```
   data/
   ├── real/    # Real videos/images
   └── fake/    # Fake/deepfake videos/images
   ```

## 📚 Usage

### 1. Preprocess Data

Extract faces from raw videos/images:

```python
from src.dataset import preprocess_dataset, FaceExtractor

face_extractor = FaceExtractor()
preprocess_dataset('./data', './processed', face_extractor)
```

### 2. Train Model

Train the deepfake detection model:

```bash
python src/train.py --data_dir ./processed --model_path ./models/deepfake_efficientnet_b0.pth --epochs 50
```

Or use the Python API:

```python
from src.train import train_model

results = train_model(
    processed_data_dir='./processed',
    model_save_path='./models/deepfake_efficientnet_b0.pth',
    num_epochs=50,
    batch_size=32
)
```

### 3. Run Inference

Detect deepfakes in images/videos:

```python
from src.inference import DeepfakeInference

detector = DeepfakeInference('./models/deepfake_efficientnet_b0.pth')
result = detector.detect_deepfake('path/to/image.jpg')
print(f"Prediction: {result['label']} ({result['confidence']:.1f}%)")
```

Command line usage:

```bash
python src/inference.py path/to/video.mp4
```

### 4. Launch Web Interface

Start the Django web app:

```bash
python manage.py runserver
```

Then open http://127.0.0.1:8000 in your browser.

## 🔧 Configuration

### Training Parameters

- **Batch Size**: 32-64 (adjust based on GPU memory)
- **Learning Rate**: 1e-4 (Adam optimizer)
- **Epochs**: 50+ with early stopping
- **Image Size**: 224x224 (EfficientNet-B0 input)
- **Data Split**: 80/20 train/validation

### Model Options

- **EfficientNet-B0**: High accuracy, larger model
- **MesoNet**: Lightweight, faster inference
- **Transfer Learning**: Freeze early layers initially

## 📈 Training Results

Monitor training with TensorBoard:

```bash
tensorboard --logdir ./logs
```

Expected results on validation set:
- **Accuracy**: 88-94%
- **Precision/Recall**: Balanced for both classes
- **Convergence**: ~20-30 epochs typically

## 🎯 Explainability

The system provides Grad-CAM visualizations that highlight:
- **Facial artifacts**: Blending boundaries, unnatural textures
- **Eye regions**: Pupil reflections, eyelid movements
- **Mouth areas**: Lip sync issues, unnatural expressions
- **Skin textures**: Inconsistent lighting, pores

## 🔍 API Reference

### DeepfakeInference

```python
class DeepfakeInference:
    def detect_deepfake(self, input_path: str, is_video: bool = None) -> dict:
        """
        Main detection method.

        Returns:
        {
            'label': 'REAL'|'FAKE',
            'confidence': float (0-100),
            'highlighted_image_path': str,
            'error': str (if any)
        }
        """
```

### Key Methods

- `detect_deepfake_image()`: Single image analysis
- `detect_deepfake_video()`: Multi-frame video analysis
- `generate_gradcam()`: Create explainability heatmap

## 🧪 Testing

Run unit tests:

```bash
python -m pytest tests/
```

Evaluate on test set:

```python
from src.inference import DeepfakeInference
from sklearn.metrics import classification_report

# Load test data and evaluate
detector = DeepfakeInference('./models/deepfake_efficientnet_b0.pth')
# ... evaluation code ...
```

## 🚀 Deployment

### Local GPU Training

```bash
# Ensure CUDA is available
python -c "import torch; print(torch.cuda.is_available())"

# Train with mixed precision
python src/train.py --batch_size 64 --epochs 100
```

### Colab/Kaggle Training

Upload the project and run:

```python
# In Colab
from google.colab import drive
drive.mount('/content/drive')

# Install dependencies
!pip install -r requirements.txt

# Train model
!python src/train.py --data_dir /content/drive/MyDrive/data/processed
```

### Production Deployment

For production use:

1. **Optimize model**: Use ONNX/TorchScript for faster inference
2. **Batch processing**: Process multiple files simultaneously
3. **Model serving**: Deploy with FastAPI or TensorFlow Serving
4. **Monitoring**: Add logging and performance metrics

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@misc{deepfake_detector_2026,
  title={Deepfake Detection System with Explainable AI},
  author={Your Name},
  year={2026},
  publisher={GitHub},
  url={https://github.com/your-repo/deepfake-detector}
}
```

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This tool is for research and educational purposes. Deepfake detection technology is continuously evolving, and no system is 100% accurate. Always verify results through multiple methods and human expert analysis.

---

**Built with ❤️ using PyTorch, EfficientNet, and Grad-CAM in 2026**# deep_fake_
# deep_fake_
# deep_fake_
