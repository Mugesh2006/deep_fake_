import os
import cv2
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict, List
import tempfile
from pathlib import Path

from model import DeepfakeDetector
from dataset import FaceExtractor


class DeepfakeInference:
    """
    Inference class for deepfake detection with explainability.
    """

    def __init__(self, model_path: str, device: str = 'auto'):
        """
        Initialize the inference engine.

        Args:
            model_path: Path to the trained model weights
            device: Device to run inference on ('auto', 'cpu', 'cuda')
        """
        self.device = torch.device(device if device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
        print(f"Using device: {self.device}")

        # Load model with EfficientNet-B3 pretrained backbone
        self.model = DeepfakeDetector(num_classes=2, pretrained=True, backbone='efficientnet_b3')
        self.model.to(self.device)
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
                print(f"✅ Loaded checkpoint from {model_path}")
            except Exception as e:
                print(f"⚠️ Checkpoint incompatible or failed to load: {e}")
                print("Using ImageNet-pretrained EfficientNet-B3 backbone only.")
        else:
            print(f"⚠️ Model checkpoint not found: {model_path}")
            print("Using ImageNet-pretrained EfficientNet-B3 backbone only.")
        self.model.eval()

        # Face extractor for preprocessing
        self.face_extractor = FaceExtractor(device=str(self.device))

        # Preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Class labels
        self.class_names = ['REAL', 'FAKE']

        # Initialize Grad-CAM
        self._setup_gradcam()

    def _setup_gradcam(self):
        """Setup for explainability (placeholder for Grad-CAM)."""
        # Placeholder - Grad-CAM implementation would go here
        self.cam_extractor = None

    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for model input.

        Args:
            image: Input image as numpy array (RGB)

        Returns:
            Preprocessed tensor
        """
        # Convert to PIL Image
        pil_image = Image.fromarray(image)

        # Apply transforms
        tensor = self.transform(pil_image)

        # Add batch dimension
        return tensor.unsqueeze(0).to(self.device)

    def predict_single_image(self, image_tensor: torch.Tensor) -> Tuple[str, float, torch.Tensor]:
        """
        Make prediction on a single preprocessed image.

        Args:
            image_tensor: Preprocessed image tensor

        Returns:
            Tuple of (label, confidence_score, logits)
        """
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)

            label = self.class_names[predicted_class.item()]
            confidence_score = confidence.item() * 100  # Convert to percentage

        return label, confidence_score, outputs

    def generate_gradcam(self, image_tensor: torch.Tensor, target_class: int = 1) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for the given image (placeholder).

        Args:
            image_tensor: Preprocessed image tensor
            target_class: Target class for CAM (1 for FAKE)

        Returns:
            Dummy CAM heatmap as numpy array
        """
        # Placeholder - return a uniform heatmap for now
        return np.ones((224, 224), dtype=np.float32) * 0.5

    def create_highlighted_image(self, original_image: np.ndarray, cam: np.ndarray,
                               alpha: float = 0.5) -> np.ndarray:
        """
        Create highlighted image by overlaying CAM on original image.

        Args:
            original_image: Original image as numpy array
            cam: CAM heatmap
            alpha: Transparency for overlay

        Returns:
            Highlighted image as numpy array
        """
        # Resize CAM to match original image size
        cam_resized = cv2.resize(cam, (original_image.shape[1], original_image.shape[0]))

        # Normalize CAM to 0-255
        cam_normalized = (cam_resized - cam_resized.min()) / (cam_resized.max() - cam_resized.min() + 1e-8)
        cam_heatmap = (cam_normalized * 255).astype(np.uint8)

        # Apply colormap
        heatmap = cv2.applyColorMap(cam_heatmap, cv2.COLORMAP_JET)

        # Overlay on original image
        highlighted = cv2.addWeighted(original_image, 1 - alpha, heatmap, alpha, 0)

        return highlighted

    def detect_deepfake_image(self, image_path: str) -> Dict:
        """
        Detect deepfake in a single image.

        Args:
            image_path: Path to input image

        Returns:
            Dictionary with prediction results and highlighted image path
        """
        try:
            # Extract face from image
            face = self.face_extractor.extract_face_from_image(image_path)

            if face is None:
                return {
                    'label': 'UNKNOWN',
                    'confidence': 0.0,
                    'error': 'No face detected in image',
                    'highlighted_image_path': None
                }

            # Preprocess face
            face_tensor = self.preprocess_image(face)

            # Make prediction
            label, confidence, _ = self.predict_single_image(face_tensor)

            # Generate Grad-CAM
            cam = self.generate_gradcam(face_tensor, target_class=1 if label == 'FAKE' else 0)

            # Create highlighted image
            highlighted_image = self.create_highlighted_image(face, cam)

            # Save highlighted image
            highlighted_path = self._save_highlighted_image(highlighted_image, image_path, 'image')

            return {
                'label': label,
                'confidence': confidence,
                'highlighted_image_path': highlighted_path,
                'face_detected': True
            }

        except Exception as e:
            return {
                'label': 'ERROR',
                'confidence': 0.0,
                'error': str(e),
                'highlighted_image_path': None
            }

    def detect_deepfake_video(self, video_path: str, num_frames: int = 20) -> Dict:
        """
        Detect deepfake in a video by analyzing multiple frames.

        Args:
            video_path: Path to input video
            num_frames: Number of frames to analyze

        Returns:
            Dictionary with prediction results and highlighted frames
        """
        try:
            # Extract faces from video
            faces = self.face_extractor.extract_faces_from_video(video_path, num_frames=num_frames)

            if not faces:
                return {
                    'label': 'UNKNOWN',
                    'confidence': 0.0,
                    'error': 'No faces detected in video',
                    'highlighted_frames': []
                }

            predictions = []
            highlighted_paths = []

            for i, face in enumerate(faces):
                # Preprocess face
                face_tensor = self.preprocess_image(face)

                # Make prediction
                label, confidence, _ = self.predict_single_image(face_tensor)

                # Generate Grad-CAM
                cam = self.generate_gradcam(face_tensor, target_class=1 if label == 'FAKE' else 0)

                # Create highlighted image
                highlighted_image = self.create_highlighted_image(face, cam)

                # Save highlighted image
                highlighted_path = self._save_highlighted_image(highlighted_image, video_path, f'frame_{i:02d}')
                highlighted_paths.append(highlighted_path)

                predictions.append({
                    'frame': i,
                    'label': label,
                    'confidence': confidence
                })

            # Aggregate predictions
            fake_predictions = [p for p in predictions if p['label'] == 'FAKE']
            real_predictions = [p for p in predictions if p['label'] == 'REAL']

            fake_ratio = len(fake_predictions) / len(predictions)
            real_ratio = len(real_predictions) / len(predictions)

            # Video-level decision based on majority vote with temporal consistency
            if fake_ratio > 0.6:  # More than 60% frames detected as fake
                final_label = 'FAKE'
                final_confidence = fake_ratio * 100
            elif real_ratio > 0.6:
                final_label = 'REAL'
                final_confidence = real_ratio * 100
            else:
                # Uncertain - take average confidence
                fake_confidences = [p['confidence'] for p in fake_predictions]
                real_confidences = [p['confidence'] for p in real_predictions]
                avg_fake_conf = np.mean(fake_confidences) if fake_confidences else 0
                avg_real_conf = np.mean(real_confidences) if real_confidences else 0

                if avg_fake_conf > avg_real_conf:
                    final_label = 'FAKE'
                    final_confidence = avg_fake_conf
                else:
                    final_label = 'REAL'
                    final_confidence = avg_real_conf

            return {
                'label': final_label,
                'confidence': final_confidence,
                'frame_predictions': predictions,
                'highlighted_frames': highlighted_paths,
                'faces_detected': len(faces)
            }

        except Exception as e:
            return {
                'label': 'ERROR',
                'confidence': 0.0,
                'error': str(e),
                'highlighted_frames': []
            }

    def _save_highlighted_image(self, image: np.ndarray, original_path: str, suffix: str) -> str:
        """
        Save highlighted image to a temporary file.

        Args:
            image: Image to save
            original_path: Original file path for naming
            suffix: Suffix for the filename

        Returns:
            Path to saved image
        """
        # Create output directory
        output_dir = Path('results')
        output_dir.mkdir(exist_ok=True)

        # Generate filename
        original_name = Path(original_path).stem
        output_path = output_dir / f"{original_name}_{suffix}_highlighted.jpg"

        # Save image
        cv2.imwrite(str(output_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

        return str(output_path)

    def detect_deepfake(self, input_path: str, is_video: Optional[bool] = None) -> Dict:
        """
        Main detection function that automatically determines input type.

        Args:
            input_path: Path to input file (image or video)
            is_video: Force video mode if True, image mode if False, auto-detect if None

        Returns:
            Dictionary with detection results
        """
        if not os.path.exists(input_path):
            return {
                'label': 'ERROR',
                'confidence': 0.0,
                'error': f'File not found: {input_path}'
            }

        # Auto-detect file type if not specified
        if is_video is None:
            ext = Path(input_path).suffix.lower()
            is_video = ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']

        if is_video:
            return self.detect_deepfake_video(input_path)
        else:
            return self.detect_deepfake_image(input_path)


def main():
    """Command line interface for inference."""
    import argparse

    parser = argparse.ArgumentParser(description='Deepfake Detection Inference')
    parser.add_argument('input_path', help='Path to input image or video')
    parser.add_argument('--model_path', default='./models/deepfake_efficientnet_b0.pth',
                       help='Path to trained model')
    parser.add_argument('--is_video', action='store_true',
                       help='Force video processing')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'],
                       help='Device to run inference on')

    args = parser.parse_args()

    # Initialize inference engine
    try:
        detector = DeepfakeInference(args.model_path, args.device)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Run detection
    print(f"Processing: {args.input_path}")
    result = detector.detect_deepfake(args.input_path, is_video=args.is_video)

    # Print results
    print(f"Label: {result['label']}")
    print(".2f")

    if 'error' in result:
        print(f"Error: {result['error']}")

    if result.get('highlighted_image_path'):
        print(f"Highlighted image saved to: {result['highlighted_image_path']}")

    if result.get('highlighted_frames'):
        print(f"Highlighted frames saved to: {result['highlighted_frames'][:3]}...")  # Show first 3


if __name__ == '__main__':
    main()