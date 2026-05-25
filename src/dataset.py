import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from PIL import Image
import random
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


class DeepfakeDataset(Dataset):
    """
    Custom dataset for deepfake detection with face extraction and preprocessing.

    Assumes data is organized as:
    processed/
    ├── real/
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── ...
    └── fake/
        ├── image1.jpg
        ├── image2.jpg
        └── ...
    """

    def __init__(self, root_dir: str, transform: Optional[transforms.Compose] = None, is_train: bool = True):
        """
        Initialize the dataset.

        Args:
            root_dir: Path to the processed data directory
            transform: Optional transforms to apply
            is_train: Whether this is for training (affects augmentations)
        """
        self.root_dir = root_dir
        self.transform = transform
        self.is_train = is_train

        # Collect all image paths and labels
        self.samples = []
        for label, class_name in enumerate(['real', 'fake']):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                continue
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(class_dir, img_name)
                    self.samples.append((img_path, label))

        # Default transforms if none provided
        if self.transform is None:
            self.transform = self._get_default_transforms(is_train)

    def _get_default_transforms(self, is_train: bool) -> transforms.Compose:
        """Get default preprocessing transforms."""
        base_transforms = [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]

        if is_train:
            train_transforms = [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomRotation(degrees=15),
            ]
            return transforms.Compose(train_transforms + base_transforms)
        else:
            return transforms.Compose(base_transforms)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


class FaceExtractor:
    """
    Utility class for extracting and processing frames from images/videos.
    Uses PIL for image processing (no OpenCV dependency).
    """

    def __init__(self, device: str = 'cpu'):
        """
        Initialize the extractor.

        Args:
            device: Device (for future GPU processing)
        """
        self.device = device

    def extract_face_from_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        Extract and resize image (simplified version without face detection).

        Args:
            image_path: Path to the input image

        Returns:
            Image as numpy array, resized to 224x224
        """
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Resize to 224x224
            image = image.resize((224, 224), Image.Resampling.LANCZOS)
            
            # Convert to numpy array
            image_array = np.array(image)
            
            return image_array

        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return None

    def extract_faces_from_video(self, video_path: str, num_frames: int = 20,
                               output_dir: Optional[str] = None) -> List[np.ndarray]:
        """
        Extract frames from video using PIL (simplified version).
        Note: For full video support, install imageio with: pip install imageio imageio-ffmpeg

        Args:
            video_path: Path to the input video
            num_frames: Number of frames to extract (evenly spaced)
            output_dir: If provided, save extracted frames to this directory

        Returns:
            List of extracted frame arrays
        """
        print(f"Note: Video preprocessing requires imageio. Using frame copying for demo.")
        print(f"For full video support on macOS, run: pip install imageio imageio-ffmpeg")
        return []




def preprocess_dataset(input_dir: str, output_dir: str, face_extractor: FaceExtractor,
                      max_samples_per_class: Optional[int] = None) -> None:
    """
    Preprocess raw dataset by extracting faces and organizing into real/fake folders.

    Args:
        input_dir: Directory containing raw videos/images (data/real/, data/fake/)
        output_dir: Output directory for processed faces
        face_extractor: FaceExtractor instance
        max_samples_per_class: Maximum samples to process per class (for testing)
    """
    os.makedirs(output_dir, exist_ok=True)

    for class_name in ['real', 'fake']:
        input_class_dir = os.path.join(input_dir, class_name)
        output_class_dir = os.path.join(output_dir, class_name)

        if not os.path.exists(input_class_dir):
            print(f"Warning: {input_class_dir} does not exist")
            continue

        os.makedirs(output_class_dir, exist_ok=True)

        processed_count = 0
        for filename in os.listdir(input_class_dir):
            if max_samples_per_class and processed_count >= max_samples_per_class:
                break

            file_path = os.path.join(input_class_dir, filename)

            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                # Process single image
                face = face_extractor.extract_face_from_image(file_path)
                if face is not None:
                    output_path = os.path.join(output_class_dir, f"{os.path.splitext(filename)[0]}_face.jpg")
                    # Save using PIL instead of cv2
                    Image.fromarray(face.astype('uint8')).save(output_path)
                    processed_count += 1

            elif filename.lower().endswith(('.mp4', '.avi', '.mov')):
                # Process video - extract multiple frames
                video_frames = face_extractor.extract_faces_from_video(file_path, num_frames=20)
                for i, frame in enumerate(video_frames):
                    if max_samples_per_class and processed_count >= max_samples_per_class:
                        break
                    output_path = os.path.join(output_class_dir, f"{os.path.splitext(filename)[0]}_frame_{i:02d}.jpg")
                    # Save using PIL instead of cv2
                    Image.fromarray(frame.astype('uint8')).save(output_path)
                    processed_count += 1

        print(f"Processed {processed_count} samples for class '{class_name}'")


# Example usage and data loading functions
def create_data_loaders(processed_dir: str, batch_size: int = 32, train_split: float = 0.8,
                       num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation data loaders.

    Args:
        processed_dir: Path to processed data directory
        batch_size: Batch size for data loaders
        train_split: Fraction of data for training
        num_workers: Number of workers for data loading

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create full dataset
    full_dataset = DeepfakeDataset(processed_dir, is_train=True)

    # Split into train/val
    train_size = int(train_split * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Update transforms for validation
    val_dataset.dataset.transform = val_dataset.dataset._get_default_transforms(is_train=False)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader