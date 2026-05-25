
import os
import cv2
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import yaml
import json
from datetime import datetime


def setup_directories(base_dir: str = ".") -> Dict[str, str]:
    """
    Create necessary directories for the project.

    Args:
        base_dir: Base directory path

    Returns:
        Dictionary of directory paths
    """
    dirs = {
        'data': os.path.join(base_dir, 'data'),
        'processed': os.path.join(base_dir, 'processed'),
        'models': os.path.join(base_dir, 'models'),
        'results': os.path.join(base_dir, 'results'),
        'logs': os.path.join(base_dir, 'logs'),
        'notebooks': os.path.join(base_dir, 'notebooks')
    }

    for dir_name, dir_path in dirs.items():
        os.makedirs(dir_path, exist_ok=True)
        # Create subdirectories for data
        if dir_name in ['data', 'processed']:
            os.makedirs(os.path.join(dir_path, 'real'), exist_ok=True)
            os.makedirs(os.path.join(dir_path, 'fake'), exist_ok=True)

    return dirs


def get_device(device: str = 'auto') -> torch.device:
    """
    Get the appropriate torch device.

    Args:
        device: Device specification ('auto', 'cpu', 'cuda', 'mps')

    Returns:
        Torch device
    """
    if device == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    else:
        return torch.device(device)


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_config(config: Dict, filepath: str) -> None:
    """
    Save configuration to YAML file.

    Args:
        config: Configuration dictionary
        filepath: Path to save config
    """
    with open(filepath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def load_config(filepath: str) -> Dict:
    """
    Load configuration from YAML file.

    Args:
        filepath: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)


def calculate_dataset_stats(data_dir: str) -> Dict[str, int]:
    """
    Calculate statistics for the dataset.

    Args:
        data_dir: Path to processed data directory

    Returns:
        Dictionary with dataset statistics
    """
    stats = {'real': 0, 'fake': 0, 'total': 0}

    for class_name in ['real', 'fake']:
        class_dir = os.path.join(data_dir, class_name)
        if os.path.exists(class_dir):
            count = len([f for f in os.listdir(class_dir)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            stats[class_name] = count

    stats['total'] = stats['real'] + stats['fake']
    return stats


def validate_image_file(filepath: str) -> bool:
    """
    Validate if a file is a valid image.

    Args:
        filepath: Path to image file

    Returns:
        True if valid image, False otherwise
    """
    try:
        img = cv2.imread(filepath)
        return img is not None and img.size > 0
    except:
        return False


def validate_video_file(filepath: str) -> Tuple[bool, Dict[str, Union[int, float]]]:
    """
    Validate video file and get properties.

    Args:
        filepath: Path to video file

    Returns:
        Tuple of (is_valid, properties_dict)
    """
    try:
        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            return False, {}

        props = {
            'frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
        }

        cap.release()
        return True, props
    except:
        return False, {}


def create_experiment_log(experiment_name: str, config: Dict) -> str:
    """
    Create a timestamped experiment log file.

    Args:
        experiment_name: Name of the experiment
        config: Experiment configuration

    Returns:
        Path to log file
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"{experiment_name}_{timestamp}.json"

    log_data = {
        'experiment_name': experiment_name,
        'timestamp': timestamp,
        'config': config,
        'start_time': datetime.now().isoformat()
    }

    log_path = os.path.join('logs', log_filename)
    with open(log_path, 'w') as f:
        json.dump(log_data, f, indent=2)

    return log_path


def update_experiment_log(log_path: str, results: Dict) -> None:
    """
    Update experiment log with results.

    Args:
        log_path: Path to log file
        results: Results to add
    """
    with open(log_path, 'r') as f:
        log_data = json.load(f)

    log_data['results'] = results
    log_data['end_time'] = datetime.now().isoformat()

    with open(log_path, 'w') as f:
        json.dump(log_data, f, indent=2)


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted time string
    """
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def print_system_info() -> None:
    """Print system and PyTorch information."""
    print("=" * 50)
    print("SYSTEM INFORMATION")
    print("=" * 50)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"CPU count: {os.cpu_count()}")
    print("=" * 50)


def calculate_metrics(predictions: List[int], targets: List[int]) -> Dict[str, float]:
    """
    Calculate classification metrics.

    Args:
        predictions: List of predicted labels
        targets: List of true labels

    Returns:
        Dictionary of metrics
    """
    predictions = np.array(predictions)
    targets = np.array(targets)

    # Accuracy
    accuracy = np.mean(predictions == targets)

    # Per-class metrics
    real_correct = np.sum((predictions == 0) & (targets == 0))
    real_total = np.sum(targets == 0)
    real_recall = real_correct / real_total if real_total > 0 else 0

    fake_correct = np.sum((predictions == 1) & (targets == 1))
    fake_total = np.sum(targets == 1)
    fake_recall = fake_correct / fake_total if fake_total > 0 else 0

    real_precision = real_correct / np.sum(predictions == 0) if np.sum(predictions == 0) > 0 else 0
    fake_precision = fake_correct / np.sum(predictions == 1) if np.sum(predictions == 1) > 0 else 0

    f1_real = 2 * (real_precision * real_recall) / (real_precision + real_recall) if (real_precision + real_recall) > 0 else 0
    f1_fake = 2 * (fake_precision * fake_recall) / (fake_precision + fake_recall) if (fake_precision + fake_recall) > 0 else 0

    return {
        'accuracy': accuracy,
        'real_precision': real_precision,
        'real_recall': real_recall,
        'real_f1': f1_real,
        'fake_precision': fake_precision,
        'fake_recall': fake_recall,
        'fake_f1': f1_fake,
        'macro_f1': (f1_real + f1_fake) / 2
    }


def save_model_summary(model: torch.nn.Module, filepath: str) -> None:
    """
    Save model architecture summary to file.

    Args:
        model: PyTorch model
        filepath: Path to save summary
    """
    from torchsummary import summary

    try:
        # Try to get model summary (requires torchsummary)
        with open(filepath, 'w') as f:
            f.write("Model Summary\n")
            f.write("=" * 50 + "\n")
            f.write(f"Total parameters: {count_parameters(model):,}\n")
            f.write(f"Trainable parameters: {count_parameters(model):,}\n\n")

            # This would require torchsummary to be installed
            # summary(model, (3, 224, 224), file=f)
    except ImportError:
        with open(filepath, 'w') as f:
            f.write("Model Summary\n")
            f.write("=" * 50 + "\n")
            f.write(f"Total parameters: {count_parameters(model):,}\n")
            f.write(f"Trainable parameters: {count_parameters(model):,}\n\n")
            f.write("Install torchsummary for detailed layer information\n")


def cleanup_temp_files(temp_dir: str = 'temp', max_age_hours: int = 24) -> None:
    """
    Clean up temporary files older than specified age.

    Args:
        temp_dir: Temporary directory to clean
        max_age_hours: Maximum age of files to keep
    """
    import time

    if not os.path.exists(temp_dir):
        return

    current_time = time.time()
    max_age_seconds = max_age_hours * 3600

    for filename in os.listdir(temp_dir):
        filepath = os.path.join(temp_dir, filename)
        if os.path.isfile(filepath):
            file_age = current_time - os.path.getmtime(filepath)
            if file_age > max_age_seconds:
                try:
                    os.remove(filepath)
                except OSError:
                    pass  # Ignore errors when deleting


# Default configuration
DEFAULT_CONFIG = {
    'model': {
        'type': 'efficientnet_b0',
        'pretrained': True,
        'num_classes': 2,
        'freeze_backbone': True
    },
    'training': {
        'batch_size': 32,
        'learning_rate': 1e-4,
        'num_epochs': 50,
        'patience': 10,
        'mixed_precision': True
    },
    'data': {
        'image_size': 224,
        'num_frames': 20,
        'train_split': 0.8
    },
    'inference': {
        'confidence_threshold': 0.5,
        'cam_target_layer': 'features'
    }
}


if __name__ == "__main__":
    # Print system info when run directly
    print_system_info()

    # Setup directories
    dirs = setup_directories()
    print("Created directories:")
    for name, path in dirs.items():
        print(f"  {name}: {path}")

    # Print default config
    print("\nDefault configuration:")
    print(json.dumps(DEFAULT_CONFIG, indent=2))