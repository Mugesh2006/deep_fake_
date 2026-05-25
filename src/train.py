import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm
import argparse
from typing import Dict, Tuple, Optional
import json
from datetime import datetime

from model import DeepfakeDetector
from dataset import DeepfakeDataset, create_data_loaders


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience: int = 7, min_delta: float = 0.0, restore_best_weights: bool = True):
        """
        Initialize early stopping.

        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change in validation loss to qualify as improvement
            restore_best_weights: Whether to restore best weights when stopping
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_weights = None

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best_weights:
                    self.restore_checkpoint(model)
                return True
        return False

    def save_checkpoint(self, model: nn.Module) -> None:
        """Save model weights."""
        self.best_weights = model.state_dict().copy()

    def restore_checkpoint(self, model: nn.Module) -> None:
        """Restore best model weights."""
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)


def train_epoch(model: nn.Module, train_loader: DataLoader, criterion: nn.Module,
                optimizer: optim.Optimizer, device: torch.device,
                scaler: Optional[torch.cuda.amp.GradScaler] = None) -> Tuple[float, float]:
    """
    Train the model for one epoch.

    Args:
        model: The neural network model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        scaler: Gradient scaler for mixed precision (optional)

    Returns:
        Tuple of (average loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in tqdm(train_loader, desc="Training", leave=False):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        # Mixed precision training
        if scaler:
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def validate_epoch(model: nn.Module, val_loader: DataLoader, criterion: nn.Module,
                   device: torch.device) -> Tuple[float, float]:
    """
    Validate the model for one epoch.

    Args:
        model: The neural network model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to validate on

    Returns:
        Tuple of (average loss, accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc="Validating", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(val_loader.dataset)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer, scheduler: Optional[object],
                   epoch: int, loss: float, accuracy: float, checkpoint_path: str) -> None:
    """
    Save model checkpoint.

    Args:
        model: The model to save
        optimizer: The optimizer state
        scheduler: The scheduler state (optional)
        epoch: Current epoch
        loss: Validation loss
        accuracy: Validation accuracy
        checkpoint_path: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy,
        'timestamp': datetime.now().isoformat()
    }

    if scheduler:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()

    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(model: nn.Module, optimizer: optim.Optimizer, scheduler: Optional[object],
                   checkpoint_path: str) -> Tuple[int, float, float]:
    """
    Load model checkpoint.

    Args:
        model: The model to load into
        optimizer: The optimizer to load into
        scheduler: The scheduler to load into (optional)
        checkpoint_path: Path to checkpoint

    Returns:
        Tuple of (epoch, loss, accuracy)
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', 0.0)
    accuracy = checkpoint.get('accuracy', 0.0)

    print(f"Checkpoint loaded from {checkpoint_path} (epoch {epoch})")

    return epoch, loss, accuracy


def train_model(processed_data_dir: str, model_save_path: str, num_epochs: int = 50,
               batch_size: int = 32, learning_rate: float = 1e-4, patience: int = 10,
               use_mixed_precision: bool = True, resume_from_checkpoint: Optional[str] = None) -> Dict:
    """
    Main training function for the deepfake detection model.

    Args:
        processed_data_dir: Path to processed data directory
        model_save_path: Path to save the trained model
        num_epochs: Maximum number of epochs
        batch_size: Batch size for training
        learning_rate: Initial learning rate
        patience: Patience for early stopping
        use_mixed_precision: Whether to use mixed precision training
        resume_from_checkpoint: Path to checkpoint to resume from

    Returns:
        Dictionary with training history and final metrics
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        processed_data_dir, batch_size=batch_size, train_split=0.8, num_workers=0
    )
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # Initialize model
    model = DeepfakeDetector(num_classes=2, pretrained=True)
    model = model.to(device)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    # Early stopping
    early_stopping = EarlyStopping(patience=patience, restore_best_weights=True)

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if use_mixed_precision and torch.cuda.is_available() else None

    # Resume from checkpoint if provided
    start_epoch = 0
    if resume_from_checkpoint:
        start_epoch, _, _ = load_checkpoint(model, optimizer, scheduler, resume_from_checkpoint)

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'learning_rates': []
    }

    best_accuracy = 0.0

    print("Starting training...")
    for epoch in range(start_epoch, num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        print(".4f")

        # Validate
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
        print(".4f")

        # Update learning rate
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rates'].append(current_lr)

        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Save best model
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"Best model saved with accuracy: {best_accuracy:.2f}%")

        # Save checkpoint
        checkpoint_path = model_save_path.replace('.pth', f'_checkpoint_epoch_{epoch+1}.pth')
        save_checkpoint(model, optimizer, scheduler, epoch+1, val_loss, val_acc, checkpoint_path)

        # Early stopping
        if early_stopping(val_loss, model):
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break

    # Load best model
    model.load_state_dict(torch.load(model_save_path))
    model.eval()

    # Final evaluation
    final_val_loss, final_val_acc = validate_epoch(model, val_loader, criterion, device)
    print(".4f")

    # Save training history
    history_path = model_save_path.replace('.pth', '_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    return {
        'final_accuracy': final_val_acc,
        'final_loss': final_val_loss,
        'best_accuracy': best_accuracy,
        'epochs_trained': epoch + 1,
        'history': history
    }


def main():
    """Main function to run training from command line."""
    parser = argparse.ArgumentParser(description='Train Deepfake Detection Model')
    parser.add_argument('--data_dir', type=str, default='./processed',
                       help='Path to processed data directory')
    parser.add_argument('--model_path', type=str, default='./models/deepfake_efficientnet_b0.pth',
                       help='Path to save trained model')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Maximum number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Initial learning rate')
    parser.add_argument('--patience', type=int, default=10,
                       help='Patience for early stopping')
    parser.add_argument('--no_mixed_precision', action='store_true',
                       help='Disable mixed precision training')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training from')

    args = parser.parse_args()

    # Create models directory
    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)

    # Train the model
    results = train_model(
        processed_data_dir=args.data_dir,
        model_save_path=args.model_path,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
        use_mixed_precision=not args.no_mixed_precision,
        resume_from_checkpoint=args.resume
    )

    print("\nTraining completed!")
    print(f"Final validation accuracy: {results['final_accuracy']:.2f}%")
    print(f"Best validation accuracy: {results['best_accuracy']:.2f}%")


if __name__ == '__main__':
    main()