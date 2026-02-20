"""
Training script for Instrument Recognition CNN
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.data_loader import NSynthDataLoader, normalize_features
from src.model import build_cnn_model, compile_model, get_callbacks, print_model_summary


def plot_training_history(history, save_path='training_history.png'):
    """
    Plot training and validation metrics
    
    Args:
        history: Keras training history
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}")
    plt.close()


def train_model(max_samples_per_class=None, epochs=None, batch_size=None):
    """
    Main training function
    
    Args:
        max_samples_per_class: Maximum samples per class (None for all)
        epochs: Number of training epochs
        batch_size: Batch size
    """
    # Set parameters
    max_samples = max_samples_per_class or config.MAX_SAMPLES_PER_CLASS
    epochs = epochs or config.EPOCHS
    batch_size = batch_size or config.BATCH_SIZE
    
    print("="*60)
    print("INSTRUMENT RECOGNITION CNN TRAINING")
    print("="*60)
    print(f"Max samples per class: {max_samples}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {config.LEARNING_RATE}")
    print("="*60 + "\n")
    
    # Load and prepare data
    print("STEP 1: Loading training data...")
    data_loader = NSynthDataLoader(train=True, max_samples=max_samples)
    X, y = data_loader.prepare_data()
    
    # Split into train and validation
    print("\nSTEP 2: Splitting data...")
    X_train, X_val, y_train, y_val = data_loader.get_train_val_split(X, y)
    
    # Normalize features
    print("\nSTEP 3: Normalizing features...")
    X_train, X_val = normalize_features(X_train, X_val)
    
    # Build model
    print("\nSTEP 4: Building CNN model...")
    model = build_cnn_model()
    model = compile_model(model)
    print_model_summary(model)
    
    # Prepare callbacks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f'model_best_{timestamp}.h5')
    callbacks = get_callbacks(checkpoint_path)
    
    # Train model
    print("\nSTEP 5: Training model...")
    print("="*60)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    
    # Evaluate final performance
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    
    print(f"\nFinal Training Accuracy: {train_acc*100:.2f}%")
    print(f"Final Validation Accuracy: {val_acc*100:.2f}%")
    
    # Save final model
    final_model_path = os.path.join(config.MODEL_DIR, f'instrument_recognition_model_{timestamp}.h5')
    model.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")
    print(f"Best model checkpoint: {checkpoint_path}")
    
    # Plot training history
    plot_path = os.path.join(config.MODEL_DIR, f'training_history_{timestamp}.png')
    plot_training_history(history, plot_path)
    
    return model, history


if __name__ == "__main__":
    # Train with default parameters
    model, history = train_model()
