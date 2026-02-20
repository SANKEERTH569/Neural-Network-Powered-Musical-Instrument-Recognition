"""
Evaluation and prediction module
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.data_loader import NSynthDataLoader, normalize_features


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model on test data
    
    Args:
        model: Trained Keras model
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Predictions and evaluation metrics
    """
    print("="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Predict
    y_pred_probs = model.predict(X_test, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Calculate accuracy
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    
    return y_pred, y_pred_probs


def plot_confusion_matrix(y_true, y_pred, save_path='confusion_matrix.png'):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=config.INSTRUMENT_FAMILIES,
                yticklabels=config.INSTRUMENT_FAMILIES,
                cbar_kws={'label': 'Count'})
    
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nConfusion matrix saved to {save_path}")
    plt.close()


def print_classification_report(y_true, y_pred):
    """
    Print detailed classification report
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    """
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    
    report = classification_report(
        y_true, y_pred,
        target_names=config.INSTRUMENT_FAMILIES,
        digits=4
    )
    print(report)


def plot_prediction_examples(model, X_test, y_test, num_examples=5, save_path='predictions.png'):
    """
    Visualize prediction examples
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        num_examples: Number of examples to show
        save_path: Path to save plot
    """
    # Random samples
    indices = np.random.choice(len(X_test), num_examples, replace=False)
    
    fig, axes = plt.subplots(1, num_examples, figsize=(4*num_examples, 4))
    
    for idx, ax in zip(indices, axes):
        # Get prediction
        pred_probs = model.predict(X_test[idx:idx+1], verbose=0)[0]
        pred_class = np.argmax(pred_probs)
        true_class = y_test[idx]
        
        # Plot spectrogram
        spectrogram = X_test[idx, :, :, 0]
        im = ax.imshow(spectrogram, aspect='auto', origin='lower', cmap='viridis')
        
        # Title with prediction
        color = 'green' if pred_class == true_class else 'red'
        ax.set_title(
            f"True: {config.INSTRUMENT_FAMILIES[true_class]}\n"
            f"Pred: {config.INSTRUMENT_FAMILIES[pred_class]}\n"
            f"Conf: {pred_probs[pred_class]:.2%}",
            fontsize=10,
            color=color,
            fontweight='bold'
        )
        ax.set_xlabel('Time')
        ax.set_ylabel('Mel Frequency')
        plt.colorbar(im, ax=ax, label='dB')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Prediction examples saved to {save_path}")
    plt.close()


def predict_single_audio(model, audio_path, data_loader):
    """
    Predict instrument family for a single audio file
    
    Args:
        model: Trained model
        audio_path: Path to audio file
        data_loader: NSynthDataLoader instance
        
    Returns:
        Predicted class and probabilities
    """
    # Extract features
    mel_spec = data_loader.extract_mel_spectrogram(audio_path)
    
    if mel_spec is None:
        return None, None
    
    # Prepare for prediction
    X = mel_spec[np.newaxis, ..., np.newaxis]
    
    # Predict
    pred_probs = model.predict(X, verbose=0)[0]
    pred_class = np.argmax(pred_probs)
    
    print(f"\nPrediction for: {os.path.basename(audio_path)}")
    print(f"Predicted Instrument: {config.INSTRUMENT_FAMILIES[pred_class]}")
    print(f"Confidence: {pred_probs[pred_class]:.2%}")
    print("\nTop 3 predictions:")
    
    top3_indices = np.argsort(pred_probs)[-3:][::-1]
    for idx in top3_indices:
        print(f"  {config.INSTRUMENT_FAMILIES[idx]}: {pred_probs[idx]:.2%}")
    
    return pred_class, pred_probs


def evaluate_test_set(model_path, max_samples=1000):
    """
    Load model and evaluate on test set
    
    Args:
        model_path: Path to saved model
        max_samples: Maximum test samples to use
    """
    print("Loading model...")
    model = tf.keras.models.load_model(model_path)
    print(f"Model loaded from {model_path}\n")
    
    # Load test data
    print("Loading test data...")
    test_loader = NSynthDataLoader(train=False, max_samples=max_samples)
    X_test, y_test = test_loader.prepare_data()
    
    # Normalize (using test statistics for simplicity)
    X_test = normalize_features(X_test)
    
    # Evaluate
    y_pred, y_pred_probs = evaluate_model(model, X_test, y_test)
    
    # Print report
    print_classification_report(y_test, y_pred)
    
    # Plot confusion matrix
    cm_path = os.path.join(config.MODEL_DIR, 'confusion_matrix.png')
    plot_confusion_matrix(y_test, y_pred, cm_path)
    
    # Plot prediction examples
    pred_path = os.path.join(config.MODEL_DIR, 'prediction_examples.png')
    plot_prediction_examples(model, X_test, y_test, num_examples=5, save_path=pred_path)
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETED!")
    print("="*60)


if __name__ == "__main__":
    # Example: Evaluate latest model
    import glob
    
    model_files = glob.glob(os.path.join(config.MODEL_DIR, '*.h5'))
    if model_files:
        latest_model = max(model_files, key=os.path.getctime)
        print(f"Evaluating model: {latest_model}\n")
        evaluate_test_set(latest_model)
    else:
        print("No trained models found. Please train a model first.")
