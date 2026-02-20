"""
Comprehensive test set evaluation
Includes detailed metrics, per-class analysis, and error analysis
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, precision_recall_fscore_support,
    roc_curve, auc, roc_auc_score
)
from scipy.special import softmax
import config


def evaluate_on_test_set(model, X_test, y_test, instrument_families):
    """
    Comprehensive evaluation on test set
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        instrument_families: List of class names
        
    Returns:
        Dictionary with all evaluation metrics
    """
    print("=" * 80)
    print("TEST SET EVALUATION")
    print("=" * 80)
    
    # Get predictions
    y_pred_probs = model.predict(X_test, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Overall metrics
    test_acc = accuracy_score(y_test, y_pred)
    test_loss = -np.mean(np.log(y_pred_probs[np.arange(len(y_test)), y_test] + 1e-10))
    
    print(f"\nOverall Test Accuracy: {test_acc:.4f}")
    print(f"Overall Test Loss: {test_loss:.4f}")
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average=None, labels=range(len(instrument_families))
    )
    
    # Create detailed metrics dataframe
    metrics_df = pd.DataFrame({
        'Instrument': instrument_families,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Support': support,
        'Accuracy': [
            np.sum((y_test == i) & (y_pred == i)) / np.sum(y_test == i) 
            if np.sum(y_test == i) > 0 else 0
            for i in range(len(instrument_families))
        ]
    })
    
    print("\n" + "=" * 80)
    print("PER-CLASS METRICS")
    print("=" * 80)
    print(metrics_df.to_string(index=False))
    
    # Macro and weighted averages
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='macro'
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted'
    )
    
    print("\n" + "=" * 80)
    print("AVERAGE METRICS")
    print("=" * 80)
    print(f"Macro Precision:    {macro_precision:.4f}")
    print(f"Macro Recall:       {macro_recall:.4f}")
    print(f"Macro F1-Score:     {macro_f1:.4f}")
    print(f"\nWeighted Precision: {weighted_precision:.4f}")
    print(f"Weighted Recall:    {weighted_recall:.4f}")
    print(f"Weighted F1-Score:  {weighted_f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Top-k accuracy
    top_3_acc = compute_top_k_accuracy(y_pred_probs, y_test, k=3)
    top_5_acc = compute_top_k_accuracy(y_pred_probs, y_test, k=5)
    
    print("\n" + "=" * 80)
    print("TOP-K ACCURACY")
    print("=" * 80)
    print(f"Top-1 Accuracy: {test_acc:.4f}")
    print(f"Top-3 Accuracy: {top_3_acc:.4f}")
    print(f"Top-5 Accuracy: {top_5_acc:.4f}")
    
    return {
        'accuracy': test_acc,
        'loss': test_loss,
        'predictions': y_pred,
        'probabilities': y_pred_probs,
        'confusion_matrix': cm,
        'metrics_df': metrics_df,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'top_3_accuracy': top_3_acc,
        'top_5_accuracy': top_5_acc
    }


def compute_top_k_accuracy(y_pred_probs, y_true, k=3):
    """
    Compute top-k accuracy
    
    Args:
        y_pred_probs: Prediction probabilities (N, num_classes)
        y_true: True labels (N,)
        k: k for top-k
        
    Returns:
        Top-k accuracy
    """
    top_k_preds = np.argsort(y_pred_probs, axis=1)[:, -k:]
    correct = np.sum([y_true[i] in top_k_preds[i] for i in range(len(y_true))])
    return correct / len(y_true)


def analyze_errors(y_true, y_pred, y_pred_probs, instrument_families):
    """
    Detailed error analysis
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_probs: Prediction probabilities
        instrument_families: List of class names
        
    Returns:
        Error analysis dictionary
    """
    print("\n" + "=" * 80)
    print("ERROR ANALYSIS")
    print("=" * 80)
    
    # Find misclassified samples
    errors_idx = np.where(y_true != y_pred)[0]
    correct_idx = np.where(y_true == y_pred)[0]
    
    print(f"\nTotal samples: {len(y_true)}")
    print(f"Correct predictions: {len(correct_idx)} ({100*len(correct_idx)/len(y_true):.2f}%)")
    print(f"Errors: {len(errors_idx)} ({100*len(errors_idx)/len(y_true):.2f}%)")
    
    # Confidence analysis
    correct_confidences = y_pred_probs[correct_idx, y_pred[correct_idx]]
    error_confidences = y_pred_probs[errors_idx, y_pred[errors_idx]]
    
    print(f"\n Average confidence (correct): {np.mean(correct_confidences):.4f} ± {np.std(correct_confidences):.4f}")
    print(f"Average confidence (errors):  {np.mean(error_confidences):.4f} ± {np.std(error_confidences):.4f}")
    
    # Most confused pairs
    confusion_pairs = {}
    for idx in errors_idx:
        true_label = instrument_families[y_true[idx]]
        pred_label = instrument_families[y_pred[idx]]
        pair = (true_label, pred_label)
        confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
    
    # Sort by frequency
    top_confusions = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:10]
    
    print("\n" + "=" * 80)
    print("TOP 10 CONFUSED PAIRS (True -> Predicted)")
    print("=" * 80)
    for (true_label, pred_label), count in top_confusions:
        percentage = 100 * count / len(errors_idx) if len(errors_idx) > 0 else 0
        print(f"{true_label:15s} -> {pred_label:15s}: {count:4d} ({percentage:5.2f}% of errors)")
    
    return {
        'num_errors': len(errors_idx),
        'error_rate': len(errors_idx) / len(y_true),
        'error_indices': errors_idx,
        'avg_correct_confidence': np.mean(correct_confidences),
        'avg_error_confidence': np.mean(error_confidences),
        'top_confusions': top_confusions
    }


def plot_test_confusion_matrix(cm, instrument_families, save_path='results/test_confusion_matrix.png'):
    """
    Plot confusion matrix for test set
    
    Args:
        cm: Confusion matrix
        instrument_families: List of class names
        save_path: Path to save plot
    """
    plt.figure(figsize=(14, 12))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=instrument_families, yticklabels=instrument_families,
                cbar_kws={'label': 'Proportion'})
    
    plt.title('Test Set Confusion Matrix (Normalized)', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix saved to {save_path}")
    plt.show()


def plot_confidence_distribution(y_pred_probs, y_true, y_pred, save_path='results/confidence_distribution.png'):
    """
    Plot confidence distribution for correct vs incorrect predictions
    
    Args:
        y_pred_probs: Prediction probabilities
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save plot
    """
    # Get max confidence for each prediction
    max_confidences = np.max(y_pred_probs, axis=1)
    
    # Separate correct and incorrect
    correct_mask = y_true == y_pred
    correct_conf = max_confidences[correct_mask]
    incorrect_conf = max_confidences[~correct_mask]
    
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.hist(correct_conf, bins=50, alpha=0.7, label='Correct', color='green', edgecolor='black')
    plt.hist(incorrect_conf, bins=50, alpha=0.7, label='Incorrect', color='red', edgecolor='black')
    plt.xlabel('Prediction Confidence', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Confidence Distribution', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.boxplot([correct_conf, incorrect_conf], labels=['Correct', 'Incorrect'])
    plt.ylabel('Prediction Confidence', fontsize=12)
    plt.title('Confidence Comparison', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confidence distribution saved to {save_path}")
    plt.show()


def plot_per_class_performance(metrics_df, save_path='results/per_class_performance.png'):
    """
    Plot per-class performance metrics
    
    Args:
        metrics_df: DataFrame with per-class metrics
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Precision
    axes[0, 0].barh(metrics_df['Instrument'], metrics_df['Precision'], color='skyblue', edgecolor='black')
    axes[0, 0].set_xlabel('Precision', fontsize=12)
    axes[0, 0].set_title('Precision by Instrument', fontsize=14, fontweight='bold')
    axes[0, 0].grid(alpha=0.3, axis='x')
    axes[0, 0].set_xlim(0, 1)
    
    # Recall
    axes[0, 1].barh(metrics_df['Instrument'], metrics_df['Recall'], color='lightcoral', edgecolor='black')
    axes[0, 1].set_xlabel('Recall', fontsize=12)
    axes[0, 1].set_title('Recall by Instrument', fontsize=14, fontweight='bold')
    axes[0, 1].grid(alpha=0.3, axis='x')
    axes[0, 1].set_xlim(0, 1)
    
    # F1-Score
    axes[1, 0].barh(metrics_df['Instrument'], metrics_df['F1-Score'], color='lightgreen', edgecolor='black')
    axes[1, 0].set_xlabel('F1-Score', fontsize=12)
    axes[1, 0].set_title('F1-Score by Instrument', fontsize=14, fontweight='bold')
    axes[1, 0].grid(alpha=0.3, axis='x')
    axes[1, 0].set_xlim(0, 1)
    
    # Support
    axes[1, 1].barh(metrics_df['Instrument'], metrics_df['Support'], color='wheat', edgecolor='black')
    axes[1, 1].set_xlabel('Number of Samples', fontsize=12)
    axes[1, 1].set_title('Test Set Support', fontsize=14, fontweight='bold')
    axes[1, 1].grid(alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Per-class performance saved to {save_path}")
    plt.show()


def save_test_results(results, model_name='cnn_model', save_dir='results'):
    """
    Save all test results to files
    
    Args:
        results: Dictionary with evaluation results
        model_name: Name of model
        save_dir: Directory to save results
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    # Save metrics to CSV
    metrics_path = f"{save_dir}/{model_name}_test_metrics.csv"
    results['metrics_df'].to_csv(metrics_path, index=False)
    print(f"\nMetrics saved to {metrics_path}")
    
    # Save summary
    summary_path = f"{save_dir}/{model_name}_test_summary.txt"
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write(f"TEST RESULTS: {model_name}\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Overall Test Accuracy: {results['accuracy']:.4f}\n")
        f.write(f"Overall Test Loss: {results['loss']:.4f}\n")
        f.write(f"Macro F1-Score: {results['macro_f1']:.4f}\n")
        f.write(f"Weighted F1-Score: {results['weighted_f1']:.4f}\n")
        f.write(f"Top-3 Accuracy: {results['top_3_accuracy']:.4f}\n")
        f.write(f"Top-5 Accuracy: {results['top_5_accuracy']:.4f}\n\n")
        f.write("=" * 80 + "\n")
        f.write("PER-CLASS METRICS\n")
        f.write("=" * 80 + "\n")
        f.write(results['metrics_df'].to_string(index=False))
    
    print(f"Summary saved to {summary_path}")
