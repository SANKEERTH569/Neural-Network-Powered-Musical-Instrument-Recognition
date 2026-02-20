"""
Real-time inference and deployment utilities
For production deployment of trained instrument recognition models
"""
import numpy as np
import librosa
import tensorflow as tf
from tensorflow import keras
import config
import os


class InstrumentClassifier:
    """
    Real-time instrument classification
    """
    
    def __init__(self, model_path, instrument_families=config.INSTRUMENT_FAMILIES):
        """
        Initialize classifier
        
        Args:
            model_path: Path to saved model
            instrument_families: List of instrument class names
        """
        self.model = keras.models.load_model(model_path)
        self.instrument_families = instrument_families
        print(f"Model loaded from {model_path}")
    
    def extract_features(self, audio_path, sr=config.SAMPLE_RATE, 
                        n_mels=config.N_MELS, max_time_steps=config.MAX_TIME_STEPS):
        """
        Extract mel-spectrogram features from audio file
        
        Args:
            audio_path: Path to audio file
            sr: Sample rate
            n_mels: Number of mel bands
            max_time_steps: Maximum time steps
            
        Returns:
            Processed features ready for model input
        """
        # Load audio
        audio, _ = librosa.load(audio_path, sr=sr, duration=4.0)
        
        # Extract mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Resize to fixed shape
        if mel_spec_db.shape[1] < max_time_steps:
            pad_width = max_time_steps - mel_spec_db.shape[1]
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant')
        else:
            mel_spec_db = mel_spec_db[:, :max_time_steps]
        
        # Normalize
        mel_spec_db = (mel_spec_db - mel_spec_db.mean()) / (mel_spec_db.std() + 1e-10)
        
        # Add batch and channel dimensions
        features = mel_spec_db.reshape(1, n_mels, max_time_steps, 1)
        
        return features
    
    def predict(self, audio_path, return_probabilities=False):
        """
        Predict instrument for audio file
        
        Args:
            audio_path: Path to audio file
            return_probabilities: Whether to return class probabilities
            
        Returns:
            Predicted instrument name (and probabilities if requested)
        """
        # Extract features
        features = self.extract_features(audio_path)
        
        # Predict
        predictions = self.model.predict(features, verbose=0)
        predicted_class = np.argmax(predictions[0])
        predicted_instrument = self.instrument_families[predicted_class]
        
        if return_probabilities:
            # Return top 3 predictions
            top_3_idx = np.argsort(predictions[0])[-3:][::-1]
            top_3_probs = predictions[0][top_3_idx]
            top_3_instruments = [self.instrument_families[idx] for idx in top_3_idx]
            
            return predicted_instrument, list(zip(top_3_instruments, top_3_probs))
        
        return predicted_instrument
    
    def predict_batch(self, audio_paths):
        """
        Predict instruments for multiple audio files
        
        Args:
            audio_paths: List of audio file paths
            
        Returns:
            List of predictions
        """
        predictions = []
        for audio_path in audio_paths:
            pred = self.predict(audio_path)
            predictions.append(pred)
        
        return predictions
    
    def predict_with_confidence(self, audio_path, confidence_threshold=0.5):
        """
        Predict with confidence threshold
        
        Args:
            audio_path: Path to audio file
            confidence_threshold: Minimum confidence for prediction
            
        Returns:
            Prediction and confidence, or "uncertain" if below threshold
        """
        features = self.extract_features(audio_path)
        predictions = self.model.predict(features, verbose=0)
        
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        if confidence >= confidence_threshold:
            return self.instrument_families[predicted_class], confidence
        else:
            return "uncertain", confidence


def convert_to_tflite(model_path, output_path='models/instrument_model.tflite'):
    """
    Convert Keras model to TensorFlow Lite for mobile deployment
    
    Args:
        model_path: Path to Keras model
        output_path: Path to save TFLite model
    """
    # Load model
    model = keras.models.load_model(model_path)
    
    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    # Save
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    print(f"TFLite model saved to {output_path}")
    
    # Get model size
    model_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
    print(f"Model size: {model_size:.2f} MB")


def benchmark_inference_speed(classifier, audio_path, num_runs=100):
    """
    Benchmark inference speed
    
    Args:
        classifier: InstrumentClassifier instance
        audio_path: Path to test audio
        num_runs: Number of inference runs
        
    Returns:
        Average inference time
    """
    import time
    
    # Warm up
    for _ in range(10):
        classifier.predict(audio_path)
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.time()
        classifier.predict(audio_path)
        times.append(time.time() - start)
    
    avg_time = np.mean(times)
    std_time = np.std(times)
    
    print("=" * 80)
    print("INFERENCE BENCHMARK")
    print("=" * 80)
    print(f"Number of runs: {num_runs}")
    print(f"Average time: {avg_time*1000:.2f} ± {std_time*1000:.2f} ms")
    print(f"Throughput: {1/avg_time:.2f} predictions/second")
    
    return avg_time


def create_deployment_package(model_path, output_dir='deployment'):
    """
    Create deployment package with model and dependencies
    
    Args:
        model_path: Path to trained model
        output_dir: Output directory for package
    """
    import shutil
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Copy model
    shutil.copy(model_path, f"{output_dir}/model.h5")
    
    # Copy config
    shutil.copy('config.py', f"{output_dir}/config.py")
    
    # Copy inference script
    shutil.copy(__file__, f"{output_dir}/inference.py")
    
    # Create requirements
    requirements = [
        'tensorflow>=2.13.0',
        'librosa>=0.10.0',
        'numpy>=1.24.0'
    ]
    
    with open(f"{output_dir}/requirements.txt", 'w') as f:
        f.write('\n'.join(requirements))
    
    # Create README
    readme = """# Instrument Recognition Deployment

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```python
from inference import InstrumentClassifier

# Load classifier
classifier = InstrumentClassifier('model.h5')

# Predict
instrument = classifier.predict('audio.wav')
print(f"Predicted instrument: {instrument}")

# Predict with probabilities
instrument, top_3 = classifier.predict('audio.wav', return_probabilities=True)
for inst, prob in top_3:
    print(f"{inst}: {prob:.3f}")
```

## API
- `predict(audio_path)`: Predict instrument
- `predict_batch(audio_paths)`: Batch prediction
- `predict_with_confidence(audio_path, threshold)`: Predict with confidence check
"""
    
    with open(f"{output_dir}/README.md", 'w') as f:
        f.write(readme)
    
    print(f"\nDeployment package created in {output_dir}/")
    print("Contents:")
    print("  - model.h5")
    print("  - config.py")
    print("  - inference.py")
    print("  - requirements.txt")
    print("  - README.md")


if __name__ == '__main__':
    # Example usage
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python inference.py <model_path> <audio_path>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    audio_path = sys.argv[2]
    
    # Load classifier
    classifier = InstrumentClassifier(model_path)
    
    # Predict
    instrument, top_3 = classifier.predict(audio_path, return_probabilities=True)
    
    print("=" * 80)
    print("PREDICTION RESULTS")
    print("=" * 80)
    print(f"\nAudio file: {audio_path}")
    print(f"Predicted instrument: {instrument}\n")
    print("Top 3 predictions:")
    for inst, prob in top_3:
        print(f"  {inst:15s}: {prob:.4f} ({prob*100:.2f}%)")
