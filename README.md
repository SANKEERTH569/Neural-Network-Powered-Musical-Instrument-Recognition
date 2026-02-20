# CNN-Based Music Instrument Recognition System

A deep learning project for automatic musical instrument classification using the NSynth dataset and Convolutional Neural Networks (CNN).

## Project Overview

This system classifies audio signals into 11 instrument families using mel-spectrograms as input features to a CNN model.

### Instrument Families
- Bass
- Brass
- Flute
- Guitar
- Keyboard
- Mallet
- Organ
- Reed
- String
- Synth Lead
- Vocal

## Dataset

**NSynth Dataset** - A large-scale audio dataset with ~300k musical notes from 1000+ instruments
- Sample rate: 16kHz
- Audio format: WAV
- Duration: 4 seconds per sample
- Metadata: JSON files with instrument families, pitches, velocities

## Project Structure

```
insut/
├── config.py                 # Configuration parameters
├── requirements.txt          # Python dependencies
├── Untitled.ipynb           # Main notebook with complete workflow
├── src/
│   ├── data_loader.py       # Data loading and preprocessing
│   ├── model.py             # CNN model architecture
│   ├── train.py             # Training script
│   └── evaluate.py          # Evaluation and prediction
├── models/                  # Saved models
├── checkpoints/             # Training checkpoints
├── nsynth-train.jsonwav/    # Training dataset
└── nsynth-test.jsonwav/     # Test dataset
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Requirements
- TensorFlow >= 2.13.0
- librosa >= 0.10.0
- numpy >= 1.24.0
- pandas >= 2.0.0
- matplotlib >= 3.7.0
- scikit-learn >= 1.3.0
- seaborn >= 0.12.0

## Model Architecture

**CNN with 4 Convolutional Blocks:**
- Input: Mel-spectrogram (128 x 128 x 1)
- 4 Conv2D layers (32, 64, 128, 256 filters)
- Batch Normalization + ReLU + MaxPooling + Dropout
- Global Average Pooling
- 2 Dense layers (512, 256 units)
- Softmax output (11 classes)

**Training Features:**
- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy
- Callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
- Data augmentation ready

## Usage

### Option 1: Using the Notebook (Recommended)

Open `Untitled.ipynb` in Jupyter or VS Code and run all cells to:
1. Load and visualize data
2. Train the model
3. Evaluate performance
4. Visualize results

### Option 2: Using Python Scripts

**Train a model:**
```python
python src/train.py
```

**Evaluate on test set:**
```python
python src/evaluate.py
```

**Custom training:**
```python
from src.train import train_model

# Train with custom parameters
model, history = train_model(
    max_samples_per_class=1000,
    epochs=50,
    batch_size=32
)
```

**Make predictions:**
```python
import tensorflow as tf
from src.data_loader import NSynthDataLoader
from src.evaluate import predict_single_audio

# Load model
model = tf.keras.models.load_model('models/instrument_cnn_model.h5')

# Predict
data_loader = NSynthDataLoader(train=False)
pred_class, probs = predict_single_audio(model, 'path/to/audio.wav', data_loader)
```

## Results

The model achieves competitive accuracy on instrument family classification:
- Mel-spectrogram features capture time-frequency patterns
- CNN learns hierarchical representations
- Confusion matrix shows per-class performance
- Best performance on distinct instrument families (e.g., organ, keyboard)

## Configuration

Edit `config.py` to customize:
- Audio parameters (sample rate, mel bins, FFT size)
- Model hyperparameters (learning rate, batch size, epochs)
- Data loading (max samples per class, validation split)
- File paths

## Features

✅ Complete data pipeline for NSynth dataset  
✅ Mel-spectrogram feature extraction  
✅ CNN model with batch normalization and dropout  
✅ Training with callbacks (checkpointing, early stopping)  
✅ Comprehensive evaluation (accuracy, confusion matrix, classification report)  
✅ Visualization tools for spectrograms and predictions  
✅ Modular and extensible code structure  

## Future Improvements

- [ ] Data augmentation (SpecAugment, time/frequency masking)
- [ ] Advanced architectures (ResNet, VGG, Transformers)
- [ ] Transfer learning from pre-trained audio models
- [ ] Real-time audio classification
- [ ] Web interface for demo
- [ ] Multi-label classification (instrument + source type)

## References

- NSynth Dataset: [https://magenta.tensorflow.org/datasets/nsynth](https://magenta.tensorflow.org/datasets/nsynth)
- Paper: "NSynth: Neural Audio Synthesis" (Engel et al., 2017)
- Mel-spectrograms for audio classification

## License

This project is for educational purposes. NSynth dataset follows the Creative Commons license.

## Authors

Built using TensorFlow, librosa, and scikit-learn.
