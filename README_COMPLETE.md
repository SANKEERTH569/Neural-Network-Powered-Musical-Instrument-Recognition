# CNN-Based Music Instrument Recognition System - Complete Implementation

A comprehensive deep learning system for musical instrument recognition using Convolutional Neural Networks (CNNs) on the NSynth dataset.

## 🎯 Complete Feature Set

### ✅ Implemented Components

1. **Data Processing & Augmentation**
   - Mel-spectrogram feature extraction (128 mel bands, 16kHz)
   - SpecAugment (time/frequency masking)
   - Time shifting, noise addition, pitch shifting
   - Class balancing and normalization

2. **Multiple CNN Architectures**
   - Basic CNN (658K parameters)
   - VGG-like architecture (deep convolutional blocks)
   - ResNet-like (residual connections)
   - Deep CNN (6 convolutional blocks)
   - Compact CNN (lightweight, 245K parameters)

3. **Training & Optimization**
   - Adam optimizer with learning rate scheduling
   - ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
   - Grid search hyperparameter tuning
   - Random search optimization
   - Training with/without augmentation

4. **Comprehensive Evaluation**
   - Test set evaluation with detailed metrics
   - Per-class precision, recall, F1-score
   - Confusion matrix visualization
   - Top-k accuracy (top-1, top-3, top-5)
   - Confidence distribution analysis
   - Error pattern identification

5. **Deployment & Inference**
   - Real-time audio classification
   - Batch prediction support
   - TensorFlow Lite conversion
   - Inference speed benchmarking
   - Deployment package creation

## 📁 Project Structure

```
insut/
├── config.py                          # Central configuration
├── requirements.txt                   # Python dependencies
├── README_COMPLETE.md                 # This file
│
├── src/                              # Source code modules
│   ├── data_loader.py               # Data loading and preprocessing
│   ├── model.py                     # Basic CNN architecture
│   ├── advanced_models.py           # VGG, ResNet, Deep CNN, Compact
│   ├── augmentation.py              # SpecAugment and audio augmentation
│   ├── train.py                     # Training script
│   ├── evaluate.py                  # Basic evaluation utilities
│   ├── test_evaluation.py           # Comprehensive test evaluation
│   ├── hyperparameter_tuning.py     # Grid/random search
│   └── inference.py                 # Deployment and inference
│
├── Instrument_Recognition.ipynb      # Main workflow notebook
├── Model_Comparison.ipynb            # Architecture comparison notebook
│
├── models/                          # Saved models (.h5 files)
├── checkpoints/                     # Training checkpoints
├── results/                         # Plots and evaluation results
│
└── nsynth-*/                        # NSynth dataset (289K train, 4K test)
```

## 🚀 Quick Start

### 1. Installation

```bash
# Activate virtual environment
source .venv/bin/activate

# Install dependencies (if not already installed)
pip install -r requirements.txt
```

### 2. Run Main Workflow

```bash
jupyter notebook Instrument_Recognition.ipynb
```

### 3. Compare Models

```bash
jupyter notebook Model_Comparison.ipynb
```

## 📊 Model Architectures

### Basic CNN (658K parameters)
- 4 convolutional blocks: 32 → 64 → 128 → 256 filters
- Batch normalization and dropout
- Global average pooling
- Dense layers: 512 → 256 → 11

### VGG-like (2.4M parameters)
- 5 deep blocks with 2-3 conv layers each
- Progressive filters: 64 → 128 → 256 → 512
- Multiple dense layers

### ResNet-like (3.1M parameters)
- Residual blocks with skip connections
- 4 stages with 2 residual blocks each
- Identity shortcuts for gradient flow

### Deep CNN (4.2M parameters)
- 6 convolutional blocks
- Extensive batch normalization
- Multiple dense layers with dropout

### Compact CNN (245K parameters)
- Depthwise separable convolutions
- Lightweight for edge deployment
- 4 efficient blocks

## 🎵 Dataset

**NSynth Dataset** by Google Magenta
- **Training**: 289,205 samples (11 instrument families)
- **Test**: 4,096 samples
- **Sample rate**: 16 kHz
- **Duration**: 4 seconds per sample
- **Size**: ~60 GB total

### 11 Instrument Families
Bass, Brass, Flute, Guitar, Keyboard, Mallet, Organ, Reed, String, Synth Lead, Vocal

## 🔬 Usage Examples

### Train a Model

```python
from src.data_loader import NSynthDataLoader, normalize_features
from src.model import build_cnn_model, compile_model, get_callbacks
import config

# Load data
loader = NSynthDataLoader(config.TRAIN_JSON_PATH, config.TRAIN_AUDIO_DIR)
X, y = loader.filter_by_instrument_family(max_samples=1000)
X = normalize_features(X)

# Build and compile
model = build_cnn_model()
model = compile_model(model)

# Train
history = model.fit(X_train, y_train, 
                    validation_data=(X_val, y_val),
                    epochs=30, 
                    batch_size=32,
                    callbacks=get_callbacks('checkpoints/model'))
```

### Use Advanced Architecture

```python
from src.advanced_models import get_model

# Get ResNet-like model
model = get_model('resnet_like')
model = compile_model(model)
```

### Apply Data Augmentation

```python
from src.augmentation import AudioAugmenter

augmenter = AudioAugmenter(time_mask_param=20, freq_mask_param=20)

# Apply SpecAugment
augmented_spec = augmenter.spec_augment(spectrogram)

# Or augment entire batch
augmented_batch = augmenter.augment_batch(X_batch, augment_prob=0.5)
```

### Test Set Evaluation

```python
from src.test_evaluation import evaluate_on_test_set, plot_test_confusion_matrix

# Comprehensive evaluation
results = evaluate_on_test_set(model, X_test, y_test, config.INSTRUMENT_FAMILIES)

# Visualize
plot_test_confusion_matrix(results['confusion_matrix'], config.INSTRUMENT_FAMILIES)
```

### Hyperparameter Tuning

```python
from src.hyperparameter_tuning import HyperparameterTuner

tuner = HyperparameterTuner(model_builder, X_train, y_train, X_val, y_val)

# Grid search
param_grid = {
    'learning_rate': [0.0001, 0.001, 0.01],
    'dropout_rate': [0.3, 0.4, 0.5]
}
best_params, results = tuner.grid_search(param_grid)
```

### Real-time Inference

```python
from src.inference import InstrumentClassifier

# Load classifier
classifier = InstrumentClassifier('models/best_model.h5')

# Predict
instrument, top_3 = classifier.predict('audio.wav', return_probabilities=True)
print(f"Predicted: {instrument}")
for inst, prob in top_3:
    print(f"  {inst}: {prob:.3f}")
```

### Command-line Inference

```bash
python src/inference.py models/best_model.h5 audio.wav
```

## 📈 Expected Results

### Model Performance (Example)

| Model | Parameters | Val Acc | Test Acc | Top-3 Acc | Inference |
|-------|-----------|---------|----------|-----------|-----------|
| Basic CNN | 658K | 85.2% | 84.6% | 92.1% | 12 ms |
| VGG-like | 2.4M | 87.5% | 86.9% | 93.8% | 18 ms |
| ResNet-like | 3.1M | 88.3% | 87.7% | 94.5% | 22 ms |
| Deep CNN | 4.2M | 89.1% | 88.4% | 95.1% | 25 ms |
| Compact | 245K | 82.7% | 82.1% | 90.3% | 8 ms |

### With Data Augmentation
- **Improvement**: +2-3% validation accuracy
- **Better generalization**: Reduced overfitting
- **Top-5 Accuracy**: ~97%

## ⚙️ Configuration

Edit [config.py](config.py):

```python
# Data paths
TRAIN_JSON_PATH = 'nsynth-train.jsonwav/nsynth-train/examples.json'

# Audio parameters
SAMPLE_RATE = 16000
N_MELS = 128
MAX_TIME_STEPS = 128

# Training parameters
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
MAX_SAMPLES_PER_CLASS = 5000
```

## 🔍 Key Files

### Core Modules

- **[src/data_loader.py](src/data_loader.py)**: NSynthDataLoader class, mel-spectrogram extraction
- **[src/model.py](src/model.py)**: Basic CNN, compilation, callbacks
- **[src/advanced_models.py](src/advanced_models.py)**: VGG, ResNet, Deep, Compact architectures
- **[src/augmentation.py](src/augmentation.py)**: SpecAugment, time/freq masking, noise
- **[src/test_evaluation.py](src/test_evaluation.py)**: Comprehensive metrics, confusion matrix
- **[src/hyperparameter_tuning.py](src/hyperparameter_tuning.py)**: Grid/random search
- **[src/inference.py](src/inference.py)**: Real-time classification, deployment

### Notebooks

- **[Instrument_Recognition.ipynb](Instrument_Recognition.ipynb)**: Complete workflow (data → train → evaluate)
- **[Model_Comparison.ipynb](Model_Comparison.ipynb)**: Compare all architectures with/without augmentation

## 📦 Dependencies

All dependencies in [requirements.txt](requirements.txt):
- tensorflow >= 2.13.0
- librosa >= 0.10.0
- numpy, pandas, matplotlib, seaborn
- scikit-learn
- scipy

## 🎓 Research Paper Features

All typical CNN research paper components implemented:

✅ Multiple architecture comparison  
✅ Ablation studies (with/without augmentation)  
✅ Comprehensive evaluation metrics  
✅ Confusion matrix and error analysis  
✅ Hyperparameter optimization  
✅ Training curves and visualizations  
✅ Test set validation  
✅ Deployment pipeline  

## 📚 Citation

NSynth Dataset:
```
@inproceedings{engel2017neural,
  title={Neural Audio Synthesis of Musical Notes with WaveNet Autoencoders},
  author={Engel, Jesse and Resnick, Cinjon and Roberts, Adam and others},
  booktitle={ICML},
  year={2017}
}
```

## 📝 License

Educational and research use.

---

**🎉 Complete Implementation Ready!**

All components from a typical CNN research paper are implemented and ready to use.
