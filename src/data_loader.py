"""
Data loader and preprocessor for NSynth dataset
"""
import json
import os
import numpy as np
import librosa
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import config

class NSynthDataLoader:
    def __init__(self, train=True, max_samples=None):
        """
        Initialize NSynth data loader
        
        Args:
            train: Whether to load training or test data
            max_samples: Maximum samples per class (None for all)
        """
        self.train = train
        self.max_samples = max_samples
        self.json_path = config.TRAIN_JSON if train else config.TEST_JSON
        self.audio_dir = config.TRAIN_AUDIO_DIR if train else config.TEST_AUDIO_DIR
        
        # Load metadata
        print(f"Loading metadata from {self.json_path}...")
        with open(self.json_path, 'r') as f:
            self.metadata = json.load(f)
        
        print(f"Total samples in dataset: {len(self.metadata)}")
        
    def filter_by_instrument_family(self):
        """Filter samples by instrument family and balance classes"""
        filtered_data = {family: [] for family in config.INSTRUMENT_FAMILIES}
        
        for note_str, attributes in self.metadata.items():
            family = attributes['instrument_family_str']
            if family in config.INSTRUMENT_FAMILIES:
                filtered_data[family].append({
                    'note_str': note_str,
                    'attributes': attributes
                })
        
        # Balance classes
        if self.max_samples:
            for family in filtered_data:
                if len(filtered_data[family]) > self.max_samples:
                    np.random.seed(config.RANDOM_SEED)
                    indices = np.random.choice(len(filtered_data[family]), 
                                             self.max_samples, 
                                             replace=False)
                    filtered_data[family] = [filtered_data[family][i] for i in indices]
        
        # Print distribution
        print("\nClass distribution:")
        for family, samples in filtered_data.items():
            print(f"  {family}: {len(samples)} samples")
        
        return filtered_data
    
    def extract_mel_spectrogram(self, audio_path):
        """
        Extract mel-spectrogram from audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Mel-spectrogram as numpy array
        """
        try:
            # Load audio
            y, sr = librosa.load(audio_path, sr=config.SAMPLE_RATE, 
                               duration=config.DURATION)
            
            # Compute mel-spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=y, 
                sr=sr,
                n_mels=config.N_MELS,
                n_fft=config.N_FFT,
                hop_length=config.HOP_LENGTH
            )
            
            # Convert to log scale (dB)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Ensure fixed time dimension
            if mel_spec_db.shape[1] < config.MAX_TIME_STEPS:
                # Pad if too short
                pad_width = config.MAX_TIME_STEPS - mel_spec_db.shape[1]
                mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), 
                                    mode='constant', constant_values=-80)
            else:
                # Truncate if too long
                mel_spec_db = mel_spec_db[:, :config.MAX_TIME_STEPS]
            
            return mel_spec_db
        
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return None
    
    def prepare_data(self):
        """
        Prepare dataset with features and labels
        
        Returns:
            X: Feature array (spectrograms)
            y: Label array (instrument families)
        """
        filtered_data = self.filter_by_instrument_family()
        
        X = []
        y = []
        
        print("\nExtracting features...")
        for family_idx, (family, samples) in enumerate(filtered_data.items()):
            print(f"Processing {family}...")
            
            for sample in tqdm(samples, desc=f"  {family}"):
                note_str = sample['note_str']
                audio_path = os.path.join(self.audio_dir, f"{note_str}.wav")
                
                if os.path.exists(audio_path):
                    mel_spec = self.extract_mel_spectrogram(audio_path)
                    if mel_spec is not None:
                        X.append(mel_spec)
                        y.append(family_idx)
        
        X = np.array(X)
        y = np.array(y)
        
        # Add channel dimension for CNN (H, W, C)
        X = X[..., np.newaxis]
        
        print(f"\nFeature shape: {X.shape}")
        print(f"Label shape: {y.shape}")
        print(f"Feature range: [{X.min():.2f}, {X.max():.2f}]")
        
        return X, y
    
    def get_train_val_split(self, X, y, val_split=config.VALIDATION_SPLIT):
        """Split data into training and validation sets"""
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, 
            test_size=val_split,
            random_state=config.RANDOM_SEED,
            stratify=y
        )
        
        print(f"\nTrain samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        
        return X_train, X_val, y_train, y_val


def normalize_features(X_train, X_val=None, X_test=None):
    """
    Normalize features to zero mean and unit variance
    
    Args:
        X_train: Training features
        X_val: Validation features (optional)
        X_test: Test features (optional)
        
    Returns:
        Normalized features
    """
    mean = X_train.mean()
    std = X_train.std()
    
    X_train_norm = (X_train - mean) / (std + 1e-8)
    
    result = [X_train_norm]
    
    if X_val is not None:
        X_val_norm = (X_val - mean) / (std + 1e-8)
        result.append(X_val_norm)
    
    if X_test is not None:
        X_test_norm = (X_test - mean) / (std + 1e-8)
        result.append(X_test_norm)
    
    return tuple(result) if len(result) > 1 else result[0]
