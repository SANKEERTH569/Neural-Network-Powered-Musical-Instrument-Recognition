"""
Data augmentation techniques for audio spectrograms
Implements SpecAugment and other audio augmentation methods
"""
import numpy as np
import librosa


class AudioAugmenter:
    """Audio data augmentation for spectrograms"""
    
    def __init__(self, time_mask_param=20, freq_mask_param=20, num_masks=2):
        """
        Initialize augmenter
        
        Args:
            time_mask_param: Maximum time mask width
            freq_mask_param: Maximum frequency mask width
            num_masks: Number of masks to apply
        """
        self.time_mask_param = time_mask_param
        self.freq_mask_param = freq_mask_param
        self.num_masks = num_masks
    
    def time_mask(self, spectrogram, num_masks=None):
        """
        Apply time masking to spectrogram (SpecAugment)
        
        Args:
            spectrogram: Input spectrogram (freq, time)
            num_masks: Number of masks to apply
            
        Returns:
            Masked spectrogram
        """
        spec = spectrogram.copy()
        num_masks = num_masks or self.num_masks
        
        for _ in range(num_masks):
            t = np.random.randint(0, self.time_mask_param)
            t0 = np.random.randint(0, spec.shape[1] - t)
            spec[:, t0:t0+t] = spec.mean()
        
        return spec
    
    def freq_mask(self, spectrogram, num_masks=None):
        """
        Apply frequency masking to spectrogram (SpecAugment)
        
        Args:
            spectrogram: Input spectrogram (freq, time)
            num_masks: Number of masks to apply
            
        Returns:
            Masked spectrogram
        """
        spec = spectrogram.copy()
        num_masks = num_masks or self.num_masks
        
        for _ in range(num_masks):
            f = np.random.randint(0, self.freq_mask_param)
            f0 = np.random.randint(0, spec.shape[0] - f)
            spec[f0:f0+f, :] = spec.mean()
        
        return spec
    
    def spec_augment(self, spectrogram):
        """
        Apply SpecAugment (both time and frequency masking)
        
        Args:
            spectrogram: Input spectrogram (freq, time)
            
        Returns:
            Augmented spectrogram
        """
        spec = self.time_mask(spectrogram)
        spec = self.freq_mask(spec)
        return spec
    
    def time_shift(self, spectrogram, shift_max=10):
        """
        Shift spectrogram in time dimension
        
        Args:
            spectrogram: Input spectrogram (freq, time)
            shift_max: Maximum shift in frames
            
        Returns:
            Shifted spectrogram
        """
        shift = np.random.randint(-shift_max, shift_max)
        return np.roll(spectrogram, shift, axis=1)
    
    def add_noise(self, spectrogram, noise_level=0.005):
        """
        Add Gaussian noise to spectrogram
        
        Args:
            spectrogram: Input spectrogram
            noise_level: Standard deviation of noise
            
        Returns:
            Noisy spectrogram
        """
        noise = np.random.normal(0, noise_level, spectrogram.shape)
        return spectrogram + noise
    
    def augment_batch(self, batch, augment_prob=0.5):
        """
        Apply random augmentation to a batch
        
        Args:
            batch: Batch of spectrograms (N, freq, time, channels)
            augment_prob: Probability of applying augmentation
            
        Returns:
            Augmented batch
        """
        augmented = batch.copy()
        
        for i in range(len(batch)):
            if np.random.random() < augment_prob:
                # Remove channel dimension
                spec = batch[i, :, :, 0]
                
                # Randomly choose augmentation
                aug_type = np.random.choice(['spec_augment', 'time_shift', 'noise', 'none'])
                
                if aug_type == 'spec_augment':
                    spec = self.spec_augment(spec)
                elif aug_type == 'time_shift':
                    spec = self.time_shift(spec)
                elif aug_type == 'noise':
                    spec = self.add_noise(spec)
                
                # Restore channel dimension
                augmented[i, :, :, 0] = spec
        
        return augmented


def pitch_shift_audio(audio, sr, n_steps=2):
    """
    Pitch shift audio signal
    
    Args:
        audio: Audio signal
        sr: Sample rate
        n_steps: Number of semitones to shift
        
    Returns:
        Pitch-shifted audio
    """
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)


def time_stretch_audio(audio, rate=1.1):
    """
    Time stretch audio signal
    
    Args:
        audio: Audio signal
        rate: Stretch factor (>1 speeds up, <1 slows down)
        
    Returns:
        Time-stretched audio
    """
    return librosa.effects.time_stretch(audio, rate=rate)


def get_augmentation_pipeline():
    """
    Get configured augmentation pipeline
    
    Returns:
        AudioAugmenter instance with default settings
    """
    return AudioAugmenter(
        time_mask_param=20,
        freq_mask_param=10,
        num_masks=2
    )

