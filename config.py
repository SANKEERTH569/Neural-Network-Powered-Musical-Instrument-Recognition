"""
Configuration file for NSynth Instrument Recognition
"""
import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_DATA_DIR = os.path.join(PROJECT_ROOT, 'nsynth-train.jsonwav/nsynth-train')
TEST_DATA_DIR = os.path.join(PROJECT_ROOT, 'nsynth-test.jsonwav/nsynth-test')
TRAIN_AUDIO_DIR = os.path.join(TRAIN_DATA_DIR, 'audio')
TEST_AUDIO_DIR = os.path.join(TEST_DATA_DIR, 'audio')
TRAIN_JSON = os.path.join(TRAIN_DATA_DIR, 'examples.json')
TEST_JSON = os.path.join(TEST_DATA_DIR, 'examples.json')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')

# Audio parameters
SAMPLE_RATE = 16000
DURATION = 4.0  # seconds
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
MAX_TIME_STEPS = 128  # Fixed length for CNN input

# Model parameters
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2

# Instrument families (classes)
INSTRUMENT_FAMILIES = [
    'bass',
    'brass',
    'flute',
    'guitar',
    'keyboard',
    'mallet',
    'organ',
    'reed',
    'string',
    'synth_lead',
    'vocal'
]

NUM_CLASSES = len(INSTRUMENT_FAMILIES)

# Data loading
MAX_SAMPLES_PER_CLASS = 5000  # Limit samples for faster training
RANDOM_SEED = 42
