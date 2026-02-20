"""
Advanced CNN architectures for instrument recognition
Includes ResNet-like, VGG-like, and other deep learning models
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import config


def build_vgg_like_model(input_shape=(config.N_MELS, config.MAX_TIME_STEPS, 1)):
    """
    Build VGG-like model with multiple conv blocks
    
    Architecture:
        - 5 VGG-style blocks with increasing filters
        - Each block: 2-3 conv layers + MaxPooling
        - Dense layers with dropout
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # Block 1
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 4
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(config.NUM_CLASSES, activation='softmax')
    ])
    
    return model


def residual_block(x, filters, kernel_size=(3, 3), stride=1):
    """
    Residual block for ResNet-like architecture
    
    Args:
        x: Input tensor
        filters: Number of filters
        kernel_size: Kernel size
        stride: Stride for convolution
        
    Returns:
        Output tensor with residual connection
    """
    # Shortcut connection
    shortcut = x
    
    # Main path
    x = layers.Conv2D(filters, kernel_size, strides=stride, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    x = layers.Conv2D(filters, kernel_size, padding='same')(x)
    x = layers.BatchNormalization()(x)
    
    # Adjust shortcut if dimensions changed
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1, 1), strides=stride, padding='same')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    
    # Add residual connection
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    
    return x


def build_resnet_like_model(input_shape=(config.N_MELS, config.MAX_TIME_STEPS, 1)):
    """
    Build ResNet-like model with residual connections
    
    Architecture:
        - Initial conv layer
        - Multiple residual blocks with increasing filters
        - Global average pooling
        - Dense output layer
    """
    inputs = layers.Input(shape=input_shape)
    
    # Initial convolution
    x = layers.Conv2D(64, (7, 7), strides=2, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((3, 3), strides=2, padding='same')(x)
    
    # Residual blocks
    x = residual_block(x, 64)
    x = residual_block(x, 64)
    x = layers.Dropout(0.2)(x)
    
    x = residual_block(x, 128, stride=2)
    x = residual_block(x, 128)
    x = layers.Dropout(0.2)(x)
    
    x = residual_block(x, 256, stride=2)
    x = residual_block(x, 256)
    x = layers.Dropout(0.2)(x)
    
    x = residual_block(x, 512, stride=2)
    x = residual_block(x, 512)
    x = layers.Dropout(0.2)(x)
    
    # Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(config.NUM_CLASSES, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    return model


def build_deep_cnn_model(input_shape=(config.N_MELS, config.MAX_TIME_STEPS, 1)):
    """
    Build deeper CNN with more layers
    
    Architecture:
        - 6 convolutional blocks
        - Batch normalization throughout
        - Multiple dense layers
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Block 2
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Block 3
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Block 4
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Block 5
        layers.Conv2D(512, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(512, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.GlobalAveragePooling2D(),
        
        # Dense layers
        layers.Dense(1024),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        layers.Dense(512),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.4),
        
        layers.Dense(config.NUM_CLASSES, activation='softmax')
    ])
    
    return model


def build_compact_model(input_shape=(config.N_MELS, config.MAX_TIME_STEPS, 1)):
    """
    Build compact/lightweight CNN for faster inference
    
    Architecture:
        - Fewer parameters
        - Depthwise separable convolutions
        - Suitable for edge deployment
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # Block 1
        layers.SeparableConv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Block 2
        layers.SeparableConv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Block 3
        layers.SeparableConv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Block 4
        layers.SeparableConv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.GlobalAveragePooling2D(),
        
        # Dense layers
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.4),
        
        layers.Dense(config.NUM_CLASSES, activation='softmax')
    ])
    
    return model


# Model registry for easy access
MODEL_REGISTRY = {
    'basic_cnn': 'build_cnn_model',  # From model.py
    'vgg_like': build_vgg_like_model,
    'resnet_like': build_resnet_like_model,
    'deep_cnn': build_deep_cnn_model,
    'compact': build_compact_model
}


def get_model(model_name, input_shape=(config.N_MELS, config.MAX_TIME_STEPS, 1)):
    """
    Get model by name from registry
    
    Args:
        model_name: Name of model architecture
        input_shape: Input shape
        
    Returns:
        Compiled model
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Model {model_name} not found. Available: {list(MODEL_REGISTRY.keys())}")
    
    model_fn = MODEL_REGISTRY[model_name]
    if callable(model_fn):
        return model_fn(input_shape)
    else:
        # Import from model.py for basic_cnn
        from src.model import build_cnn_model
        return build_cnn_model(input_shape)


def compare_model_sizes(input_shape=(config.N_MELS, config.MAX_TIME_STEPS, 1)):
    """
    Compare sizes and parameters of all model architectures
    
    Args:
        input_shape: Input shape for models
        
    Returns:
        Dictionary with model statistics
    """
    from src.model import build_cnn_model
    
    results = {}
    
    # Basic CNN
    model = build_cnn_model(input_shape)
    results['Basic CNN'] = {
        'Total Params': model.count_params(),
        'Trainable Params': sum([tf.size(w).numpy() for w in model.trainable_weights]),
        'Layers': len(model.layers)
    }
    
    # VGG-like
    model = build_vgg_like_model(input_shape)
    results['VGG-like'] = {
        'Total Params': model.count_params(),
        'Trainable Params': sum([tf.size(w).numpy() for w in model.trainable_weights]),
        'Layers': len(model.layers)
    }
    
    # ResNet-like
    model = build_resnet_like_model(input_shape)
    results['ResNet-like'] = {
        'Total Params': model.count_params(),
        'Trainable Params': sum([tf.size(w).numpy() for w in model.trainable_weights]),
        'Layers': len(model.layers)
    }
    
    # Deep CNN
    model = build_deep_cnn_model(input_shape)
    results['Deep CNN'] = {
        'Total Params': model.count_params(),
        'Trainable Params': sum([tf.size(w).numpy() for w in model.trainable_weights]),
        'Layers': len(model.layers)
    }
    
    # Compact
    model = build_compact_model(input_shape)
    results['Compact'] = {
        'Total Params': model.count_params(),
        'Trainable Params': sum([tf.size(w).numpy() for w in model.trainable_weights]),
        'Layers': len(model.layers)
    }
    
    return results
