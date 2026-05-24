"""
Model Architecture for Driver Drowsiness Detection
Based on: NTHU-DDD Multi-Class classification approach

Architecture: CNN feature extractor + LSTM temporal classifier
Input: Sequence of eye-region frames
Output: 4-class drowsiness level (Alert / Eye Drowsy / Head Nodding / Yawning)

References:
- Weng et al. (2016) ECCV - Hierarchical Temporal Deep Belief Network
- Stancin et al. (2021) Sensors - EEG Feature Review
- Saini & Saini (2014) IJCSIT - Techniques Review
"""

import json
import numpy as np
from pathlib import Path


class ModelConfig:
    """Hyperparameters aligned with NTHU-DDD benchmark."""
    INPUT_SHAPE = (24, 24, 1)   # Grayscale eye region
    SEQ_LENGTH = 15              # Temporal window (0.5s at 30fps)
    NUM_CLASSES = 4              # NTHU-DDD: Alert, Eye, Head, Yawn
    BATCH_SIZE = 32
    EPOCHS = 15
    LEARNING_RATE = 1e-3

    CNN_FILTERS = [32, 32, 64]
    CNN_KERNEL = 3
    LSTM_UNITS = 128
    DROPOUT = 0.3
    FC_UNITS = [128, 64]


def build_model_description():
    """
    Returns a structured description of the CNN+LSTM model.
    Used when TensorFlow/Keras is not available.
    """
    return {
        "name": "DrowsyGuard-CNN-LSTM",
        "version": "1.0",
        "architecture": [
            {"layer": "Input", "shape": "[B, 15, 24, 24, 1]", "note": "Batch of sequences"},
            {"layer": "TimeDistributed Conv2D", "filters": 32, "kernel": "3x3", "activation": "ReLU"},
            {"layer": "TimeDistributed MaxPool2D", "pool": "2x2"},
            {"layer": "TimeDistributed Conv2D", "filters": 32, "kernel": "3x3", "activation": "ReLU"},
            {"layer": "TimeDistributed MaxPool2D", "pool": "2x2"},
            {"layer": "TimeDistributed Conv2D", "filters": 64, "kernel": "3x3", "activation": "ReLU"},
            {"layer": "TimeDistributed Flatten", "output": 64},
            {"layer": "LSTM", "units": 128, "return_sequences": False},
            {"layer": "Dropout", "rate": 0.3},
            {"layer": "Dense", "units": 128, "activation": "ReLU"},
            {"layer": "Dense", "units": 64, "activation": "ReLU"},
            {"layer": "Dense", "units": 4, "activation": "Softmax"},
        ],
        "loss": "categorical_crossentropy",
        "optimizer": "Adam",
        "metrics": ["accuracy", "precision", "recall"],
        "nthu_ddd_classes": {
            "0": "Alert",
            "1": "Eye Drowsiness (PERCLOS > 35%)",
            "2": "Head Nodding",
            "3": "Yawning"
        }
    }


def save_model_config(path="models/config.json"):
    """Save model configuration to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    config = {
        "model": build_model_description(),
        "training": {
            "dataset": "NTHU-DDD Multi-Class",
            "batch_size": ModelConfig.BATCH_SIZE,
            "epochs": ModelConfig.EPOCHS,
            "learning_rate": ModelConfig.LEARNING_RATE,
            "input_shape": list(ModelConfig.INPUT_SHAPE),
            "sequence_length": ModelConfig.SEQ_LENGTH,
            "augmentation": ["horizontal_flip", "brightness_jitter", "gaussian_noise"]
        },
        "evaluation": {
            "protocol": "5-fold cross-validation (NTHU-DDD standard)",
            "metrics": ["accuracy", "precision", "recall", "F1", "PERCLOS-AUC"]
        }
    }
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)
    return path


# Try to define actual Keras model if TensorFlow is available
try:
    import tensorflow as tf
    from tensorflow import keras

    def build_cnn_lstm_model():
        """
        Full CNN + LSTM model for NTHU-DDD multi-class drowsiness detection.
        
        Input: (batch, seq_len=15, 24, 24, 1)
        Output: (batch, 4) class probabilities
        """
        cfg = ModelConfig()
        
        inputs = keras.Input(shape=(cfg.SEQ_LENGTH, *cfg.INPUT_SHAPE))
        
        # TimeDistributed CNN feature extractor
        x = keras.layers.TimeDistributed(
            keras.layers.Conv2D(32, 3, activation='relu', padding='same'))(inputs)
        x = keras.layers.TimeDistributed(keras.layers.MaxPool2D(2))(x)
        x = keras.layers.TimeDistributed(
            keras.layers.Conv2D(32, 3, activation='relu', padding='same'))(x)
        x = keras.layers.TimeDistributed(keras.layers.MaxPool2D(2))(x)
        x = keras.layers.TimeDistributed(
            keras.layers.Conv2D(64, 3, activation='relu', padding='same'))(x)
        x = keras.layers.TimeDistributed(keras.layers.Flatten())(x)
        
        # LSTM temporal classifier
        x = keras.layers.LSTM(128)(x)
        x = keras.layers.Dropout(0.3)(x)
        x = keras.layers.Dense(128, activation='relu')(x)
        x = keras.layers.Dense(64, activation='relu')(x)
        outputs = keras.layers.Dense(cfg.NUM_CLASSES, activation='softmax')(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name="DrowsyGuard")
        model.compile(
            optimizer=keras.optimizers.Adam(cfg.LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

    def build_simple_cnn_model():
        """
        Simpler CNN for single-frame eye-state classification.
        Compatible with the existing cnnCat2.h5 format from the reference projects.
        
        Input: (batch, 24, 24, 1)
        Output: (batch, 2)  — [Open, Closed]
        """
        model = keras.Sequential([
            keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(24, 24, 1)),
            keras.layers.MaxPooling2D((1, 1)),
            keras.layers.Conv2D(32, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D((1, 1)),
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D((1, 1)),
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dense(2, activation='softmax')
        ], name="EyeStateClassifier")
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

    KERAS_AVAILABLE = True

except ImportError:
    KERAS_AVAILABLE = False

    def build_cnn_lstm_model():
        raise ImportError("TensorFlow/Keras not installed. Run: pip install tensorflow")

    def build_simple_cnn_model():
        raise ImportError("TensorFlow/Keras not installed. Run: pip install tensorflow")


if __name__ == '__main__':
    path = save_model_config()
    print(f"Model config saved to: {path}")
    
    if KERAS_AVAILABLE:
        model = build_cnn_lstm_model()
        model.summary()
    else:
        import json
        desc = build_model_description()
        print("\nModel Architecture (TensorFlow not installed):")
        print(json.dumps(desc, indent=2))
