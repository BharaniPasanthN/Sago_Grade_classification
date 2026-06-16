"""
Model recreation script for sago_model.h5 compatibility issues
"""

import tensorflow as tf
import numpy as np
import h5py
import os

def recreate_sago_model():
    """
    Recreate the model architecture based on the HDF5 file structure
    and load weights manually to bypass version compatibility issues.
    """
    # Create the model architecture based on the HDF5 structure analysis
    model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(224, 224, 3)),
        tf.keras.layers.Rescaling(1./255),
        tf.keras.layers.Conv2D(16, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(3, activation='softmax')
    ])

    # Load weights from the HDF5 file manually
    try:
        with h5py.File('sago_model.h5', 'r') as f:
            # Load weights for each layer that has weights
            layer_weights = {
                'conv2d': ['model_weights/conv2d_2/sequential_1/conv2d_2/kernel', 'model_weights/conv2d_2/sequential_1/conv2d_2/bias'],
                'conv2d_1': ['model_weights/conv2d_3/sequential_1/conv2d_3/kernel', 'model_weights/conv2d_3/sequential_1/conv2d_3/bias'],
                'dense': ['model_weights/dense_2/sequential_1/dense_2/kernel', 'model_weights/dense_2/sequential_1/dense_2/bias'],
                'dense_1': ['model_weights/dense_3/sequential_1/dense_3/kernel', 'model_weights/dense_3/sequential_1/dense_3/bias']
            }

            # Set weights for Conv2D and Dense layers only
            # Conv2D layer 1 (index 1 in model.layers)
            conv1_kernel = f[layer_weights['conv2d'][0]][:]
            conv1_bias = f[layer_weights['conv2d'][1]][:]
            model.layers[1].set_weights([conv1_kernel, conv1_bias])

            # Conv2D layer 2 (index 3 in model.layers)
            conv2_kernel = f[layer_weights['conv2d_1'][0]][:]
            conv2_bias = f[layer_weights['conv2d_1'][1]][:]
            model.layers[3].set_weights([conv2_kernel, conv2_bias])

            # Dense layer 1 (index 6 in model.layers)
            dense1_kernel = f[layer_weights['dense'][0]][:]
            dense1_bias = f[layer_weights['dense'][1]][:]
            model.layers[6].set_weights([dense1_kernel, dense1_bias])

            # Dense layer 2 (index 7 in model.layers)
            dense2_kernel = f[layer_weights['dense_1'][0]][:]
            dense2_bias = f[layer_weights['dense_1'][1]][:]
            model.layers[7].set_weights([dense2_kernel, dense2_bias])

        print("Model recreated and weights loaded successfully!")
        return model

    except Exception as e:
        print(f"Error recreating model: {e}")
        return None

def save_compatible_model():
    """
    Recreate the model and save it in a compatible format
    """
    model = recreate_sago_model()
    if model:
        # Save in the current TensorFlow format
        model.save('sago_model_compatible.h5')
        print("Compatible model saved as 'sago_model_compatible.h5'")
        return True
    return False

if __name__ == "__main__":
    # Test the model recreation
    model = recreate_sago_model()
    if model:
        print(f"Model input shape: {model.input_shape}")
        print(f"Model output shape: {model.output_shape}")
        print("Model summary:")
        model.summary()

        # Save compatible version
        save_compatible_model()