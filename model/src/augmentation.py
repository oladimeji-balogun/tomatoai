"""augmentation pipeline simulating nigerian field photography conditions.

training mode applies brightness, contrast, flip, rotation, zoom, and noise
transformations. inference mode returns an identity passthrough.
"""

import tensorflow as tf


def build_augmentation_pipeline(training: bool = True) -> tf.keras.Sequential:
    """build augmentation pipeline for training or inference.

    args:
        training: when True, returns a pipeline with field-condition
            augmentations. when False, returns an empty Sequential
            that acts as identity passthrough.

    returns:
        a tf.keras.Sequential model. input and output are float32
        tensors normalised to [0, 1].
    """
    if not training:
        # keras 3 raises on empty Sequential, so use a lambda identity layer
        return tf.keras.Sequential(
            [tf.keras.layers.Lambda(lambda x: x)],
            name="augmentation_inference",
        )

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomBrightness(factor=0.4),
            tf.keras.layers.RandomContrast(factor=0.3),
            tf.keras.layers.RandomFlip(mode="horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(factor=0.1),
            tf.keras.layers.RandomZoom(height_factor=0.1),
            tf.keras.layers.GaussianNoise(stddev=0.02),
        ],
        name="augmentation_training",
    )
