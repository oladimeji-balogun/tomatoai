"""shared test fixtures for tomatoai ml pipeline tests."""

import os
import tempfile

import numpy as np
import pytest
import tensorflow as tf


# the 10 disease classes matching plantvillage tomato subset
DISEASE_CLASSES = [
    "Bacterial_spot",
    "Early_blight",
    "Late_blight",
    "Leaf_Mold",
    "Septoria_leaf_spot",
    "Spider_mites",
    "Target_Spot",
    "Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mosaic_virus",
    "healthy",
]

NUM_CLASSES = 10
IMAGE_SIZE = (224, 224)


@pytest.fixture
def tiny_model():
    """minimal keras model with correct input/output shapes for testing.

    input: (None, 224, 224, 3), output: (None, 10) with softmax.
    avoids loading real backbones - just enough structure to test
    downstream consumers.
    """
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


@pytest.fixture
def sample_images_dir(tmp_path):
    """temp directory with small synthetic images across 10 class folders.

    creates 5 tiny (8x8) jpeg images per class - enough to exercise
    data loading without being slow. uses tmp_path so cleanup is automatic.
    """
    images_per_class = 5
    img_size = (8, 8, 3)

    for class_name in DISEASE_CLASSES:
        class_dir = tmp_path / class_name
        class_dir.mkdir()
        for i in range(images_per_class):
            # generate random uint8 image data
            img_array = np.random.randint(0, 256, size=img_size, dtype=np.uint8)
            img = tf.keras.utils.array_to_img(img_array)
            img.save(str(class_dir / f"img_{i:03d}.jpg"))

    return tmp_path


@pytest.fixture
def sample_predictions():
    """random numpy arrays simulating model softmax outputs.

    returns a tuple of (predictions, true_labels) where:
    - predictions: (50, 10) array of softmax probabilities
    - true_labels: (50, 10) one-hot encoded ground truth
    """
    rng = np.random.default_rng(seed=42)
    num_samples = 50

    # generate logits then softmax to get valid probability distributions
    logits = rng.standard_normal((num_samples, NUM_CLASSES))
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    predictions = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    # one-hot ground truth
    true_indices = rng.integers(0, NUM_CLASSES, size=num_samples)
    true_labels = np.zeros((num_samples, NUM_CLASSES), dtype=np.float32)
    true_labels[np.arange(num_samples), true_indices] = 1.0

    return predictions, true_labels


@pytest.fixture
def mock_tflite_path(tiny_model, tmp_path):
    """pre-converted tiny model as tflite for benchmark tests.

    converts the tiny_model fixture to a float32 tflite file
    and returns the path.
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(tiny_model)
    tflite_model = converter.convert()

    tflite_path = tmp_path / "test_model.tflite"
    tflite_path.write_bytes(tflite_model)

    return str(tflite_path)
