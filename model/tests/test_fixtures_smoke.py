"""smoke test to verify conftest fixtures execute correctly."""

import os

import numpy as np
import tensorflow as tf


def test_tiny_model_shape(tiny_model):
    assert tiny_model.input_shape == (None, 224, 224, 3)
    assert tiny_model.output_shape == (None, 10)


def test_sample_images_dir_structure(sample_images_dir):
    class_dirs = sorted(os.listdir(sample_images_dir))
    assert len(class_dirs) == 10
    for class_dir in class_dirs:
        images = os.listdir(sample_images_dir / class_dir)
        assert len(images) == 5


def test_sample_predictions_shape(sample_predictions):
    predictions, true_labels = sample_predictions
    assert predictions.shape == (50, 10)
    assert true_labels.shape == (50, 10)
    # predictions should be valid probability distributions
    assert np.allclose(predictions.sum(axis=1), 1.0, atol=1e-6)
    # true labels should be one-hot
    assert np.all(true_labels.sum(axis=1) == 1.0)


def test_mock_tflite_path_valid(mock_tflite_path):
    assert os.path.exists(mock_tflite_path)
    interpreter = tf.lite.Interpreter(model_path=mock_tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    assert list(input_details[0]["shape"]) == [1, 224, 224, 3]
    assert list(output_details[0]["shape"]) == [1, 10]
