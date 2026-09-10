"""unit and property-based tests for model.src.model module."""

import pytest
import tensorflow as tf
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from model.src.config import (
    IMAGE_SIZE,
    LEARNING_RATE,
    NUM_CLASSES,
    SUPPORTED_BACKBONES,
)
from model.src.model import build_model, freeze_backbone, unfreeze_top_layers, _get_backbone_layer


# -- property tests --


@settings(max_examples=3, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(backbone=st.sampled_from(SUPPORTED_BACKBONES))
def test_property_10_model_factory_correctness(backbone: str):
    """Feature: tomatoai-ml-pipeline, Property 10: Model factory correctness.

    for any backbone in SUPPORTED_BACKBONES, the model shall have:
    (a) final layer output shape of (None, NUM_CLASSES)
    (b) classification head: GAP, Dense(128), Dropout, Dense(NUM_CLASSES) in order
    (c) Adam optimizer
    (d) CategoricalCrossentropy loss with label_smoothing=0.1
    """
    model = build_model(backbone=backbone)

    # (a) output shape
    assert model.output_shape == (None, NUM_CLASSES)

    # (b) classification head structure - layers after backbone
    # functional model: Input, Lambda(preprocess), backbone, GAP, Dense(128), Dropout, Dense(num_classes)
    layers = model.layers
    assert isinstance(layers[3], tf.keras.layers.GlobalAveragePooling2D)
    assert isinstance(layers[4], tf.keras.layers.Dense)
    assert layers[4].units == 128
    assert layers[4].activation.__name__ == "relu"
    assert isinstance(layers[5], tf.keras.layers.Dropout)
    assert layers[5].rate == pytest.approx(0.3)
    assert isinstance(layers[6], tf.keras.layers.Dense)
    assert layers[6].units == NUM_CLASSES
    assert layers[6].activation.__name__ == "softmax"

    # (c) adam optimizer
    assert isinstance(model.optimizer, tf.keras.optimizers.Adam)

    # (d) categorical crossentropy with label smoothing 0.1
    assert isinstance(model.loss, tf.keras.losses.CategoricalCrossentropy)
    assert model.loss.label_smoothing == pytest.approx(0.1)


@settings(max_examples=20, deadline=None)
@given(
    backbone=st.text(
        alphabet=st.characters(whitelist_categories=("L", "N")),
        min_size=1,
        max_size=20,
    ).filter(lambda s: s not in SUPPORTED_BACKBONES)
)
def test_property_11_unsupported_backbone_rejection(backbone: str):
    """Feature: tomatoai-ml-pipeline, Property 11: Unsupported backbone rejection.

    for any string not in SUPPORTED_BACKBONES, build_model shall raise
    ValueError whose message lists all supported backbone options.
    """
    with pytest.raises(ValueError, match="supported options"):
        build_model(backbone=backbone)


@settings(max_examples=3, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(backbone=st.sampled_from(SUPPORTED_BACKBONES))
def test_property_12_fine_tune_layer_count(backbone: str):
    """Feature: tomatoai-ml-pipeline, Property 12: Fine-tune layer count.

    for any model built by Model_Factory, after calling unfreeze_top_layers(model, 30),
    exactly 30 layers in the backbone shall be trainable.
    """
    model = build_model(backbone=backbone)
    unfreeze_top_layers(model, num_layers=30)

    backbone_layer = _get_backbone_layer(model)
    trainable_count = sum(1 for layer in backbone_layer.layers if layer.trainable)
    total_layers = len(backbone_layer.layers)

    # if the backbone has fewer than 30 layers, all should be trainable
    expected = min(30, total_layers)
    assert trainable_count == expected


# -- unit tests --


def test_build_model_default_args():
    """build_model with defaults produces a valid compiled model."""
    model = build_model()
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, NUM_CLASSES)
    assert model.optimizer is not None


def test_build_model_custom_num_classes():
    """build_model respects custom num_classes argument."""
    model = build_model(backbone="mobilenetv2", num_classes=5)
    assert model.output_shape == (None, 5)


def test_build_model_invalid_backbone():
    """build_model raises ValueError for unknown backbone."""
    with pytest.raises(ValueError, match="unsupported backbone 'vgg99'"):
        build_model(backbone="vgg99")


def test_freeze_backbone_makes_layers_non_trainable():
    """freeze_backbone sets all backbone layers to non-trainable."""
    model = build_model(backbone="mobilenetv2")
    # first unfreeze to confirm freeze works
    backbone_layer = _get_backbone_layer(model)
    backbone_layer.trainable = True
    freeze_backbone(model)

    backbone_layer = _get_backbone_layer(model)
    assert backbone_layer.trainable is False


def test_unfreeze_top_layers_partial():
    """unfreeze_top_layers unfreezes only the specified number of layers."""
    model = build_model(backbone="mobilenetv2")
    unfreeze_top_layers(model, num_layers=10)

    backbone_layer = _get_backbone_layer(model)
    trainable_count = sum(1 for layer in backbone_layer.layers if layer.trainable)
    assert trainable_count == 10


def test_model_backbone_imagenet_weights():
    """backbone is initialised with imagenet weights (non-random)."""
    model = build_model(backbone="mobilenetv2")
    backbone_layer = _get_backbone_layer(model)
    # imagenet-loaded weights should have non-trivial values
    weights = backbone_layer.get_weights()[0]
    assert weights.std() > 0.001


def test_model_input_shape_from_config():
    """model input shape matches IMAGE_SIZE from config."""
    model = build_model()
    expected_input = (None, *IMAGE_SIZE, 3)
    assert model.input_shape == expected_input
