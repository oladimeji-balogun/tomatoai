"""model factory for tomatoai transfer learning pipeline.

builds keras models with configurable backbones and a standardised
classification head. supports freezing/unfreezing for two-phase training.
"""

import logging
from typing import Any

import keras.saving
import tensorflow as tf

from model.src.config import IMAGE_SIZE, LEARNING_RATE, NUM_CLASSES, SUPPORTED_BACKBONES

logger = logging.getLogger(__name__)

# backbone name -> keras application constructor
_BACKBONE_REGISTRY: dict[str, Any] = {
    "mobilenetv2": tf.keras.applications.MobileNetV2,
    "efficientnetb0": tf.keras.applications.EfficientNetB0,
    "resnet50": tf.keras.applications.ResNet50,
}

# backbone name -> keras preprocess_input function
_PREPROCESS_INPUT_REGISTRY: dict[str, Any] = {
    "mobilenetv2": tf.keras.applications.mobilenet_v2.preprocess_input,
    "efficientnetb0": tf.keras.applications.efficientnet.preprocess_input,
    "resnet50": tf.keras.applications.resnet50.preprocess_input,
}


@keras.saving.register_keras_serializable(package="tomatoai")
class BackbonePreprocess(tf.keras.layers.Layer):
    """rescales [0, 1] input to the range expected by a specific backbone.

    serializable alternative to Lambda - stores backbone name in config
    so the layer can be reconstructed on model load.
    """

    def __init__(self, backbone: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.backbone = backbone

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        # scale from [0, 1] back to [0, 255] then apply backbone-specific preprocessing
        x = inputs * 255.0
        preprocess_fn = _PREPROCESS_INPUT_REGISTRY[self.backbone]
        return preprocess_fn(x)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config["backbone"] = self.backbone
        return config


def build_model(
    backbone: str = "mobilenetv2",
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    """construct transfer learning model with specified backbone.

    classification head: GAP -> Dense(128, relu) -> Dropout(0.3) -> Dense(num_classes, softmax).
    compiled with Adam, CategoricalCrossentropy(label_smoothing=0.1), accuracy metric.

    Args:
        backbone: one of mobilenetv2, efficientnetb0, resnet50.
        input_shape: spatial dimensions plus channels, derived from IMAGE_SIZE.
        num_classes: number of output classes.
        learning_rate: adam optimizer learning rate.

    Returns:
        compiled keras functional model.

    Raises:
        ValueError: if backbone is not in SUPPORTED_BACKBONES.
    """
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"unsupported backbone '{backbone}'. "
            f"supported options: {SUPPORTED_BACKBONES}"
        )

    backbone_fn = _BACKBONE_REGISTRY[backbone]
    base_model = backbone_fn(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = BackbonePreprocess(backbone=backbone, name="backbone_preprocess")(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    logger.info("built model with backbone=%s, input_shape=%s, num_classes=%d", backbone, input_shape, num_classes)
    return model


def freeze_backbone(model: tf.keras.Model) -> None:
    """freeze all layers in the backbone.

    the functional model structure is: InputLayer, Lambda(preprocess), backbone, GAP, Dense, Dropout, Dense.
    the backbone is the first layer that is itself a Model.
    """
    backbone_layer = _get_backbone_layer(model)
    backbone_layer.trainable = False
    logger.info("froze backbone: %s (%d layers)", backbone_layer.name, len(backbone_layer.layers))


def unfreeze_top_layers(model: tf.keras.Model, num_layers: int = 30) -> None:
    """unfreeze the top n layers of the backbone for fine-tuning.

    sets the backbone to trainable, then freezes all but the last num_layers.

    Args:
        model: compiled keras model from build_model.
        num_layers: number of top backbone layers to unfreeze.
    """
    backbone_layer = _get_backbone_layer(model)
    backbone_layer.trainable = True

    total_layers = len(backbone_layer.layers)
    for layer in backbone_layer.layers[: total_layers - num_layers]:
        layer.trainable = False

    unfrozen_count = sum(1 for layer in backbone_layer.layers if layer.trainable)
    logger.info(
        "unfroze top %d layers of backbone (%d total layers, %d now trainable)",
        num_layers,
        total_layers,
        unfrozen_count,
    )


def _get_backbone_layer(model: tf.keras.Model) -> tf.keras.Model:
    """find the backbone sub-model within the functional model."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError("no backbone sub-model found in model layers")
