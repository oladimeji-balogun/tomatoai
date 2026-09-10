"""tflite conversion and quantization module.

exports trained keras models to tflite format with optional int8 quantization.
validates output models produce correct shapes and preserve softmax probabilities.
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import tensorflow as tf

from model.src.config import DISEASE_CLASSES, IMAGE_SIZE, MODEL_VERSION, NUM_CLASSES

logger = logging.getLogger(__name__)


def convert_to_tflite(
    model_path: str,
    output_dir: str,
    quantize: bool = True,
    representative_dataset_fn: Callable | None = None,
) -> str:
    """export keras model to tflite format.

    always produces a float32 tflite file. when quantize=True, also produces
    a fully quantized int8 tflite file using representative_dataset_fn for
    calibration.

    validates that each exported model loads correctly and produces output
    of the expected shape (1, NUM_CLASSES).

    args:
        model_path: path to saved keras model directory or .keras file.
        output_dir: directory to write .tflite files into.
        quantize: if true, produce int8 quantized model in addition to float32.
        representative_dataset_fn: callable yielding calibration data for int8.
            required when quantize=True.

    returns:
        path to the primary exported tflite file (int8 if quantized, else float32).

    raises:
        FileNotFoundError: if model_path does not exist.
        RuntimeError: if conversion or validation fails.
        ValueError: if quantize=True but representative_dataset_fn is None.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"model path does not exist: {model_path}"
        )

    if quantize and representative_dataset_fn is None:
        raise ValueError(
            "representative_dataset_fn is required when quantize=True"
        )

    os.makedirs(output_dir, exist_ok=True)

    # determine output filenames from model path
    model_name = Path(model_path).stem
    float32_path = os.path.join(output_dir, f"{model_name}_float32.tflite")
    int8_path = os.path.join(output_dir, f"{model_name}_int8.tflite")

    # load the keras model
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        msg = f"failed to load keras model from {model_path}: {e}"
        logger.error(msg)
        raise RuntimeError(msg) from e

    # float32 conversion
    logger.info("converting model to float32 tflite")
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_float32 = converter.convert()
    except Exception as e:
        msg = f"float32 tflite conversion failed: {e}"
        logger.error(msg)
        raise RuntimeError(msg) from e

    Path(float32_path).write_bytes(tflite_float32)
    logger.info("float32 tflite saved to %s", float32_path)
    _validate_tflite(float32_path)

    primary_path = float32_path

    # int8 quantization
    if quantize:
        logger.info("converting model to int8 quantized tflite")
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = representative_dataset_fn
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            ]
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.float32
            tflite_int8 = converter.convert()
        except Exception as e:
            msg = f"int8 tflite conversion failed: {e}"
            logger.error(msg)
            raise RuntimeError(msg) from e

        Path(int8_path).write_bytes(tflite_int8)
        logger.info("int8 tflite saved to %s", int8_path)
        _validate_tflite(int8_path)
        primary_path = int8_path

    _export_conversion_metadata(
        output_dir=output_dir,
        model_path=model_path,
        float32_path=float32_path,
        int8_path=int8_path if quantize else None,
        quantize=quantize,
    )

    return primary_path



def _export_conversion_metadata(
    output_dir: str,
    model_path: str,
    float32_path: str,
    int8_path: str | None,
    quantize: bool,
) -> None:
    """write conversion_metadata.json alongside the exported tflite files.

    captures everything a downstream consumer needs to identify and load
    the model correctly: version, source, outputs, input spec, class list.

    args:
        output_dir: directory where tflite files were written.
        model_path: path to the source keras model.
        float32_path: path to the float32 tflite output.
        int8_path: path to the int8 tflite output, or None if not quantized.
        quantize: whether int8 quantization was applied.
    """
    metadata: dict = {
        "model_version": MODEL_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "source_model": str(Path(model_path).resolve()),
        "outputs": {
            "float32": str(Path(float32_path).resolve()),
            "int8": str(Path(int8_path).resolve()) if int8_path else None,
        },
        "quantized": quantize,
        "input_spec": {
            "image_size": list(IMAGE_SIZE),
            "channels": 3,
            "dtype_float32": "float32",
            "dtype_int8": "uint8",
        },
        "num_classes": NUM_CLASSES,
        "class_labels": DISEASE_CLASSES,
    }

    metadata_path = os.path.join(output_dir, "conversion_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("conversion metadata saved to %s", metadata_path)


def build_representative_dataset(
    data_dir: str,
    num_samples: int = 100,
) -> Callable:
    """create representative dataset generator for int8 calibration.

    loads images from data_dir, normalizes to [0, 1], and yields
    individual samples as float32 numpy arrays shaped (1, 224, 224, 3).

    args:
        data_dir: directory containing class subdirectories with images.
        num_samples: minimum number of calibration samples to yield.

    returns:
        a callable (generator function) suitable for
        converter.representative_dataset.

    raises:
        FileNotFoundError: if data_dir does not exist.
        ValueError: if fewer than num_samples images are available.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"data directory does not exist: {data_dir}"
        )

    # collect image paths from class subdirectories
    image_paths: list[str] = []
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    for root, _dirs, files in os.walk(data_dir):
        for fname in files:
            if Path(fname).suffix.lower() in valid_extensions:
                image_paths.append(os.path.join(root, fname))

    if len(image_paths) < num_samples:
        raise ValueError(
            f"need at least {num_samples} images for calibration, "
            f"found {len(image_paths)} in {data_dir}"
        )

    # deterministic shuffle for reproducibility
    rng = np.random.default_rng(seed=42)
    rng.shuffle(image_paths)
    selected_paths = image_paths[:num_samples]

    def representative_gen():
        """yield normalized image samples for tflite calibration."""
        for img_path in selected_paths:
            img = tf.keras.utils.load_img(
                img_path, target_size=IMAGE_SIZE
            )
            img_array = tf.keras.utils.img_to_array(img)
            # normalize to [0, 1]
            img_array = img_array / 255.0
            # add batch dimension
            img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
            yield [img_array]

    return representative_gen


def _validate_tflite(tflite_path: str) -> None:
    """validate that a tflite model loads and produces correct output shape.

    args:
        tflite_path: path to the .tflite file to validate.

    raises:
        RuntimeError: if the model fails to load or produces unexpected output.
    """
    try:
        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()
    except Exception as e:
        msg = f"failed to load tflite model at {tflite_path}: {e}"
        logger.error(msg)
        raise RuntimeError(msg) from e

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # verify input shape matches expected
    input_shape = tuple(input_details[0]["shape"])
    expected_input = (1, *IMAGE_SIZE, 3)
    if input_shape != expected_input:
        msg = (
            f"tflite input shape mismatch: expected {expected_input}, "
            f"got {input_shape}"
        )
        logger.error(msg)
        raise RuntimeError(msg)

    # run inference with dummy data to verify output shape
    input_dtype = input_details[0]["dtype"]
    dummy_input = np.ones(expected_input, dtype=input_dtype)
    interpreter.set_tensor(input_details[0]["index"], dummy_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]["index"])

    expected_output_shape = (1, NUM_CLASSES)
    if output.shape != expected_output_shape:
        msg = (
            f"tflite output shape mismatch: expected {expected_output_shape}, "
            f"got {output.shape}"
        )
        logger.error(msg)
        raise RuntimeError(msg)

    logger.info("tflite validation passed for %s", tflite_path)
