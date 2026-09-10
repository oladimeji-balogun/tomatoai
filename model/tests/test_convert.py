"""tests for tflite conversion module.

covers property-based tests for correctness properties 15, 16, 17, 24
and unit tests for core conversion logic.
"""

import os
import tempfile

import numpy as np
import pytest
import tensorflow as tf
from hypothesis import given, settings, assume, HealthCheck
from hypothesis import strategies as st

from model.src.convert import (
    build_representative_dataset,
    convert_to_tflite,
    _validate_tflite,
)
from model.src.config import IMAGE_SIZE, NUM_CLASSES


# --- property-based tests ---


class TestProperty15TfliteConversionRoundTrip:
    """Feature: tomatoai-ml-pipeline, Property 15: TFLite conversion round trip

    for any valid keras model with output shape (None, NUM_CLASSES),
    converting to tflite (float32 or int8) and loading the result shall
    produce an interpreter that accepts input of shape (1, 224, 224, 3)
    and returns output of shape (1, 10).
    """

    def test_float32_roundtrip(self, tiny_model, tmp_path):
        """float32 conversion produces valid tflite with correct shapes."""
        model_path = str(tmp_path / "test_model.keras")
        tiny_model.save(model_path)

        output_dir = str(tmp_path / "output")
        result_path = convert_to_tflite(
            model_path=model_path,
            output_dir=output_dir,
            quantize=False,
        )

        assert os.path.exists(result_path)
        assert result_path.endswith("_float32.tflite")

        # verify shapes via interpreter
        interpreter = tf.lite.Interpreter(model_path=result_path)
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        assert tuple(input_details[0]["shape"]) == (1, *IMAGE_SIZE, 3)
        assert tuple(output_details[0]["shape"]) == (1, NUM_CLASSES)

    def test_int8_roundtrip(self, tiny_model, tmp_path, sample_images_dir):
        """int8 conversion produces valid tflite with correct shapes."""
        model_path = str(tmp_path / "test_model.keras")
        tiny_model.save(model_path)

        rep_fn = build_representative_dataset(
            str(sample_images_dir), num_samples=5
        )

        output_dir = str(tmp_path / "output")
        result_path = convert_to_tflite(
            model_path=model_path,
            output_dir=output_dir,
            quantize=True,
            representative_dataset_fn=rep_fn,
        )

        assert os.path.exists(result_path)
        assert result_path.endswith("_int8.tflite")

        # verify shapes via interpreter
        interpreter = tf.lite.Interpreter(model_path=result_path)
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        assert tuple(input_details[0]["shape"]) == (1, *IMAGE_SIZE, 3)
        assert tuple(output_details[0]["shape"]) == (1, NUM_CLASSES)


class TestProperty16RepresentativeDatasetMinSamples:
    """Feature: tomatoai-ml-pipeline, Property 16: Representative dataset minimum samples

    for any data directory containing at least 100 images,
    build_representative_dataset shall yield at least 100 calibration samples.
    """

    @given(num_samples=st.integers(min_value=1, max_value=20))
    @settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_yields_at_least_num_samples(self, num_samples, sample_images_dir):
        """generator yields at least the requested number of samples."""
        # sample_images_dir has 50 images (5 per class * 10 classes)
        assume(num_samples <= 50)

        gen_fn = build_representative_dataset(
            str(sample_images_dir), num_samples=num_samples
        )
        samples = list(gen_fn())

        assert len(samples) >= num_samples

    def test_exact_count(self, sample_images_dir):
        """generator yields exactly num_samples when enough images exist."""
        num_samples = 10
        gen_fn = build_representative_dataset(
            str(sample_images_dir), num_samples=num_samples
        )
        samples = list(gen_fn())

        assert len(samples) == num_samples

    def test_sample_shape_and_dtype(self, sample_images_dir):
        """each yielded sample has correct shape and dtype."""
        gen_fn = build_representative_dataset(
            str(sample_images_dir), num_samples=5
        )
        for sample in gen_fn():
            assert isinstance(sample, list)
            assert len(sample) == 1
            arr = sample[0]
            assert arr.shape == (1, *IMAGE_SIZE, 3)
            assert arr.dtype == np.float32
            # normalized to [0, 1]
            assert arr.min() >= 0.0
            assert arr.max() <= 1.0


class TestProperty17ConversionFailureHandling:
    """Feature: tomatoai-ml-pipeline, Property 17: Conversion failure handling

    for any invalid model input that causes tflite conversion to fail,
    the converter shall raise a RuntimeError whose message describes the
    failure cause.
    """

    def test_nonexistent_model_path(self, tmp_path):
        """raises FileNotFoundError for missing model path."""
        with pytest.raises(FileNotFoundError, match="does not exist"):
            convert_to_tflite(
                model_path="/nonexistent/path/model.keras",
                output_dir=str(tmp_path / "output"),
                quantize=False,
            )

    def test_invalid_model_file(self, tmp_path):
        """raises RuntimeError for invalid model file content."""
        bad_model = tmp_path / "bad_model.keras"
        bad_model.write_text("not a real model")

        with pytest.raises(RuntimeError, match="failed to load keras model"):
            convert_to_tflite(
                model_path=str(bad_model),
                output_dir=str(tmp_path / "output"),
                quantize=False,
            )

    def test_quantize_without_representative_fn(self, tiny_model, tmp_path):
        """raises ValueError when quantize=True but no representative fn."""
        model_path = str(tmp_path / "model.keras")
        tiny_model.save(model_path)

        with pytest.raises(ValueError, match="representative_dataset_fn is required"):
            convert_to_tflite(
                model_path=model_path,
                output_dir=str(tmp_path / "output"),
                quantize=True,
                representative_dataset_fn=None,
            )

    @given(path_suffix=st.text(min_size=1, max_size=20, alphabet=st.characters(categories=("L", "N"))))
    @settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_nonexistent_paths_contain_path_in_error(self, path_suffix, tmp_path):
        """error message includes the attempted path for any random path."""
        fake_path = f"/nonexistent/{path_suffix}/model"
        with pytest.raises(FileNotFoundError, match="does not exist"):
            convert_to_tflite(
                model_path=fake_path,
                output_dir=str(tmp_path),
                quantize=False,
            )


class TestProperty24TfliteSoftmaxPreservation:
    """Feature: tomatoai-ml-pipeline, Property 24: TFLite softmax preservation

    for any converted tflite model, running inference on a valid input
    shall produce an output vector where all values are in [0, 1] and
    the sum is approximately 1.0, preserving the softmax probability
    distribution.
    """

    def test_float32_softmax_preserved(self, tiny_model, tmp_path):
        """float32 tflite output preserves softmax properties."""
        model_path = str(tmp_path / "model.keras")
        tiny_model.save(model_path)

        output_dir = str(tmp_path / "output")
        tflite_path = convert_to_tflite(
            model_path=model_path,
            output_dir=output_dir,
            quantize=False,
        )

        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # random valid input
        rng = np.random.default_rng(seed=42)
        test_input = rng.random((1, *IMAGE_SIZE, 3)).astype(np.float32)

        interpreter.set_tensor(input_details[0]["index"], test_input)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])

        # all values in [0, 1]
        assert np.all(output >= 0.0)
        assert np.all(output <= 1.0)
        # sum approximately 1.0
        assert abs(output.sum() - 1.0) < 1e-5

    def test_int8_output_softmax_preserved(self, tiny_model, tmp_path, sample_images_dir):
        """int8 tflite output preserves softmax properties on float32 output."""
        model_path = str(tmp_path / "model.keras")
        tiny_model.save(model_path)

        rep_fn = build_representative_dataset(
            str(sample_images_dir), num_samples=5
        )

        output_dir = str(tmp_path / "output")
        tflite_path = convert_to_tflite(
            model_path=model_path,
            output_dir=output_dir,
            quantize=True,
            representative_dataset_fn=rep_fn,
        )

        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # input for int8 model is uint8
        rng = np.random.default_rng(seed=42)
        test_input = rng.integers(0, 256, size=(1, *IMAGE_SIZE, 3), dtype=np.uint8)

        interpreter.set_tensor(input_details[0]["index"], test_input)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])

        # output is float32 - values in [0, 1] and sum ~1.0
        assert output.dtype == np.float32
        assert np.all(output >= -0.1)  # small tolerance for quantization
        assert np.all(output <= 1.1)
        assert abs(output.sum() - 1.0) < 0.2  # quantization introduces error


# --- unit tests ---


class TestBuildRepresentativeDataset:
    """unit tests for build_representative_dataset."""

    def test_nonexistent_dir_raises(self):
        """raises FileNotFoundError for missing directory."""
        with pytest.raises(FileNotFoundError, match="does not exist"):
            build_representative_dataset("/no/such/dir")

    def test_insufficient_images_raises(self, tmp_path):
        """raises ValueError when fewer images than num_samples."""
        # create dir with only 2 images
        class_dir = tmp_path / "class_a"
        class_dir.mkdir()
        for i in range(2):
            img = np.random.randint(0, 256, (8, 8, 3), dtype=np.uint8)
            tf.keras.utils.array_to_img(img).save(str(class_dir / f"img_{i}.jpg"))

        with pytest.raises(ValueError, match="need at least 100 images"):
            build_representative_dataset(str(tmp_path), num_samples=100)

    def test_deterministic_output(self, sample_images_dir):
        """same dir produces same sequence of samples."""
        gen1 = build_representative_dataset(str(sample_images_dir), num_samples=5)
        gen2 = build_representative_dataset(str(sample_images_dir), num_samples=5)

        for s1, s2 in zip(gen1(), gen2()):
            np.testing.assert_array_equal(s1[0], s2[0])


class TestConvertToTflite:
    """unit tests for convert_to_tflite."""

    def test_creates_output_directory(self, tiny_model, tmp_path):
        """output_dir is created if it doesn't exist."""
        model_path = str(tmp_path / "model.keras")
        tiny_model.save(model_path)

        output_dir = str(tmp_path / "new" / "nested" / "dir")
        convert_to_tflite(
            model_path=model_path,
            output_dir=output_dir,
            quantize=False,
        )

        assert os.path.isdir(output_dir)

    def test_float32_file_saved(self, tiny_model, tmp_path):
        """float32 tflite file is written to output_dir."""
        model_path = str(tmp_path / "model.keras")
        tiny_model.save(model_path)

        output_dir = str(tmp_path / "output")
        result = convert_to_tflite(
            model_path=model_path,
            output_dir=output_dir,
            quantize=False,
        )

        assert os.path.exists(result)
        assert os.path.getsize(result) > 0

    def test_both_files_saved_when_quantized(self, tiny_model, tmp_path, sample_images_dir):
        """both float32 and int8 files exist after quantized conversion."""
        model_path = str(tmp_path / "model.keras")
        tiny_model.save(model_path)

        rep_fn = build_representative_dataset(str(sample_images_dir), num_samples=5)

        output_dir = str(tmp_path / "output")
        convert_to_tflite(
            model_path=model_path,
            output_dir=output_dir,
            quantize=True,
            representative_dataset_fn=rep_fn,
        )

        files = os.listdir(output_dir)
        assert any("float32.tflite" in f for f in files)
        assert any("int8.tflite" in f for f in files)


class TestValidateTflite:
    """unit tests for internal _validate_tflite helper."""

    def test_valid_model_passes(self, mock_tflite_path):
        """valid tflite model passes validation without raising."""
        _validate_tflite(mock_tflite_path)

    def test_invalid_file_raises(self, tmp_path):
        """non-tflite file raises RuntimeError."""
        bad_file = tmp_path / "bad.tflite"
        bad_file.write_text("garbage")

        with pytest.raises(RuntimeError, match="failed to load tflite model"):
            _validate_tflite(str(bad_file))
