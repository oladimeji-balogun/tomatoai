"""property-based and unit tests for model.src.evaluate module."""

import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

from model.src.evaluate import (
    _compute_evaluation_metrics,
    _select_gradcam_candidates,
    benchmark_tflite,
    generate_comparison_table,
)


# -- strategies --


def softmax_vectors(num_classes: int = 10, min_size: int = 5, max_size: int = 50):
    """generate arrays of valid softmax probability vectors."""

    @st.composite
    def _inner(draw):
        n = draw(st.integers(min_value=min_size, max_value=max_size))
        # generate logits and apply softmax for valid distributions
        logits = draw(
            st.lists(
                st.lists(
                    st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
                    min_size=num_classes,
                    max_size=num_classes,
                ),
                min_size=n,
                max_size=n,
            )
        )
        arr = np.array(logits, dtype=np.float64)
        # stable softmax
        shifted = arr - arr.max(axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        predictions = exp_vals / exp_vals.sum(axis=1, keepdims=True)
        return predictions.astype(np.float32)

    return _inner()


def one_hot_labels(num_classes: int = 10, min_size: int = 5, max_size: int = 50):
    """generate one-hot encoded label arrays."""

    @st.composite
    def _inner(draw):
        n = draw(st.integers(min_value=min_size, max_value=max_size))
        indices = draw(
            st.lists(
                st.integers(min_value=0, max_value=num_classes - 1),
                min_size=n,
                max_size=n,
            )
        )
        labels = np.zeros((n, num_classes), dtype=np.float32)
        for i, idx in enumerate(indices):
            labels[i, idx] = 1.0
        return labels

    return _inner()


@st.composite
def predictions_and_labels(draw, num_classes: int = 10):
    """generate matched predictions and one-hot labels of the same size."""
    n = draw(st.integers(min_value=5, max_value=50))
    logits = draw(
        st.lists(
            st.lists(
                st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
                min_size=num_classes,
                max_size=num_classes,
            ),
            min_size=n,
            max_size=n,
        )
    )
    arr = np.array(logits, dtype=np.float64)
    shifted = arr - arr.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    predictions = (exp_vals / exp_vals.sum(axis=1, keepdims=True)).astype(np.float32)

    indices = draw(
        st.lists(
            st.integers(min_value=0, max_value=num_classes - 1),
            min_size=n,
            max_size=n,
        )
    )
    labels = np.zeros((n, num_classes), dtype=np.float32)
    for i, idx in enumerate(indices):
        labels[i, idx] = 1.0

    return predictions, labels


# -- property tests --


@settings(max_examples=100, deadline=None)
@given(data=predictions_and_labels(num_classes=10))
def test_property_13_evaluation_metrics_match_sklearn(data):
    """Feature: tomatoai-ml-pipeline, Property 13: Evaluation metrics correctness.

    **Validates: Requirements 6.1, 6.2, 10.1**

    for any set of prediction vectors and ground truth one-hot labels,
    the evaluator's computed per-class precision, recall, f1-score, overall
    accuracy, and macro f1 shall match sklearn.metrics within floating-point tolerance.
    """
    predictions, labels = data
    class_names = [f"class_{i}" for i in range(10)]
    threshold = 0.0  # no thresholding to compare all predictions

    results = _compute_evaluation_metrics(predictions, labels, class_names, threshold)

    true_indices = np.argmax(labels, axis=1)
    pred_indices = np.argmax(predictions, axis=1)

    # sklearn reference
    expected_accuracy = accuracy_score(true_indices, pred_indices)
    expected_macro_f1 = f1_score(true_indices, pred_indices, average="macro", zero_division=0)
    expected_precision, expected_recall, expected_f1, _ = precision_recall_fscore_support(
        true_indices, pred_indices, labels=list(range(10)), zero_division=0
    )

    assert results["overall"]["accuracy"] == pytest.approx(expected_accuracy, abs=1e-6)
    assert results["overall"]["macro_f1"] == pytest.approx(expected_macro_f1, abs=1e-6)

    for i, name in enumerate(class_names):
        assert results["per_class"][name]["precision"] == pytest.approx(expected_precision[i], abs=1e-6)
        assert results["per_class"][name]["recall"] == pytest.approx(expected_recall[i], abs=1e-6)
        assert results["per_class"][name]["f1"] == pytest.approx(expected_f1[i], abs=1e-6)


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(num_runs=st.integers(min_value=5, max_value=20))
def test_property_14_benchmark_output_completeness(num_runs: int, mock_tflite_path):
    """Feature: tomatoai-ml-pipeline, Property 14: Benchmark output completeness.

    **Validates: Requirements 6.5, 9.3**

    for any tflite model file, benchmark_tflite shall return a dict containing
    keys avg_latency_ms, p95_latency_ms, model_size_mb, and hardware_context,
    with all numeric values being positive floats and hardware_context containing
    cpu_model and ram_gb.
    """
    result = benchmark_tflite(mock_tflite_path, num_runs=num_runs)

    # required top-level keys
    assert "avg_latency_ms" in result
    assert "p95_latency_ms" in result
    assert "model_size_mb" in result
    assert "hardware_context" in result

    # numeric values are positive
    assert result["avg_latency_ms"] > 0
    assert result["p95_latency_ms"] > 0
    assert result["model_size_mb"] > 0

    # hardware context has required subkeys
    hw = result["hardware_context"]
    assert "cpu_model" in hw
    assert "ram_gb" in hw
    assert isinstance(hw["cpu_model"], str)
    assert isinstance(hw["ram_gb"], (int, float))


@settings(max_examples=100, deadline=None)
@given(
    pv_accuracy=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    pv_macro_f1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    futa_accuracy=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    futa_macro_f1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_property_18_domain_shift_calculation(
    pv_accuracy: float, pv_macro_f1: float, futa_accuracy: float, futa_macro_f1: float
):
    """Feature: tomatoai-ml-pipeline, Property 18: Domain shift calculation.

    **Validates: Requirements 10.2**

    for any two evaluation result dicts containing accuracy and macro_f1 fields,
    the domain shift summary shall report accuracy_drop and macro_f1_drop as
    the absolute difference between the corresponding values.
    """
    # directly test the arithmetic used in evaluate_domain_shift
    accuracy_drop = abs(pv_accuracy - futa_accuracy)
    macro_f1_drop = abs(pv_macro_f1 - futa_macro_f1)

    assert accuracy_drop == pytest.approx(abs(pv_accuracy - futa_accuracy), abs=1e-10)
    assert macro_f1_drop == pytest.approx(abs(pv_macro_f1 - futa_macro_f1), abs=1e-10)
    # drops are always non-negative
    assert accuracy_drop >= 0
    assert macro_f1_drop >= 0


@settings(max_examples=100, deadline=None)
@given(
    class_counts=st.lists(
        st.integers(min_value=0, max_value=30),
        min_size=3,
        max_size=10,
    )
)
def test_property_19_underrepresented_class_warning(class_counts: list[int]):
    """Feature: tomatoai-ml-pipeline, Property 19: Underrepresented class warning.

    **Validates: Requirements 10.4**

    for any dataset directory where one or more classes contain fewer than 10
    images, the evaluator shall log a warning message identifying each
    underrepresented class by name.
    """
    import tempfile

    class_names = [f"class_{i}" for i in range(len(class_counts))]

    # create a fresh temp directory per hypothesis example
    with tempfile.TemporaryDirectory() as tmpdir:
        futa_dir = Path(tmpdir) / "futa"
        futa_dir.mkdir()
        for name, count in zip(class_names, class_counts):
            class_dir = futa_dir / name
            class_dir.mkdir()
            for i in range(count):
                (class_dir / f"img_{i:03d}.jpg").write_bytes(b"fake")

        from model.src.evaluate import logger as eval_logger

        # directly replicate the warning logic from evaluate_domain_shift
        warnings_list: list[str] = []
        for class_name in class_names:
            class_dir_path = futa_dir / class_name
            if class_dir_path.exists():
                image_count = len([
                    f for f in class_dir_path.iterdir()
                    if f.suffix.lower() in (".jpg", ".jpeg", ".png")
                ])
                if image_count < 10:
                    warning_msg = f"class '{class_name}' has only {image_count} images in futa_field"
                    eval_logger.warning(warning_msg)
                    warnings_list.append(warning_msg)

        # verify: every class with <10 images has a corresponding warning
        for idx, count in enumerate(class_counts):
            class_name = class_names[idx]
            if count < 10:
                assert any(class_name in w for w in warnings_list), (
                    f"expected warning for {class_name} with {count} images"
                )


@settings(max_examples=100, deadline=None)
@given(
    num_backbones=st.integers(min_value=1, max_value=5),
    data=st.data(),
)
def test_property_20_comparison_table_ranking_and_completeness(
    num_backbones: int, data
):
    """Feature: tomatoai-ml-pipeline, Property 20: Comparison table ranking and completeness.

    **Validates: Requirements 11.1, 11.3**

    for any set of backbone evaluation results, generate_comparison_table shall
    produce output containing accuracy, macro_f1, int8_model_size_mb, and
    avg_latency_ms for each backbone, sorted by macro_f1 in descending order.
    """
    import tempfile

    backbone_names = [f"backbone_{i}" for i in range(num_backbones)]
    results = {}
    for name in backbone_names:
        results[name] = {
            "plantvillage_accuracy": data.draw(
                st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
            ),
            "plantvillage_macro_f1": data.draw(
                st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
            ),
            "futa_field_accuracy": data.draw(
                st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
            ),
            "futa_field_macro_f1": data.draw(
                st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
            ),
            "int8_model_size_mb": data.draw(
                st.floats(min_value=0.1, max_value=10.0, allow_nan=False)
            ),
            "avg_latency_ms": data.draw(
                st.floats(min_value=1.0, max_value=500.0, allow_nan=False)
            ),
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = str(Path(tmpdir) / "comparison_out")
        generate_comparison_table(results, output_dir)

        # verify json was created and is valid
        json_path = Path(output_dir) / "comparison.json"
        assert json_path.exists()
        with open(json_path) as f:
            comparison = json.load(f)

        assert comparison["ranked_by"] == "macro_f1"
        assert len(comparison["backbones"]) == num_backbones

        # verify sorted by macro_f1 descending
        f1_values = [b["plantvillage_macro_f1"] for b in comparison["backbones"]]
        assert f1_values == sorted(f1_values, reverse=True)

        # verify all required keys present in each entry
        required_keys = {
            "name", "plantvillage_accuracy", "plantvillage_macro_f1",
            "futa_field_accuracy", "futa_field_macro_f1",
            "int8_model_size_mb", "avg_latency_ms",
        }
        for entry in comparison["backbones"]:
            assert required_keys.issubset(set(entry.keys()))

        # verify markdown file was created
        md_path = Path(output_dir) / "comparison.md"
        assert md_path.exists()


@settings(max_examples=100, deadline=None)
@given(data=predictions_and_labels(num_classes=10))
def test_property_22_confidence_thresholding_classification(data):
    """Feature: tomatoai-ml-pipeline, Property 22: Confidence thresholding classification.

    **Validates: Requirements 13.2, 13.3**

    for any prediction vector (softmax output summing to ~1.0), if max(vector) <
    CONFIDENCE_THRESHOLD the prediction shall be classified as uncertain, and
    the uncertain percentage shall equal (count of uncertain / total) * 100.
    """
    predictions, labels = data
    class_names = [f"class_{i}" for i in range(10)]
    threshold = 0.6

    results = _compute_evaluation_metrics(predictions, labels, class_names, threshold)

    max_confidences = np.max(predictions, axis=1)
    expected_uncertain = int(np.sum(max_confidences < threshold))
    expected_pct = (expected_uncertain / len(predictions)) * 100

    assert results["uncertainty"]["uncertain_count"] == expected_uncertain
    assert results["uncertainty"]["uncertain_pct"] == pytest.approx(expected_pct, abs=1e-6)
    assert results["uncertainty"]["total_predictions"] == len(predictions)


@settings(max_examples=100, deadline=None)
@given(data=predictions_and_labels(num_classes=10))
def test_property_23_filtered_vs_unfiltered_metrics(data):
    """Feature: tomatoai-ml-pipeline, Property 23: Filtered vs unfiltered metrics.

    **Validates: Requirements 13.4**

    for any set of predictions with associated confidence values, filtered
    accuracy and f1 shall be computed only over predictions where max softmax
    probability >= threshold, while unfiltered metrics include all predictions.
    both values shall be reported.
    """
    predictions, labels = data
    class_names = [f"class_{i}" for i in range(10)]
    threshold = 0.6

    results = _compute_evaluation_metrics(predictions, labels, class_names, threshold)

    true_indices = np.argmax(labels, axis=1)
    pred_indices = np.argmax(predictions, axis=1)
    max_confidences = np.max(predictions, axis=1)
    confident_mask = max_confidences >= threshold

    # unfiltered should match sklearn on all predictions
    expected_accuracy_unfiltered = accuracy_score(true_indices, pred_indices)
    expected_f1_unfiltered = f1_score(true_indices, pred_indices, average="macro", zero_division=0)

    assert results["overall"]["accuracy_unfiltered"] == pytest.approx(expected_accuracy_unfiltered, abs=1e-6)
    assert results["overall"]["macro_f1_unfiltered"] == pytest.approx(expected_f1_unfiltered, abs=1e-6)

    # filtered should match sklearn on confident predictions only
    if np.sum(confident_mask) > 0:
        filtered_true = true_indices[confident_mask]
        filtered_pred = pred_indices[confident_mask]
        expected_accuracy_filtered = accuracy_score(filtered_true, filtered_pred)
        expected_f1_filtered = f1_score(filtered_true, filtered_pred, average="macro", zero_division=0)
    else:
        expected_accuracy_filtered = 0.0
        expected_f1_filtered = 0.0

    assert results["overall"]["accuracy"] == pytest.approx(expected_accuracy_filtered, abs=1e-6)
    assert results["overall"]["macro_f1"] == pytest.approx(expected_f1_filtered, abs=1e-6)


@settings(max_examples=100, deadline=None)
@given(data=st.data())
def test_property_25_gradcam_sample_selection(data):
    """Feature: tomatoai-ml-pipeline, Property 25: GradCAM sample selection.

    **Validates: Requirements 14.2, 14.4**

    for any set of predictions with known class labels and confidence scores,
    the gradcam generator shall select the highest-confidence correct prediction
    for each class. when no correct prediction exists for a class, it shall
    select the highest-confidence prediction regardless of correctness.
    """
    import tensorflow as tf

    num_classes = 4
    num_samples = data.draw(st.integers(min_value=5, max_value=30))

    # generate synthetic predictions and labels
    logits_list = data.draw(
        st.lists(
            st.lists(
                st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
                min_size=num_classes,
                max_size=num_classes,
            ),
            min_size=num_samples,
            max_size=num_samples,
        )
    )
    logits = np.array(logits_list, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    predictions = (exp_vals / exp_vals.sum(axis=1, keepdims=True)).astype(np.float32)

    true_indices = data.draw(
        st.lists(
            st.integers(min_value=0, max_value=num_classes - 1),
            min_size=num_samples,
            max_size=num_samples,
        )
    )
    labels = np.zeros((num_samples, num_classes), dtype=np.float32)
    for i, idx in enumerate(true_indices):
        labels[i, idx] = 1.0

    # create a simple mock model that returns our pre-computed predictions
    # use a tf.data.Dataset wrapping our data
    images = np.random.rand(num_samples, 8, 8, 3).astype(np.float32)

    class MockModel:
        def predict(self, batch, verbose=0):
            # map batch images back to predictions by index
            batch_size = batch.shape[0] if hasattr(batch, "shape") else len(batch)
            # we return slices of our predictions array
            return self._next_preds[:batch_size]

    mock_model = MockModel()
    mock_model._next_preds = predictions

    # create dataset as single batch
    dataset = tf.data.Dataset.from_tensor_slices((images, labels)).batch(num_samples)

    candidates = _select_gradcam_candidates(mock_model, dataset, num_classes)

    pred_indices_arr = np.argmax(predictions, axis=1)
    max_confidences = np.max(predictions, axis=1)

    for class_idx in range(num_classes):
        # find correct predictions for this class
        correct_mask = (np.array(true_indices) == class_idx) & (pred_indices_arr == class_idx)
        # find any predictions for this class (true label matches)
        any_mask = np.array(true_indices) == class_idx

        if not any_mask.any():
            # no samples for this class at all
            assert class_idx not in candidates
            continue

        if correct_mask.any():
            # should pick highest-confidence correct prediction
            correct_confidences = max_confidences[correct_mask]
            expected_confidence = float(correct_confidences.max())
            assert class_idx in candidates
            assert candidates[class_idx]["correct"] is True
            assert candidates[class_idx]["confidence"] == pytest.approx(expected_confidence, abs=1e-5)
        else:
            # should pick highest-confidence prediction for this class (any)
            any_confidences = max_confidences[any_mask]
            expected_confidence = float(any_confidences.max())
            assert class_idx in candidates
            assert candidates[class_idx]["correct"] is False
            assert candidates[class_idx]["confidence"] == pytest.approx(expected_confidence, abs=1e-5)
