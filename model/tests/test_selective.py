"""property-based and unit tests for model.src.selective module."""

import numpy as np
import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from model.src.selective import (
    coverage_risk_at_threshold,
    coverage_risk_curve,
    expected_calibration_error,
)


# -- strategies --


def softmax_vectors(num_classes: int = 10, min_size: int = 5, max_size: int = 50):
    """generate arrays of valid softmax probability vectors."""

    @st.composite
    def _inner(draw):
        n = draw(st.integers(min_value=min_size, max_value=max_size))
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
def matched_preds_and_labels(draw, num_classes: int = 6):
    """generate predictions and labels of the same row count."""
    n = draw(st.integers(min_value=5, max_value=40))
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
    preds = (exp_vals / exp_vals.sum(axis=1, keepdims=True)).astype(np.float32)

    indices = draw(
        st.lists(st.integers(min_value=0, max_value=num_classes - 1), min_size=n, max_size=n)
    )
    labels = np.zeros((n, num_classes), dtype=np.float32)
    for i, idx in enumerate(indices):
        labels[i, idx] = 1.0
    return preds, labels


# -- coverage_risk_at_threshold --


def test_threshold_zero_covers_everything():
    """a threshold of 0 retains every sample, so coverage is 1.0."""
    preds = np.array([[0.9, 0.1], [0.4, 0.6], [0.51, 0.49]], dtype=np.float32)
    labels = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)

    result = coverage_risk_at_threshold(preds, labels, threshold=0.0)

    assert result["coverage"] == 1.0
    assert result["covered_count"] == 3
    # all three predictions are correct here, so risk is zero
    assert result["selective_risk"] == pytest.approx(0.0)
    assert result["selective_accuracy"] == pytest.approx(1.0)


def test_high_threshold_can_cover_nothing():
    """when no confidence reaches the threshold, coverage is zero and risk is reported as zero."""
    preds = np.array([[0.6, 0.4], [0.55, 0.45]], dtype=np.float32)
    labels = np.array([[1, 0], [1, 0]], dtype=np.float32)

    result = coverage_risk_at_threshold(preds, labels, threshold=0.99)

    assert result["coverage"] == 0.0
    assert result["covered_count"] == 0
    assert result["selective_risk"] == 0.0
    assert result["selective_accuracy"] == 0.0


def test_selective_risk_matches_manual_count():
    """selective risk equals the error rate over covered samples."""
    # confidences: 0.9 correct, 0.8 wrong, 0.7 correct; all covered at 0.65
    preds = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7]], dtype=np.float32)
    labels = np.array([[1, 0], [0, 1], [0, 1]], dtype=np.float32)

    result = coverage_risk_at_threshold(preds, labels, threshold=0.65)

    # covered: all three (0.9, 0.8, 0.7). correct: sample 0 and sample 2. one wrong of three.
    assert result["covered_count"] == 3
    assert result["selective_risk"] == pytest.approx(1.0 / 3.0)
    assert result["selective_accuracy"] == pytest.approx(2.0 / 3.0)


@settings(suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(matched_preds_and_labels())
def test_coverage_and_risk_are_valid_probabilities(data):
    """coverage, risk, and accuracy always fall within [0, 1]."""
    preds, labels = data
    result = coverage_risk_at_threshold(preds, labels, threshold=0.5)

    assert 0.0 <= result["coverage"] <= 1.0
    assert 0.0 <= result["selective_risk"] <= 1.0
    assert 0.0 <= result["selective_accuracy"] <= 1.0


@settings(suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(matched_preds_and_labels())
def test_risk_and_accuracy_are_complementary_when_covered(data):
    """where anything is covered, selective risk and accuracy sum to one."""
    preds, labels = data
    result = coverage_risk_at_threshold(preds, labels, threshold=0.0)

    # threshold 0 always covers the full set
    assert result["coverage"] == 1.0
    assert result["selective_risk"] + result["selective_accuracy"] == pytest.approx(1.0)


# -- coverage_risk_curve --


@settings(suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(matched_preds_and_labels())
def test_coverage_is_monotonically_non_increasing(data):
    """raising the threshold can only keep or shrink coverage, never grow it."""
    preds, labels = data
    curve = coverage_risk_curve(preds, labels)

    coverages = [point["coverage"] for point in curve]
    for earlier, later in zip(coverages, coverages[1:]):
        assert later <= earlier + 1e-9


def test_curve_uses_default_threshold_grid():
    """the default sweep spans 0.00 to 0.99 in 0.01 steps."""
    preds = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    labels = np.array([[1, 0], [0, 1]], dtype=np.float32)

    curve = coverage_risk_curve(preds, labels)

    assert len(curve) == 100
    assert curve[0]["threshold"] == pytest.approx(0.0)
    assert curve[-1]["threshold"] == pytest.approx(0.99)


# -- expected_calibration_error --


def test_perfectly_calibrated_predictions_have_low_ece():
    """confidence that matches empirical accuracy yields near-zero ece."""
    # build a set where confidence 1.0 predictions are always correct
    preds = np.array([[1.0, 0.0]] * 10, dtype=np.float32)
    labels = np.array([[1, 0]] * 10, dtype=np.float32)

    result = expected_calibration_error(preds, labels, num_bins=10)

    assert result["ece"] == pytest.approx(0.0, abs=1e-6)


def test_overconfident_predictions_have_high_ece():
    """high confidence with low accuracy produces a large calibration gap."""
    # confidence 1.0 but every prediction is wrong
    preds = np.array([[1.0, 0.0]] * 10, dtype=np.float32)
    labels = np.array([[0, 1]] * 10, dtype=np.float32)

    result = expected_calibration_error(preds, labels, num_bins=10)

    # confidence 1.0, accuracy 0.0 -> gap of 1.0 in the top bin
    assert result["ece"] == pytest.approx(1.0, abs=1e-6)


@settings(suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(matched_preds_and_labels(), st.integers(min_value=1, max_value=20))
def test_ece_is_bounded(data, num_bins):
    """ece is a weighted mean of absolute gaps, so it stays within [0, 1]."""
    preds, labels = data
    result = expected_calibration_error(preds, labels, num_bins=num_bins)

    assert 0.0 <= result["ece"] <= 1.0


@settings(suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(matched_preds_and_labels())
def test_ece_bin_counts_sum_to_total(data):
    """every sample lands in exactly one bin."""
    preds, labels = data
    result = expected_calibration_error(preds, labels, num_bins=15)

    total_binned = sum(b["count"] for b in result["bins"])
    assert total_binned == preds.shape[0]


# -- error handling --


def test_mismatched_shapes_raise():
    """predictions and labels with different shapes fail loudly."""
    preds = np.array([[0.9, 0.1]], dtype=np.float32)
    labels = np.array([[1, 0, 0]], dtype=np.float32)

    with pytest.raises(ValueError, match="share shape"):
        coverage_risk_at_threshold(preds, labels, threshold=0.5)


def test_empty_input_raises():
    """an empty prediction set cannot yield selective metrics."""
    preds = np.empty((0, 10), dtype=np.float32)
    labels = np.empty((0, 10), dtype=np.float32)

    with pytest.raises(ValueError, match="empty"):
        coverage_risk_at_threshold(preds, labels, threshold=0.5)


def test_invalid_bin_count_raises():
    """a bin count below one is rejected."""
    preds = np.array([[0.9, 0.1]], dtype=np.float32)
    labels = np.array([[1, 0]], dtype=np.float32)

    with pytest.raises(ValueError, match="at least 1"):
        expected_calibration_error(preds, labels, num_bins=0)
