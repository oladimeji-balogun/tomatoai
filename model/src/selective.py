"""selective classification and calibration metrics for the tomatoai pipeline.

these functions answer the reviewer concern that filtering uncertain
predictions inflates accuracy: they make the coverage-risk trade-off explicit
and quantify calibration. all functions are pure and operate on the softmax
predictions and one-hot labels already produced by the evaluation pipeline, so
they add no dependency on tensorflow or disk i/o.

definitions used here:
- confidence: the maximum softmax probability for a sample.
- coverage: the fraction of samples whose confidence is at or above a threshold
  (the fraction the model chooses to answer on).
- selective risk: the error rate computed only over the covered samples.
- expected calibration error (ece): the average gap between confidence and
  accuracy across equal-width confidence bins, weighted by bin population.
"""

import numpy as np


def _confidences_and_correctness(
    predictions: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """derive per-sample confidence and a boolean correctness mask.

    Args:
        predictions: (N, num_classes) softmax probabilities.
        labels: (N, num_classes) one-hot ground truth.

    Returns:
        (confidences, correct) where confidences is (N,) max softmax and
        correct is (N,) bool marking argmax prediction equal to argmax label.
    """
    if predictions.shape != labels.shape:
        raise ValueError(
            f"predictions and labels must share shape, got {predictions.shape} "
            f"and {labels.shape}"
        )
    if predictions.shape[0] == 0:
        raise ValueError("cannot compute selective metrics on an empty set")

    confidences = np.max(predictions, axis=1)
    pred_indices = np.argmax(predictions, axis=1)
    true_indices = np.argmax(labels, axis=1)
    correct = pred_indices == true_indices
    return confidences, correct


def coverage_risk_at_threshold(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """compute coverage, selective risk, and selective accuracy at one threshold.

    a sample is covered when its confidence is at or above the threshold.
    selective risk is the error rate over covered samples; when nothing is
    covered the risk is reported as 0.0 and accuracy as 0.0 with zero coverage
    so callers can detect the degenerate case from the coverage field.

    Args:
        predictions: (N, num_classes) softmax probabilities.
        labels: (N, num_classes) one-hot ground truth.
        threshold: confidence cutoff in [0, 1].

    Returns:
        dict with threshold, coverage, selective_risk, selective_accuracy,
        covered_count, and total_count.
    """
    confidences, correct = _confidences_and_correctness(predictions, labels)
    total = int(confidences.shape[0])

    covered = confidences >= threshold
    covered_count = int(np.sum(covered))

    if covered_count == 0:
        selective_accuracy = 0.0
        selective_risk = 0.0
    else:
        selective_accuracy = float(np.mean(correct[covered]))
        selective_risk = 1.0 - selective_accuracy

    return {
        "threshold": float(threshold),
        "coverage": covered_count / total,
        "selective_risk": selective_risk,
        "selective_accuracy": selective_accuracy,
        "covered_count": covered_count,
        "total_count": total,
    }


def coverage_risk_curve(
    predictions: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """sweep confidence thresholds and report the coverage-risk trade-off.

    this is the artifact the reviewer asked for: it shows how accuracy is
    bought with reduced coverage, so the jump from unfiltered to filtered
    accuracy can be read as a point on a curve rather than a standalone claim.

    Args:
        predictions: (N, num_classes) softmax probabilities.
        labels: (N, num_classes) one-hot ground truth.
        thresholds: optional explicit thresholds. defaults to 0.00..0.99 in
            0.01 steps so the full operating range is visible.

    Returns:
        list of per-threshold dicts as returned by coverage_risk_at_threshold,
        ordered by ascending threshold.
    """
    if thresholds is None:
        # exclude 1.0 since a strict >= 1.0 cut usually covers nothing useful
        thresholds = np.round(np.arange(0.0, 1.0, 0.01), 2)

    return [
        coverage_risk_at_threshold(predictions, labels, float(t))
        for t in thresholds
    ]


def expected_calibration_error(
    predictions: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 15,
) -> dict[str, float | list[dict[str, float]]]:
    """compute expected calibration error using equal-width confidence bins.

    ece is the population-weighted mean absolute gap between the average
    confidence and the accuracy within each bin. a low ece means the softmax
    confidences can be read as probabilities, which is what justifies using a
    confidence threshold as a reliability control at all.

    Args:
        predictions: (N, num_classes) softmax probabilities.
        labels: (N, num_classes) one-hot ground truth.
        num_bins: number of equal-width bins spanning [0, 1].

    Returns:
        dict with ece and a per-bin breakdown (bin_lower, bin_upper, count,
        avg_confidence, accuracy).
    """
    if num_bins < 1:
        raise ValueError(f"num_bins must be at least 1, got {num_bins}")

    confidences, correct = _confidences_and_correctness(predictions, labels)
    total = confidences.shape[0]

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []

    for i in range(num_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]
        # include the right edge in the final bin so confidence 1.0 is counted
        if i == num_bins - 1:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences >= lower) & (confidences < upper)

        count = int(np.sum(in_bin))
        if count == 0:
            avg_confidence = 0.0
            accuracy = 0.0
        else:
            avg_confidence = float(np.mean(confidences[in_bin]))
            accuracy = float(np.mean(correct[in_bin]))
            ece += (count / total) * abs(avg_confidence - accuracy)

        bins.append({
            "bin_lower": float(lower),
            "bin_upper": float(upper),
            "count": count,
            "avg_confidence": avg_confidence,
            "accuracy": accuracy,
        })

    return {"ece": float(ece), "num_bins": num_bins, "bins": bins}
