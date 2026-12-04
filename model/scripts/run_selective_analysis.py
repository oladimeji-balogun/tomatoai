"""selective classification and calibration analysis across backbones.

produces the evidence requested in review: a coverage-risk curve, expected
calibration error, and an explicit statement of where the 0.6 operating
threshold sits. the threshold sweep is computed on the validation split and
the operating point is then reported on the test split, so it is transparent
that the threshold is not tuned on the test set.

usage: poetry run python model/scripts/run_selective_analysis.py
"""

import json
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf

from model.src.config import (
    BATCH_SIZE,
    CONFIDENCE_THRESHOLD,
    DISEASE_CLASSES,
    SUPPORTED_BACKBONES,
)
from model.src.dataset import load_dataset
from model.src.evaluate import _collect_predictions
from model.src.model import BackbonePreprocess  # noqa: F401 - registers custom layer for model loading
from model.src.selective import (
    coverage_risk_at_threshold,
    coverage_risk_curve,
    expected_calibration_error,
)

logger = logging.getLogger(__name__)

DATA_DIR = "model/data/plantvillage"
OUTPUTS_ROOT = "model/outputs"

# target selective risk used to illustrate how a threshold could be chosen on
# validation. 0.01 means "retain only predictions where the model is wrong at
# most 1% of the time on validation".
TARGET_SELECTIVE_RISK: float = 0.01


def _threshold_for_target_risk(
    curve: list[dict[str, float]],
    target_risk: float,
) -> dict[str, float] | None:
    """pick the lowest threshold whose selective risk is at or below target.

    scanning from low to high threshold and keeping the first point that meets
    the risk target gives the maximum coverage for that risk level. returns None
    if no threshold reaches the target on this split.
    """
    for point in curve:
        if point["coverage"] > 0.0 and point["selective_risk"] <= target_risk:
            return point
    return None


def _plot_coverage_risk(
    curves: dict[str, list[dict[str, float]]],
    output_path: Path,
) -> None:
    """render accuracy-versus-coverage for each backbone onto one figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "mobilenetv2": "#15803D",
        "efficientnetb0": "#2563EB",
        "resnet50": "#DC2626",
    }
    labels = {
        "mobilenetv2": "MobileNetV2",
        "efficientnetb0": "EfficientNetB0",
        "resnet50": "ResNet50",
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    for backbone, curve in curves.items():
        # drop points with zero coverage so the line stays in the meaningful range
        points = [p for p in curve if p["coverage"] > 0.0]
        coverage = [p["coverage"] for p in points]
        accuracy = [p["selective_accuracy"] for p in points]
        ax.plot(
            coverage,
            accuracy,
            color=colors.get(backbone, "#374151"),
            label=labels.get(backbone, backbone),
            linewidth=1.8,
        )

    ax.set_xlabel("Coverage (fraction of predictions retained)")
    ax.set_ylabel("Selective Accuracy (on retained predictions)")
    ax.set_title("Accuracy versus Coverage (test set)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(output_path), dpi=300)
    plt.close(fig)
    logger.info("saved coverage-risk figure to %s", output_path)


def analyze_backbone(
    backbone: str,
    val_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
) -> dict | None:
    """run the selective and calibration analysis for one trained backbone.

    returns the result dict, or None if the trained model is missing.
    """
    output_dir = Path(OUTPUTS_ROOT) / backbone
    model_path = output_dir / f"{backbone}_best_model.keras"
    if not model_path.exists():
        logger.warning("skipping %s - no trained model at %s", backbone, model_path)
        return None

    logger.info("analyzing %s", backbone)
    model = tf.keras.models.load_model(str(model_path))

    val_preds, val_labels = _collect_predictions(model, val_ds)
    test_preds, test_labels = _collect_predictions(model, test_ds)

    val_curve = coverage_risk_curve(val_preds, val_labels)
    test_curve = coverage_risk_curve(test_preds, test_labels)

    # where does the fixed 0.6 threshold land on each split?
    operating_val = coverage_risk_at_threshold(val_preds, val_labels, CONFIDENCE_THRESHOLD)
    operating_test = coverage_risk_at_threshold(test_preds, test_labels, CONFIDENCE_THRESHOLD)

    # how a threshold could be selected on validation for a target risk
    selected = _threshold_for_target_risk(val_curve, TARGET_SELECTIVE_RISK)

    ece_test = expected_calibration_error(test_preds, test_labels)

    result = {
        "backbone": backbone,
        "fixed_threshold": CONFIDENCE_THRESHOLD,
        "operating_point": {
            "validation": operating_val,
            "test": operating_test,
        },
        "validation_selected_threshold": {
            "target_selective_risk": TARGET_SELECTIVE_RISK,
            "selected": selected,
        },
        "expected_calibration_error_test": ece_test["ece"],
        "curves": {
            "validation": val_curve,
            "test": test_curve,
        },
        "calibration_bins_test": ece_test["bins"],
    }

    analysis_path = output_dir / "selective_analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("saved selective analysis to %s", analysis_path)

    return result


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    logger.info("loading dataset for selective analysis...")
    _train_ds, val_ds, test_ds, _class_weights = load_dataset(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
    )

    test_curves: dict[str, list[dict[str, float]]] = {}
    summary: dict[str, dict] = {}

    for backbone in SUPPORTED_BACKBONES:
        result = analyze_backbone(backbone, val_ds, test_ds)
        if result is None:
            continue
        test_curves[backbone] = result["curves"]["test"]
        summary[backbone] = {
            "test_operating_point": result["operating_point"]["test"],
            "expected_calibration_error_test": result["expected_calibration_error_test"],
            "validation_selected_threshold": result["validation_selected_threshold"],
        }

    if not test_curves:
        logger.error("no trained models found. run training first.")
        return

    comparison_dir = Path(OUTPUTS_ROOT) / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    summary_path = comparison_dir / "selective_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("saved selective summary to %s", summary_path)

    _plot_coverage_risk(test_curves, comparison_dir / "coverage_risk_curve.png")

    logger.info("selective analysis complete.")


if __name__ == "__main__":
    main()
