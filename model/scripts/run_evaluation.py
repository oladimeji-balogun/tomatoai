"""end-to-end evaluation, conversion, and comparison orchestrator.

runs after training is complete. evaluates each backbone on the test set,
converts to tflite, benchmarks inference latency, and produces the final
comparison table.

usage: poetry run python model/scripts/run_evaluation.py
"""

import logging
import sys
from pathlib import Path

import tensorflow as tf

from model.src.config import BATCH_SIZE, DISEASE_CLASSES, IMAGE_SIZE, SUPPORTED_BACKBONES
from model.src.model import BackbonePreprocess  # noqa: F401 - registers custom layer for model loading
from model.src.convert import build_representative_dataset, convert_to_tflite
from model.src.dataset import load_dataset
from model.src.evaluate import (
    benchmark_tflite,
    evaluate_model,
    generate_comparison_table,
    generate_gradcam,
)

logger = logging.getLogger(__name__)

DATA_DIR = "model/data/plantvillage"
OUTPUTS_ROOT = "model/outputs"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    # load test split once for all evaluations
    logger.info("loading dataset for evaluation...")
    _train_ds, _val_ds, test_ds, _class_weights = load_dataset(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
    )

    comparison_results: dict[str, dict] = {}

    for backbone in SUPPORTED_BACKBONES:
        output_dir = Path(OUTPUTS_ROOT) / backbone
        model_path = output_dir / f"{backbone}_best_model.keras"

        if not model_path.exists():
            logger.warning("skipping %s - no trained model found at %s", backbone, model_path)
            continue

        logger.info("=" * 60)
        logger.info("evaluating backbone: %s", backbone)
        logger.info("=" * 60)

        # 1. evaluate on plantvillage test set
        eval_dir = output_dir / "evaluation"
        metrics = evaluate_model(
            model_path=str(model_path),
            test_ds=test_ds,
            output_dir=str(eval_dir),
            class_names=DISEASE_CLASSES,
        )
        logger.info(
            "%s - accuracy: %.4f, macro_f1: %.4f",
            backbone,
            metrics["overall"]["accuracy"],
            metrics["overall"]["macro_f1"],
        )

        # 2. generate gradcam visualizations
        gradcam_dir = output_dir / "gradcam"
        model = tf.keras.models.load_model(str(model_path))
        generate_gradcam(
            model=model,
            dataset=test_ds,
            output_dir=str(gradcam_dir),
            class_names=DISEASE_CLASSES,
        )

        # 3. convert to tflite
        tflite_dir = output_dir / "tflite"
        rep_dataset_fn = build_representative_dataset(
            data_dir=DATA_DIR,
            num_samples=100,
        )
        tflite_path = convert_to_tflite(
            model_path=str(model_path),
            output_dir=str(tflite_dir),
            quantize=True,
            representative_dataset_fn=rep_dataset_fn,
        )
        logger.info("tflite model saved to %s", tflite_path)

        # 4. benchmark tflite inference
        benchmark = benchmark_tflite(tflite_path=tflite_path, num_runs=100)
        logger.info(
            "%s tflite - avg: %.2fms, p95: %.2fms, size: %.2fMB",
            backbone,
            benchmark["avg_latency_ms"],
            benchmark["p95_latency_ms"],
            benchmark["model_size_mb"],
        )

        # collect for comparison table
        comparison_results[backbone] = {
            "plantvillage_accuracy": metrics["overall"]["accuracy"],
            "plantvillage_macro_f1": metrics["overall"]["macro_f1"],
            "futa_field_accuracy": 0.0,  # placeholder if no futa data available
            "futa_field_macro_f1": 0.0,
            "int8_model_size_mb": benchmark["model_size_mb"],
            "avg_latency_ms": benchmark["avg_latency_ms"],
        }

    # 5. generate comparison table across all backbones
    if comparison_results:
        comparison_dir = Path(OUTPUTS_ROOT) / "comparison"
        generate_comparison_table(comparison_results, str(comparison_dir))
        logger.info("comparison table saved to %s", comparison_dir)
    else:
        logger.error("no trained models found. run training first.")
        sys.exit(1)

    logger.info("evaluation pipeline complete.")


if __name__ == "__main__":
    main()
