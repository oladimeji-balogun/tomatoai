"""model packaging script for handoff.

produces a self-contained release artifact under model/outputs/release/
containing everything the android app project needs to integrate the model.

usage: poetry run python -m model.scripts.package_model
"""

import hashlib
import json
import logging
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from model.src.config import DISEASE_CLASSES, IMAGE_SIZE, MODEL_VERSION

logger = logging.getLogger(__name__)

BACKBONE = "mobilenetv2"
OUTPUTS_ROOT = Path("model/outputs")
RELEASE_DIR = OUTPUTS_ROOT / "release"


def _sha256(path: Path) -> str:
    """compute sha256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _write_json(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _copy_verified(src: Path, dst: Path) -> str:
    """copy file and return its sha256."""
    shutil.copy2(src, dst)
    digest = _sha256(dst)
    logger.info("copied %s -> %s (sha256: %s)", src.name, dst, digest)
    return digest


def _build_labels_file(dst: Path) -> None:
    """write ordered class labels, one per line."""
    dst.write_text("\n".join(DISEASE_CLASSES) + "\n")
    logger.info("labels file written to %s", dst)


def _build_model_card(
    training_meta: dict,
    eval_metrics: dict,
    comparison: dict,
    tflite_path: Path,
    tflite_sha256: str,
) -> dict:
    """assemble the model card from existing pipeline artifacts."""

    # pull mobilenetv2 row from comparison results
    backbone_row = next(
        b for b in comparison["backbones"] if b["name"] == BACKBONE
    )

    return {
        "model_version": MODEL_VERSION,
        "backbone": BACKBONE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "intended_use": (
            "offline tomato leaf disease classification on android devices "
            "in low-connectivity agricultural settings"
        ),
        "input_spec": {
            "image_size": list(IMAGE_SIZE),
            "channels": 3,
            "dtype": "uint8",
            "normalization": "handled internally by backbone preprocess layer",
        },
        "output_spec": {
            "shape": [1, len(DISEASE_CLASSES)],
            "dtype": "float32",
            "interpretation": "softmax probabilities, argmax gives predicted class index",
        },
        "class_labels": DISEASE_CLASSES,
        "performance": {
            "test_accuracy": eval_metrics["overall"]["accuracy"],
            "test_macro_f1": eval_metrics["overall"]["macro_f1"],
            "confidence_threshold": eval_metrics["confidence_threshold"],
            "uncertain_predictions_pct": eval_metrics["uncertainty"]["uncertain_pct"],
            "avg_latency_ms": backbone_row["avg_latency_ms"],
            "model_size_mb": backbone_row["int8_model_size_mb"],
        },
        "per_class_f1": {
            cls: round(vals["f1"], 4)
            for cls, vals in eval_metrics["per_class"].items()
        },
        "training": {
            "dataset": "PlantVillage (tomato subset)",
            "total_images": training_meta["dataset_stats"]["total_images"],
            "epochs": training_meta["hyperparameters"]["epochs"],
            "strategy": "two-phase transfer learning - head warmup then backbone fine-tuning",
            "trained_at": training_meta["timestamp"],
        },
        "artifact": {
            "filename": tflite_path.name,
            "sha256": tflite_sha256,
            "quantization": "int8",
        },
        "limitations": (
            "trained exclusively on PlantVillage controlled-condition images. "
            "performance on field-collected images may differ. "
            "not validated for non-tomato crops."
        ),
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    backbone_dir = OUTPUTS_ROOT / BACKBONE

    # resolve source paths
    tflite_src = backbone_dir / "tflite" / f"{BACKBONE}_best_model_int8.tflite"
    training_meta_src = backbone_dir / "training_metadata.json"
    eval_metrics_src = backbone_dir / "evaluation" / "metrics.json"
    comparison_src = OUTPUTS_ROOT / "comparison" / "comparison.json"
    treatment_rules_src = Path("model/data/treatment_rules.json")
    gradcam_src = backbone_dir / "gradcam"

    # validate all sources exist before writing anything
    missing = [p for p in [tflite_src, training_meta_src, eval_metrics_src, comparison_src, treatment_rules_src] if not p.exists()]
    if missing:
        for p in missing:
            logger.error("missing required artifact: %s", p)
        sys.exit(1)

    if not gradcam_src.is_dir():
        logger.error("missing gradcam directory: %s", gradcam_src)
        sys.exit(1)

    # prepare release directory - clean slate on each run
    if RELEASE_DIR.exists():
        shutil.rmtree(RELEASE_DIR)
    RELEASE_DIR.mkdir(parents=True)
    (RELEASE_DIR / "gradcam").mkdir()

    logger.info("packaging %s model to %s", BACKBONE, RELEASE_DIR)

    # copy tflite model
    tflite_dst = RELEASE_DIR / tflite_src.name
    tflite_sha256 = _copy_verified(tflite_src, tflite_dst)

    # write labels file
    _build_labels_file(RELEASE_DIR / "labels.txt")

    # copy treatment rules
    _copy_verified(treatment_rules_src, RELEASE_DIR / "treatment_rules.json")

    # copy gradcam heatmaps preserving class folder structure
    for class_dir in sorted(gradcam_src.iterdir()):
        if not class_dir.is_dir():
            continue
        dst_class_dir = RELEASE_DIR / "gradcam" / class_dir.name
        dst_class_dir.mkdir()
        for img in class_dir.glob("*.png"):
            shutil.copy2(img, dst_class_dir / img.name)
    logger.info("gradcam heatmaps copied")

    # load source artifacts for model card
    training_meta = _load_json(training_meta_src)
    eval_metrics = _load_json(eval_metrics_src)
    comparison = _load_json(comparison_src)

    # write model card
    model_card = _build_model_card(
        training_meta=training_meta,
        eval_metrics=eval_metrics,
        comparison=comparison,
        tflite_path=tflite_dst,
        tflite_sha256=tflite_sha256,
    )
    _write_json(RELEASE_DIR / "model_card.json", model_card)
    logger.info("model card written")

    # write release manifest
    manifest = {
        "packaged_at": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "backbone": BACKBONE,
        "files": {
            "model": tflite_dst.name,
            "labels": "labels.txt",
            "treatment_rules": "treatment_rules.json",
            "model_card": "model_card.json",
            "gradcam": "gradcam/",
        },
        "checksums": {
            tflite_dst.name: tflite_sha256,
            "treatment_rules.json": _sha256(RELEASE_DIR / "treatment_rules.json"),
        },
    }
    _write_json(RELEASE_DIR / "manifest.json", manifest)
    logger.info("manifest written")

    logger.info("release package ready at %s", RELEASE_DIR)
    logger.info(
        "contents: %s",
        [p.name for p in sorted(RELEASE_DIR.iterdir())],
    )


if __name__ == "__main__":
    main()
