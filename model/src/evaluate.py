"""evaluation module for the tomatoai ml pipeline.

computes metrics, generates visualizations, benchmarks tflite inference,
and produces comparison tables across backbones.
"""

import json
import logging
import os
import platform
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from model.src.config import CONFIDENCE_THRESHOLD, DISEASE_CLASSES
from model.src.model import BackbonePreprocess  # noqa: F401 - registers custom layer for model loading

logger = logging.getLogger(__name__)


def evaluate_model(
    model_path: str,
    test_ds: tf.data.Dataset,
    output_dir: str,
    class_names: list[str] = DISEASE_CLASSES,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> dict:
    """compute metrics, confusion matrix, and per-class scores.

    loads the model from model_path, runs predictions on test_ds, applies
    confidence thresholding (predictions below threshold marked uncertain),
    and computes per-class precision/recall/f1 using sklearn.

    reports both filtered (excluding uncertain) and unfiltered metrics.
    saves metrics.json and confusion_matrix.png to output_dir.

    Args:
        model_path: path to saved keras model directory.
        test_ds: tf.data.Dataset yielding (images, one_hot_labels) batches.
        output_dir: directory to write metrics.json and confusion_matrix.png.
        class_names: ordered list of class label strings.
        confidence_threshold: softmax cutoff below which prediction is uncertain.

    Returns:
        dict with overall metrics, per_class metrics, and uncertainty stats.
    """
    model = tf.keras.models.load_model(model_path)
    logger.info("loaded model from %s", model_path)

    all_predictions, all_labels = _collect_predictions(model, test_ds)
    results = _compute_evaluation_metrics(
        all_predictions, all_labels, class_names, confidence_threshold
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # save metrics json
    metrics_path = output_path / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("saved metrics to %s", metrics_path)

    # generate and save confusion matrix
    true_indices = np.argmax(all_labels, axis=1)
    pred_indices = np.argmax(all_predictions, axis=1)
    cm = confusion_matrix(true_indices, pred_indices, labels=list(range(len(class_names))))
    _save_confusion_matrix(cm, class_names, output_path / "confusion_matrix.png")

    return results


def _collect_predictions(
    model: tf.keras.Model, dataset: tf.data.Dataset
) -> tuple[np.ndarray, np.ndarray]:
    """run model inference on full dataset, collecting predictions and labels."""
    all_preds = []
    all_labels = []
    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        all_preds.append(preds)
        all_labels.append(labels.numpy() if hasattr(labels, "numpy") else labels)
    return np.concatenate(all_preds, axis=0), np.concatenate(all_labels, axis=0)


def _compute_evaluation_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    confidence_threshold: float,
) -> dict:
    """compute filtered and unfiltered metrics from raw predictions and labels.

    Args:
        predictions: (N, num_classes) softmax probability arrays.
        labels: (N, num_classes) one-hot encoded ground truth.
        class_names: ordered class label strings.
        confidence_threshold: cutoff for uncertain classification.

    Returns:
        evaluation results dict matching the metrics json schema.
    """
    true_indices = np.argmax(labels, axis=1)
    pred_indices = np.argmax(predictions, axis=1)
    max_confidences = np.max(predictions, axis=1)

    total_predictions = len(predictions)
    confident_mask = max_confidences >= confidence_threshold
    uncertain_count = int(np.sum(~confident_mask))
    uncertain_pct = (uncertain_count / total_predictions) * 100 if total_predictions > 0 else 0.0

    # unfiltered metrics (all predictions)
    accuracy_unfiltered = float(accuracy_score(true_indices, pred_indices))
    macro_f1_unfiltered = float(f1_score(true_indices, pred_indices, average="macro", zero_division=0))

    # filtered metrics (only confident predictions)
    if np.sum(confident_mask) > 0:
        filtered_true = true_indices[confident_mask]
        filtered_pred = pred_indices[confident_mask]
        accuracy_filtered = float(accuracy_score(filtered_true, filtered_pred))
        macro_f1_filtered = float(f1_score(filtered_true, filtered_pred, average="macro", zero_division=0))
    else:
        accuracy_filtered = 0.0
        macro_f1_filtered = 0.0

    # per-class metrics (on filtered set)
    per_class = {}
    if np.sum(confident_mask) > 0:
        precision, recall, f1, _ = precision_recall_fscore_support(
            filtered_true, filtered_pred, labels=list(range(len(class_names))), zero_division=0
        )
        for i, name in enumerate(class_names):
            per_class[name] = {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
    else:
        for name in class_names:
            per_class[name] = {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    return {
        "overall": {
            "accuracy": accuracy_filtered,
            "macro_f1": macro_f1_filtered,
            "accuracy_unfiltered": accuracy_unfiltered,
            "macro_f1_unfiltered": macro_f1_unfiltered,
        },
        "per_class": per_class,
        "uncertainty": {
            "total_predictions": total_predictions,
            "uncertain_count": uncertain_count,
            "uncertain_pct": uncertain_pct,
        },
        "confidence_threshold": confidence_threshold,
    }


def _save_confusion_matrix(
    cm: np.ndarray, class_names: list[str], output_path: Path
) -> None:
    """render and save confusion matrix as a png image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    plt.savefig(str(output_path), dpi=100)
    plt.close(fig)
    logger.info("saved confusion matrix to %s", output_path)


def evaluate_domain_shift(
    model_path: str,
    plantvillage_test_ds: tf.data.Dataset,
    futa_field_dir: str,
    output_dir: str,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> dict:
    """compare model performance across plantvillage and futa field datasets.

    outputs domain_shift.json with per-dataset metrics and absolute differences.
    logs warning if any futa class has fewer than 10 images.

    Args:
        model_path: path to saved keras model directory.
        plantvillage_test_ds: tf.data.Dataset for plantvillage test split.
        futa_field_dir: path to futa field image directory (class subfolders).
        output_dir: directory to write domain_shift.json.
        confidence_threshold: softmax cutoff for uncertain classification.

    Returns:
        dict with plantvillage metrics, futa_field metrics, domain shift, and warnings.
    """
    model = tf.keras.models.load_model(model_path)
    logger.info("loaded model from %s for domain shift evaluation", model_path)

    class_names = DISEASE_CLASSES
    warnings_list: list[str] = []

    # check for underrepresented classes in futa field directory
    futa_path = Path(futa_field_dir)
    if futa_path.exists():
        for class_name in class_names:
            class_dir = futa_path / class_name
            if class_dir.exists():
                image_count = len([
                    f for f in class_dir.iterdir()
                    if f.suffix.lower() in (".jpg", ".jpeg", ".png")
                ])
                if image_count < 10:
                    warning_msg = f"class '{class_name}' has only {image_count} images in futa_field"
                    logger.warning(warning_msg)
                    warnings_list.append(warning_msg)

    # evaluate on plantvillage test set
    pv_preds, pv_labels = _collect_predictions(model, plantvillage_test_ds)
    pv_metrics = _compute_evaluation_metrics(pv_preds, pv_labels, class_names, confidence_threshold)

    # load and evaluate on futa field dataset
    from model.src.config import BATCH_SIZE, IMAGE_SIZE

    futa_ds = tf.keras.utils.image_dataset_from_directory(
        futa_field_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        class_names=class_names,
        shuffle=False,
    )
    # normalize to [0, 1]
    futa_ds = futa_ds.map(lambda x, y: (x / 255.0, y))

    futa_preds, futa_labels = _collect_predictions(model, futa_ds)
    futa_metrics = _compute_evaluation_metrics(futa_preds, futa_labels, class_names, confidence_threshold)

    # compute domain shift as absolute differences
    accuracy_drop = abs(pv_metrics["overall"]["accuracy"] - futa_metrics["overall"]["accuracy"])
    macro_f1_drop = abs(pv_metrics["overall"]["macro_f1"] - futa_metrics["overall"]["macro_f1"])

    result = {
        "plantvillage": {
            "accuracy": pv_metrics["overall"]["accuracy"],
            "macro_f1": pv_metrics["overall"]["macro_f1"],
            "per_class_f1": {
                name: pv_metrics["per_class"][name]["f1"] for name in class_names
            },
            "uncertain_pct": pv_metrics["uncertainty"]["uncertain_pct"],
        },
        "futa_field": {
            "accuracy": futa_metrics["overall"]["accuracy"],
            "macro_f1": futa_metrics["overall"]["macro_f1"],
            "per_class_f1": {
                name: futa_metrics["per_class"][name]["f1"] for name in class_names
            },
            "uncertain_pct": futa_metrics["uncertainty"]["uncertain_pct"],
        },
        "domain_shift": {
            "accuracy_drop": accuracy_drop,
            "macro_f1_drop": macro_f1_drop,
        },
        "warnings": warnings_list,
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    shift_path = output_path / "domain_shift.json"
    with open(shift_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("saved domain shift results to %s", shift_path)

    return result


def generate_gradcam(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    output_dir: str,
    class_names: list[str] = DISEASE_CLASSES,
) -> None:
    """generate per-class gradcam heatmaps.

    selects highest-confidence correct prediction per class.
    falls back to highest-confidence prediction if no correct one exists.
    saves to output_dir/<class_name>/ subdirectories.

    Args:
        model: compiled keras model for inference and gradient computation.
        dataset: tf.data.Dataset yielding (images, one_hot_labels) batches.
        output_dir: root directory for gradcam outputs.
        class_names: ordered list of class label strings.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_dir)
    num_classes = len(class_names)

    # collect all predictions with images and true labels
    candidates = _select_gradcam_candidates(model, dataset, num_classes)

    # find the last conv layer for gradcam
    last_conv_layer = _find_last_conv_layer(model)
    if last_conv_layer is None:
        logger.warning("no convolutional layer found in model, skipping gradcam")
        return

    for class_idx, class_name in enumerate(class_names):
        class_dir = output_path / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        candidate = candidates.get(class_idx)
        if candidate is None:
            logger.warning("no predictions found for class %s, skipping", class_name)
            continue

        image = candidate["image"]
        confidence = candidate["confidence"]
        is_correct = candidate["correct"]

        if not is_correct:
            logger.warning(
                "no correct prediction for class %s, using highest-confidence prediction (%.3f)",
                class_name, confidence,
            )

        # generate heatmap
        heatmap = _compute_gradcam_heatmap(model, image, class_idx, last_conv_layer)
        _save_gradcam_overlay(image, heatmap, class_dir / "gradcam.png", class_name, confidence)

    logger.info("saved gradcam heatmaps to %s", output_path)


def _select_gradcam_candidates(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    num_classes: int,
) -> dict[int, dict]:
    """select best candidate image per class for gradcam visualization.

    for each class, picks the highest-confidence correct prediction.
    if none exists, picks the highest-confidence prediction regardless.

    Returns:
        dict mapping class_idx to candidate dict with image, confidence, correct flag.
    """
    # track best correct and best overall per class
    best_correct: dict[int, dict] = {}
    best_any: dict[int, dict] = {}

    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        true_indices = np.argmax(labels.numpy() if hasattr(labels, "numpy") else labels, axis=1)
        pred_indices = np.argmax(preds, axis=1)
        max_confidences = np.max(preds, axis=1)

        for i in range(len(images)):
            true_class = int(true_indices[i])
            pred_class = int(pred_indices[i])
            confidence = float(max_confidences[i])
            image = images[i].numpy() if hasattr(images[i], "numpy") else images[i]

            # track best prediction for the true class (correct only)
            if pred_class == true_class:
                if true_class not in best_correct or confidence > best_correct[true_class]["confidence"]:
                    best_correct[true_class] = {
                        "image": image,
                        "confidence": confidence,
                        "correct": True,
                    }

            # track highest-confidence prediction for each true class (regardless)
            if true_class not in best_any or confidence > best_any[true_class]["confidence"]:
                best_any[true_class] = {
                    "image": image,
                    "confidence": confidence,
                    "correct": pred_class == true_class,
                }

    # merge: prefer correct, fallback to any
    candidates: dict[int, dict] = {}
    for class_idx in range(num_classes):
        if class_idx in best_correct:
            candidates[class_idx] = best_correct[class_idx]
        elif class_idx in best_any:
            candidates[class_idx] = best_any[class_idx]

    return candidates


def _find_last_conv_layer(model: tf.keras.Model) -> tf.keras.layers.Layer | None:
    """find the last convolutional layer in the model for gradcam."""
    # look in backbone first (layer index 1 in functional model)
    if len(model.layers) > 1 and hasattr(model.layers[1], "layers"):
        backbone = model.layers[1]
        for layer in reversed(backbone.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer
    # fallback to top-level search
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
    return None


def _compute_gradcam_heatmap(
    model: tf.keras.Model,
    image: np.ndarray,
    class_idx: int,
    last_conv_layer: tf.keras.layers.Layer,
) -> np.ndarray:
    """compute gradcam heatmap for a single image and target class.

    uses GradientTape on the full model forward pass, extracting the
    conv layer output via a separate call to the backbone sub-model.

    Returns:
        heatmap array of shape (H, W) normalized to [0, 1].
    """
    image_batch = tf.constant(np.expand_dims(image, axis=0), dtype=tf.float32)

    # find backbone sub-model and preprocess layer
    backbone_model = None
    preprocess_layer = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            backbone_model = layer
        if "preprocess" in layer.name:
            preprocess_layer = layer

    if backbone_model is None:
        return np.zeros(image.shape[:2], dtype=np.float32)

    # build a model from backbone input to last conv layer
    conv_model = tf.keras.Model(
        inputs=backbone_model.input,
        outputs=last_conv_layer.output,
    )

    # preprocess and get conv output
    if preprocess_layer is not None:
        preprocessed = preprocess_layer(image_batch)
    else:
        preprocessed = image_batch

    with tf.GradientTape() as tape:
        conv_output = conv_model(preprocessed, training=False)
        tape.watch(conv_output)
        # manually run the rest of the model (GAP -> Dense -> Dropout -> Dense)
        x = conv_output
        # find layers after backbone in the outer model
        past_backbone = False
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                past_backbone = True
                continue
            if past_backbone and not isinstance(layer, tf.keras.layers.InputLayer):
                x = layer(x, training=False)
        predictions = x
        class_score = predictions[:, class_idx]

    grads = tape.gradient(class_score, conv_output)
    if grads is None:
        return np.zeros(image.shape[:2], dtype=np.float32)

    # global average pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output_val = conv_output[0]
    heatmap = conv_output_val @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap).numpy()

    # relu and normalize
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    return heatmap


def _save_gradcam_overlay(
    image: np.ndarray,
    heatmap: np.ndarray,
    output_path: Path,
    class_name: str,
    confidence: float,
) -> None:
    """overlay heatmap on image and save as png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # original image
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")

    # heatmap resized to image dimensions
    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis], image.shape[:2]
    ).numpy().squeeze()

    axes[1].imshow(heatmap_resized, cmap="jet")
    axes[1].set_title("GradCAM heatmap")
    axes[1].axis("off")

    # overlay
    axes[2].imshow(image)
    axes[2].imshow(heatmap_resized, cmap="jet", alpha=0.4)
    axes[2].set_title(f"{class_name} ({confidence:.3f})")
    axes[2].axis("off")

    fig.tight_layout()
    plt.savefig(str(output_path), dpi=100)
    plt.close(fig)


def benchmark_tflite(
    tflite_path: str,
    num_runs: int = 100,
) -> dict:
    """measure inference latency and model size.

    runs inference num_runs times on random input, computes avg and p95 latency.
    logs warning if avg_latency_ms exceeds 200.

    Args:
        tflite_path: path to the .tflite model file.
        num_runs: number of inference iterations for benchmarking.

    Returns:
        dict with avg_latency_ms, p95_latency_ms, model_size_mb, hardware_context.

    Raises:
        RuntimeError: if the tflite model cannot be loaded.
    """
    tflite_file = Path(tflite_path)
    if not tflite_file.exists():
        raise RuntimeError(f"tflite model not found at {tflite_path}")

    model_size_mb = tflite_file.stat().st_size / (1024 * 1024)

    try:
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
    except Exception as e:
        raise RuntimeError(f"failed to load tflite model: {e}") from e

    input_details = interpreter.get_input_details()
    input_shape = input_details[0]["shape"]
    input_dtype = input_details[0]["dtype"]

    # generate random input matching model expectations
    rng = np.random.default_rng(seed=42)
    test_input = rng.random(input_shape).astype(input_dtype)

    # warmup
    interpreter.set_tensor(input_details[0]["index"], test_input)
    interpreter.invoke()

    # benchmark
    latencies: list[float] = []
    for _ in range(num_runs):
        interpreter.set_tensor(input_details[0]["index"], test_input)
        start = time.perf_counter()
        interpreter.invoke()
        end = time.perf_counter()
        latencies.append((end - start) * 1000)

    avg_latency_ms = float(np.mean(latencies))
    p95_latency_ms = float(np.percentile(latencies, 95))

    if avg_latency_ms > 200:
        logger.warning(
            "avg inference latency %.2fms exceeds 200ms target", avg_latency_ms
        )

    # gather hardware context
    try:
        cpu_model = platform.processor() or platform.machine()
    except Exception:
        cpu_model = "unknown"

    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    except ImportError:
        # fallback: read from /proc/meminfo on linux
        ram_gb = _get_ram_gb_fallback()

    hardware_context = {
        "cpu_model": cpu_model,
        "ram_gb": ram_gb,
    }

    result = {
        "avg_latency_ms": avg_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "model_size_mb": model_size_mb,
        "hardware_context": hardware_context,
    }

    logger.info(
        "tflite benchmark: avg=%.2fms, p95=%.2fms, size=%.2fMB",
        avg_latency_ms, p95_latency_ms, model_size_mb,
    )
    return result


def _get_ram_gb_fallback() -> float:
    """attempt to read total ram from /proc/meminfo on linux."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 1)
    except (OSError, ValueError):
        pass
    return 0.0


def generate_comparison_table(
    results: dict[str, dict],
    output_dir: str,
) -> None:
    """produce model comparison across backbones.

    saves comparison.json and comparison.md ranked by macro f1 descending.

    Args:
        results: dict mapping backbone name to a dict with keys:
            plantvillage_accuracy, plantvillage_macro_f1,
            futa_field_accuracy, futa_field_macro_f1,
            int8_model_size_mb, avg_latency_ms.
        output_dir: directory to write comparison.json and comparison.md.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # build list of backbone entries sorted by macro_f1 descending
    backbones = []
    for name, metrics in results.items():
        entry = {
            "name": name,
            "plantvillage_accuracy": metrics.get("plantvillage_accuracy", 0.0),
            "plantvillage_macro_f1": metrics.get("plantvillage_macro_f1", 0.0),
            "futa_field_accuracy": metrics.get("futa_field_accuracy", 0.0),
            "futa_field_macro_f1": metrics.get("futa_field_macro_f1", 0.0),
            "int8_model_size_mb": metrics.get("int8_model_size_mb", 0.0),
            "avg_latency_ms": metrics.get("avg_latency_ms", 0.0),
        }
        backbones.append(entry)

    # sort by plantvillage_macro_f1 descending (primary ranking metric)
    backbones.sort(key=lambda x: x["plantvillage_macro_f1"], reverse=True)

    comparison = {
        "ranked_by": "macro_f1",
        "backbones": backbones,
    }

    # save json
    json_path = output_path / "comparison.json"
    with open(json_path, "w") as f:
        json.dump(comparison, f, indent=2)

    # save markdown table
    md_path = output_path / "comparison.md"
    _write_comparison_markdown(backbones, md_path)

    logger.info("saved comparison table to %s", output_path)


def _write_comparison_markdown(backbones: list[dict], md_path: Path) -> None:
    """write a formatted markdown comparison table."""
    headers = [
        "Backbone",
        "PV Accuracy",
        "PV Macro F1",
        "FUTA Accuracy",
        "FUTA Macro F1",
        "INT8 Size (MB)",
        "Avg Latency (ms)",
    ]
    lines = [
        "# Model Comparison",
        "",
        "Ranked by macro F1 (descending).",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for entry in backbones:
        row = [
            entry["name"],
            f"{entry['plantvillage_accuracy']:.4f}",
            f"{entry['plantvillage_macro_f1']:.4f}",
            f"{entry['futa_field_accuracy']:.4f}",
            f"{entry['futa_field_macro_f1']:.4f}",
            f"{entry['int8_model_size_mb']:.2f}",
            f"{entry['avg_latency_ms']:.1f}",
        ]
        lines.append("| " + " | ".join(row) + " |")

    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
