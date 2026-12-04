"""two-phase training orchestrator for tomatoai pipeline.

phase 1: freeze backbone, train classification head only for 5 epochs.
phase 2: unfreeze top 30 layers, fine-tune at reduced learning rate for remaining epochs.

exports training_metadata.json with full reproducibility context on completion
or interruption.
"""

import argparse
import json
import logging
import os
import platform
import signal
import time
from datetime import datetime, timezone

import types
from typing import Any

import numpy as np
import tensorflow as tf

from model.src.config import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    SUPPORTED_BACKBONES,
)
from model.src.dataset import load_dataset
from model.src.model import build_model, freeze_backbone, unfreeze_top_layers

logger = logging.getLogger(__name__)

PHASE1_EPOCHS: int = 5
PHASE2_LR_MULTIPLIER: float = 0.1
FINE_TUNE_LAYERS: int = 30


def _build_callbacks(output_dir: str) -> list[tf.keras.callbacks.Callback]:
    """configure training callbacks for checkpointing, early stop, lr reduction, and logging."""
    checkpoint_path = os.path.join(output_dir, "best_model.keras")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=3,
            factor=0.5,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    # tensorboard is optional - add only if installed
    try:
        import tensorboard  # noqa: F401
        log_dir = os.path.join(output_dir, "logs")
        callbacks.append(tf.keras.callbacks.TensorBoard(log_dir=log_dir))
    except ImportError:
        logger.info("tensorboard not installed, skipping tensorboard callback")

    return callbacks


def _get_hardware_context() -> dict[str, str | float]:
    """collect hardware and environment info for metadata."""
    context: dict[str, str | float] = {
        "tensorflow_version": tf.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "cpu_model": platform.processor() or "unknown",
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3), 1),
    }

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        # best effort gpu name extraction
        try:
            details = tf.config.experimental.get_device_details(gpus[0])
            context["gpu_name"] = details.get("device_name", str(gpus[0]))
        except Exception:
            context["gpu_name"] = str(gpus[0])
    else:
        context["gpu_name"] = "none"

    # cuda version from env or tf build info
    cuda_version = os.environ.get("CUDA_VERSION", "")
    if not cuda_version:
        build_info = getattr(tf.sysconfig, "get_build_info", None)
        if build_info:
            info = build_info()
            cuda_version = info.get("cuda_version", "unknown")
    context["cuda_version"] = cuda_version or "unknown"

    return context


def export_training_metadata(
    output_dir: str,
    backbone: str,
    history: tf.keras.callbacks.History,
    dataset_stats: dict[str, Any],
    duration_seconds: float,
) -> None:
    """write training_metadata.json with full reproducibility context."""
    # extract final metrics from history
    val_accuracy = float(history.history.get("val_accuracy", [0.0])[-1])
    val_loss = float(history.history.get("val_loss", [0.0])[-1])

    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "backbone": backbone,
        "hyperparameters": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "train_split": 0.70,
            "val_split": 0.15,
            "test_split": 0.15,
            "random_seed": 42,
            "phase1_epochs": PHASE1_EPOCHS,
            "phase2_lr_multiplier": PHASE2_LR_MULTIPLIER,
            "fine_tune_layers": FINE_TUNE_LAYERS,
            "label_smoothing": 0.1,
            "dropout_rate": 0.3,
        },
        "dataset_stats": dataset_stats,
        "final_metrics": {
            "val_accuracy": val_accuracy,
            "val_loss": val_loss,
            "training_duration_seconds": round(duration_seconds, 2),
        },
        "hardware": _get_hardware_context(),
    }

    metadata_path = os.path.join(output_dir, "training_metadata.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("training metadata saved to %s", metadata_path)


def train(
    backbone: str,
    data_dir: str,
    output_dir: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> None:
    """orchestrate two-phase training.

    phase 1: head-only, 5 epochs with frozen backbone.
    phase 2: fine-tune top 30 layers, remaining epochs at lr * 0.1.
    exports training_metadata.json on completion or interruption.
    """
    os.makedirs(output_dir, exist_ok=True)
    start_time = time.time()

    # load data
    logger.info("loading dataset from %s", data_dir)
    train_ds, val_ds, _test_ds, class_weights = load_dataset(
        data_dir=data_dir,
        batch_size=batch_size,
    )

    # build dataset stats for metadata
    all_labels: list[int] = []
    for _, labels in train_ds.unbatch():
        all_labels.append(int(tf.argmax(labels).numpy()))
    for _, labels in val_ds.unbatch():
        all_labels.append(int(tf.argmax(labels).numpy()))
    for _, labels in _test_ds.unbatch():
        all_labels.append(int(tf.argmax(labels).numpy()))

    label_array = np.array(all_labels)
    unique, counts = np.unique(label_array, return_counts=True)
    per_class_counts = {str(int(c)): int(n) for c, n in zip(unique, counts)}

    dataset_stats = {
        "total_images": int(len(label_array)),
        "per_class_counts": per_class_counts,
        "class_weights": {str(k): round(v, 4) for k, v in class_weights.items()},
    }

    # build model
    logger.info("building model with backbone: %s", backbone)
    model = build_model(
        backbone=backbone,
        learning_rate=learning_rate,
    )

    # register sigint handler to save model state on interruption
    interrupted = {"flag": False}

    def _sigint_handler(signum: int, frame: types.FrameType | None) -> None:
        logger.warning("SIGINT received - saving model state before exit")
        interrupted["flag"] = True
        model_save_path = os.path.join(output_dir, f"{backbone}_interrupted_model.keras")
        model.save(model_save_path)
        logger.info("interrupted model saved to %s", model_save_path)

    original_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _sigint_handler)

    callbacks = _build_callbacks(output_dir)

    # phase 1: freeze backbone, train head only
    logger.info("phase 1: training head only for %d epochs", PHASE1_EPOCHS)
    freeze_backbone(model)

    # recompile after freezing to ensure optimizer state matches trainable vars
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    history_phase1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    if interrupted["flag"]:
        duration = time.time() - start_time
        export_training_metadata(output_dir, backbone, history_phase1, dataset_stats, duration)
        signal.signal(signal.SIGINT, original_handler)
        return

    # phase 2: unfreeze top layers, fine-tune at reduced lr
    phase2_epochs = epochs - PHASE1_EPOCHS
    phase2_lr = learning_rate * PHASE2_LR_MULTIPLIER
    logger.info(
        "phase 2: fine-tuning top %d layers for %d epochs at lr=%e",
        FINE_TUNE_LAYERS,
        phase2_epochs,
        phase2_lr,
    )
    unfreeze_top_layers(model, num_layers=FINE_TUNE_LAYERS)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=phase2_lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    history_phase2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        initial_epoch=PHASE1_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # save final model
    final_model_path = os.path.join(output_dir, f"{backbone}_best_model.keras")
    model.save(final_model_path)
    logger.info("final model saved to %s", final_model_path)

    # export metadata using phase 2 history (has final metrics)
    duration = time.time() - start_time
    export_training_metadata(output_dir, backbone, history_phase2, dataset_stats, duration)

    # restore original signal handler
    signal.signal(signal.SIGINT, original_handler)
    logger.info("training complete in %.1f seconds", duration)


def _parse_args() -> argparse.Namespace:
    """parse command-line arguments for training."""
    parser = argparse.ArgumentParser(
        description="train tomatoai disease classification model",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="mobilenetv2",
        choices=SUPPORTED_BACKBONES,
        help="backbone architecture to use",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="path to image dataset directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="path to save model artifacts and metadata",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="total number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="training batch size",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=LEARNING_RATE,
        help="initial learning rate",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    args = _parse_args()
    train(
        backbone=args.backbone,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
