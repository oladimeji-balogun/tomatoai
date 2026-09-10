"""dataset loading, splitting, normalization, and class weight computation.

uses tf.keras.utils.image_dataset_from_directory for loading, with deterministic
splits controlled by RANDOM_SEED. all returned datasets are normalized to [0, 1]
and prefetched with AUTOTUNE.
"""

import logging
import pathlib

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from model.src.config import (
    BATCH_SIZE,
    IMAGE_SIZE,
    RANDOM_SEED,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
)

logger = logging.getLogger(__name__)


def load_dataset(
    data_dir: str,
    train_split: float = TRAIN_SPLIT,
    val_split: float = VAL_SPLIT,
    test_split: float = TEST_SPLIT,
    batch_size: int = BATCH_SIZE,
    seed: int = RANDOM_SEED,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, dict[int, float]]:
    """load images, split into train/val/test, compute class weights.

    returns (train_ds, val_ds, test_ds, class_weights_dict).
    raises FileNotFoundError with descriptive message if data_dir is invalid.
    """
    data_path = pathlib.Path(data_dir)
    if not data_path.is_dir():
        raise FileNotFoundError(
            f"data directory not found: {data_dir}"
        )

    # load full dataset with deterministic shuffle
    full_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        label_mode="categorical",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    # extract class names and labels for class weight computation
    class_names = full_ds.class_names
    logger.info("loaded %d classes: %s", len(class_names), class_names)

    # collect all labels for class weight calculation
    all_labels = []
    for _, labels in full_ds.unbatch():
        all_labels.append(tf.argmax(labels).numpy())
    all_labels = np.array(all_labels)

    # compute class weights for imbalance handling
    unique_classes = np.unique(all_labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=all_labels,
    )
    class_weights_dict = {int(cls): float(w) for cls, w in zip(unique_classes, weights)}
    logger.info("class weights: %s", class_weights_dict)

    # compute split sizes
    total_batches = tf.data.experimental.cardinality(full_ds).numpy()
    train_size = int(total_batches * train_split)
    val_size = int(total_batches * val_split)

    # split the dataset deterministically
    train_ds = full_ds.take(train_size)
    val_ds = full_ds.skip(train_size).take(val_size)
    test_ds = full_ds.skip(train_size + val_size)

    logger.info(
        "split sizes (batches) - train: %d, val: %d, test: %d",
        train_size,
        val_size,
        tf.data.experimental.cardinality(test_ds).numpy(),
    )

    # normalize pixels to [0, 1]
    normalize = lambda x, y: (x / 255.0, y)
    train_ds = train_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)

    # prefetch for performance
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds, class_weights_dict
