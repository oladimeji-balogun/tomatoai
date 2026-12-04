"""guard test ensuring the declared class order matches the data loader.

the model learns class indices from tf.keras.utils.image_dataset_from_directory,
which orders classes by sorting the directory names. if config.DISEASE_CLASSES
drifts from that order, every index-to-name mapping (per-class metrics, the
confusion matrix, the mobile app labels) silently mislabels classes. this test
pins the two orderings together so the drift cannot recur unnoticed.
"""

import tensorflow as tf

from model.src.config import DISEASE_CLASSES, IMAGE_SIZE, NUM_CLASSES


def test_disease_classes_match_loader_ordering(tmp_path):
    """config order must equal the sorted directory order tf assigns."""
    # create one empty-ish class directory per declared class, each with a
    # single tiny image so image_dataset_from_directory accepts it.
    import numpy as np

    for class_name in DISEASE_CLASSES:
        class_dir = tmp_path / class_name
        class_dir.mkdir()
        img_array = np.zeros((8, 8, 3), dtype=np.uint8)
        img = tf.keras.utils.array_to_img(img_array)
        img.save(str(class_dir / "sample.jpg"))

    ds = tf.keras.utils.image_dataset_from_directory(
        tmp_path,
        label_mode="categorical",
        image_size=IMAGE_SIZE,
        batch_size=1,
        shuffle=False,
    )

    assert ds.class_names == DISEASE_CLASSES


def test_disease_classes_count_matches_num_classes():
    """the label list length must equal the configured class count."""
    assert len(DISEASE_CLASSES) == NUM_CLASSES
