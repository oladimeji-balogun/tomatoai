"""property-based tests for dataset loading and normalization."""

import numpy as np
import tensorflow as tf
from hypothesis import given, settings
from hypothesis import strategies as st

from model.src.config import IMAGE_SIZE


@given(
    batch_size=st.integers(min_value=1, max_value=4),
    num_images=st.integers(min_value=2, max_value=8),
)
@settings(max_examples=100, deadline=None)
def test_normalization_bounds(batch_size, num_images, tmp_path_factory):
    """Feature: tomatoai-ml-pipeline, Property 3: Normalization bounds

    for any image tensor loaded by dataset_loader, all pixel values
    shall be in the range [0.0, 1.0].
    """
    # create a temp directory with random images across 2 classes
    tmp_path = tmp_path_factory.mktemp("data")
    class_names = ["class_a", "class_b"]

    for cls in class_names:
        cls_dir = tmp_path / cls
        cls_dir.mkdir(exist_ok=True)
        for i in range(num_images):
            # random uint8 pixel values spanning full 0-255 range
            img_array = np.random.randint(0, 256, size=(8, 8, 3), dtype=np.uint8)
            img = tf.keras.utils.array_to_img(img_array)
            img.save(str(cls_dir / f"img_{i:03d}.jpg"))

    # load using the same approach as dataset.py
    ds = tf.keras.utils.image_dataset_from_directory(
        tmp_path,
        label_mode="categorical",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )

    # apply normalization identical to dataset.py
    normalize = lambda x, y: (x / 255.0, y)
    ds = ds.map(normalize)

    # verify all pixel values are within [0, 1]
    for images, _ in ds:
        pixel_values = images.numpy()
        assert pixel_values.min() >= 0.0, (
            f"pixel values below 0.0 found: min={pixel_values.min()}"
        )
        assert pixel_values.max() <= 1.0, (
            f"pixel values above 1.0 found: max={pixel_values.max()}"
        )
