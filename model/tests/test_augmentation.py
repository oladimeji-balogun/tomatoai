"""property-based tests for augmentation pipeline."""

import numpy as np
import tensorflow as tf
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from model.src.augmentation import build_augmentation_pipeline


@given(
    images=arrays(
        dtype=np.float32,
        shape=st.tuples(
            st.integers(min_value=1, max_value=4),
            st.just(224),
            st.just(224),
            st.just(3),
        ),
        elements=st.floats(min_value=0.0, max_value=1.0, width=32),
    )
)
@settings(max_examples=100, deadline=None)
def test_property_augmentation_inference_identity(images):
    """Feature: tomatoai-ml-pipeline, Property 8: Augmentation inference identity

    for any image tensor in [0, 1], passing it through the augmentation
    pipeline with training=False shall return a tensor identical to the input.
    """
    pipeline = build_augmentation_pipeline(training=False)
    output = pipeline(images, training=False)
    np.testing.assert_array_equal(output.numpy(), images)
