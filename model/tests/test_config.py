"""property-based tests for config module constants."""

import math

from hypothesis import given, settings
from hypothesis import strategies as st

from model.src.config import TEST_SPLIT, TRAIN_SPLIT, VAL_SPLIT


class TestConfigSplitsSumToUnity:
    """Feature: tomatoai-ml-pipeline, Property 1: Config splits sum to unity"""

    @settings(max_examples=100)
    @given(st.just((TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT)))
    def test_splits_sum_to_one(self, splits: tuple[float, float, float]) -> None:
        """for any set of split values exposed by config module,
        their sum shall equal 1.0 within floating-point tolerance.

        Feature: tomatoai-ml-pipeline, Property 1: Config splits sum to unity
        """
        train, val, test = splits
        total = train + val + test
        assert math.isclose(total, 1.0, rel_tol=1e-9), (
            f"splits sum to {total}, expected 1.0"
        )
