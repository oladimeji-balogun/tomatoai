"""property-based tests for config module constants."""

import math
import re

from hypothesis import given, settings
from hypothesis import strategies as st

import model.src.config as config
from model.src.config import TEST_SPLIT, TRAIN_SPLIT, VAL_SPLIT

# all public constants exported by config module (no dunders, no private)
_PUBLIC_CONSTANTS = [
    name for name in dir(config) if not name.startswith("_")
]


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


_SCREAMING_SNAKE_CASE = re.compile(r"^[A-Z][A-Z0-9_]*$")


class TestConfigConstantNamingConvention:
    """Feature: tomatoai-ml-pipeline, Property 2: Config constant naming convention"""

    @settings(max_examples=100)
    @given(st.sampled_from(_PUBLIC_CONSTANTS))
    def test_constant_names_are_screaming_snake_case(self, name: str) -> None:
        """for any public constant exported by config module,
        its name shall match the pattern ^[A-Z][A-Z0-9_]*$ (screaming snake case).

        Feature: tomatoai-ml-pipeline, Property 2: Config constant naming convention
        """
        assert _SCREAMING_SNAKE_CASE.match(name), (
            f"constant '{name}' does not follow SCREAMING_SNAKE_CASE convention"
        )
