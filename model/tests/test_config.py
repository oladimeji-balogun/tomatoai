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


# --- unit tests for config constant values and types ---


class TestConfigConstantValues:
    """unit tests verifying each config constant has the expected value and type."""

    def test_image_size(self) -> None:
        assert config.IMAGE_SIZE == (224, 224)
        assert isinstance(config.IMAGE_SIZE, tuple)

    def test_num_classes(self) -> None:
        assert config.NUM_CLASSES == 10
        assert isinstance(config.NUM_CLASSES, int)

    def test_batch_size(self) -> None:
        assert config.BATCH_SIZE == 32
        assert isinstance(config.BATCH_SIZE, int)

    def test_epochs(self) -> None:
        assert config.EPOCHS == 30
        assert isinstance(config.EPOCHS, int)

    def test_learning_rate(self) -> None:
        assert config.LEARNING_RATE == 1e-4
        assert isinstance(config.LEARNING_RATE, float)

    def test_train_split(self) -> None:
        assert config.TRAIN_SPLIT == 0.70
        assert isinstance(config.TRAIN_SPLIT, float)

    def test_val_split(self) -> None:
        assert config.VAL_SPLIT == 0.15
        assert isinstance(config.VAL_SPLIT, float)

    def test_test_split(self) -> None:
        assert config.TEST_SPLIT == 0.15
        assert isinstance(config.TEST_SPLIT, float)

    def test_random_seed(self) -> None:
        assert config.RANDOM_SEED == 42
        assert isinstance(config.RANDOM_SEED, int)

    def test_confidence_threshold(self) -> None:
        assert config.CONFIDENCE_THRESHOLD == 0.6
        assert isinstance(config.CONFIDENCE_THRESHOLD, float)

    def test_disease_classes_length(self) -> None:
        assert len(config.DISEASE_CLASSES) == 10

    def test_disease_classes_is_list_of_strings(self) -> None:
        assert isinstance(config.DISEASE_CLASSES, list)
        assert all(isinstance(c, str) for c in config.DISEASE_CLASSES)

    def test_disease_classes_no_duplicates(self) -> None:
        assert len(config.DISEASE_CLASSES) == len(set(config.DISEASE_CLASSES))

    def test_supported_backbones(self) -> None:
        assert config.SUPPORTED_BACKBONES == [
            "mobilenetv2", "efficientnetb0", "resnet50"
        ]
        assert isinstance(config.SUPPORTED_BACKBONES, list)
