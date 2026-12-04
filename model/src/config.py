"""central configuration for the tomatoai ml pipeline.

all hyperparameters and constants live here. other modules import directly
from this file - no functions, no classes, just data.
"""

# model version - bump this when the architecture, class list, or input spec changes
MODEL_VERSION: str = "1.0.0"

# image and model architecture
IMAGE_SIZE: tuple[int, int] = (224, 224)
NUM_CLASSES: int = 10
SUPPORTED_BACKBONES: list[str] = ["mobilenetv2", "efficientnetb0", "resnet50"]

# training hyperparameters
BATCH_SIZE: int = 32
EPOCHS: int = 30
LEARNING_RATE: float = 1e-4

# dataset splitting
TRAIN_SPLIT: float = 0.70
VAL_SPLIT: float = 0.15
TEST_SPLIT: float = 0.15

# reproducibility
RANDOM_SEED: int = 42

# inference
CONFIDENCE_THRESHOLD: float = 0.6

# ordered class labels (index 0-9).
# this order must match tf.keras.utils.image_dataset_from_directory, which
# assigns indices by sorting the class directory names. python sorts uppercase
# before lowercase, so "Tomato_Yellow_Leaf_Curl_Virus" (capital y) precedes
# "Tomato_mosaic_virus" (lowercase m). getting this wrong silently swaps the
# two virus classes at inference time.
DISEASE_CLASSES: list[str] = [
    "Bacterial_spot",
    "Early_blight",
    "Healthy",
    "Late_blight",
    "Leaf_Mold",
    "Septoria_leaf_spot",
    "Spider_mites",
    "Target_Spot",
    "Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mosaic_virus",
]
