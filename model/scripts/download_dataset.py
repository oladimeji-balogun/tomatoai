"""download plantvillage tomato subset from huggingface and organize into class folders.

pulls the plantvillage dataset (via DScomp380/plant_village mirror), filters to
tomato-only classes, and saves images into model/data/plantvillage/ with one
subdirectory per class.

requires: pip install datasets pillow
usage: poetry run python model/scripts/download_dataset.py
"""

import logging
import pathlib
import sys

from datasets import load_dataset

logger = logging.getLogger(__name__)

# the 10 tomato classes we care about (prefix in the full dataset is "Tomato___")
TOMATO_CLASSES: dict[str, str] = {
    "Tomato___Bacterial_spot": "Bacterial_spot",
    "Tomato___Early_blight": "Early_blight",
    "Tomato___healthy": "Healthy",
    "Tomato___Late_blight": "Late_blight",
    "Tomato___Leaf_Mold": "Leaf_Mold",
    "Tomato___Septoria_leaf_spot": "Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider_mites",
    "Tomato___Target_Spot": "Target_Spot",
    "Tomato___Tomato_mosaic_virus": "Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato_Yellow_Leaf_Curl_Virus",
}

OUTPUT_DIR = pathlib.Path("model/data/plantvillage")


def download_and_organize() -> None:
    """download the dataset and save tomato images into class folders."""
    logger.info("loading plantvillage dataset from huggingface...")
    ds = load_dataset("DScomp380/plant_village", split="train")

    # get label names from the dataset features
    label_names: list[str] = ds.features["label"].names
    logger.info("full dataset has %d images across %d classes", len(ds), len(label_names))

    # build mapping from label index to our folder name (tomato only)
    index_to_folder: dict[int, str] = {}
    for idx, name in enumerate(label_names):
        if name in TOMATO_CLASSES:
            index_to_folder[idx] = TOMATO_CLASSES[name]

    logger.info("filtering to %d tomato classes", len(index_to_folder))

    # create output directories
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for folder_name in TOMATO_CLASSES.values():
        (OUTPUT_DIR / folder_name).mkdir(exist_ok=True)

    # filter and save images
    saved_count = 0
    class_counts: dict[str, int] = {name: 0 for name in TOMATO_CLASSES.values()}

    for i, example in enumerate(ds):
        label_idx = example["label"]
        if label_idx not in index_to_folder:
            continue

        folder_name = index_to_folder[label_idx]
        image = example["image"]

        # save as jpeg
        class_counts[folder_name] += 1
        filename = f"{folder_name}_{class_counts[folder_name]:05d}.jpg"
        save_path = OUTPUT_DIR / folder_name / filename
        image.save(str(save_path), "JPEG", quality=95)
        saved_count += 1

        if saved_count % 500 == 0:
            logger.info("saved %d images...", saved_count)

    logger.info("done. saved %d tomato images to %s", saved_count, OUTPUT_DIR)
    logger.info("per-class counts:")
    for class_name, count in sorted(class_counts.items()):
        logger.info("  %s: %d", class_name, count)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    download_and_organize()
