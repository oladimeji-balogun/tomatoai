"""generates a 2x5 grid of sample leaf images, one per disease class."""

import os
import matplotlib.pyplot as plt
from PIL import Image

# anchor paths to the repo root so the script runs from any cwd.
# this file lives in <repo>/paper, so the repo root is one level up.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "model/data/plantvillage")
OUTPUT_DIR = os.path.join(REPO_ROOT, "paper-figures")

# ordered to match model class indices
CLASSES = [
    "Bacterial_spot",
    "Early_blight",
    "Healthy",
    "Late_blight",
    "Leaf_Mold",
    "Septoria_leaf_spot",
    "Spider_mites",
    "Target_Spot",
    "Tomato_mosaic_virus",
    "Tomato_Yellow_Leaf_Curl_Virus",
]

# display names for the grid
DISPLAY_NAMES = [
    "Bacterial Spot",
    "Early Blight",
    "Healthy",
    "Late Blight",
    "Leaf Mold",
    "Septoria Leaf Spot",
    "Spider Mites",
    "Target Spot",
    "Tomato Mosaic Virus",
    "TYLCV",
]

plt.rcParams.update({
    'font.size': 9,
    'font.family': 'serif',
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
})


def get_sample_image(class_name):
    """pick the 5th image from the class directory for a representative sample."""
    class_dir = os.path.join(DATA_DIR, class_name)
    images = sorted([f for f in os.listdir(class_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    # pick the 5th image (index 4) for variety, fall back to first
    idx = min(4, len(images) - 1)
    img_path = os.path.join(class_dir, images[idx])
    return Image.open(img_path)


def main():
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    fig.suptitle('Sample Images per Disease Class (PlantVillage Dataset)', fontsize=13, y=0.98)

    for i, (cls, name) in enumerate(zip(CLASSES, DISPLAY_NAMES)):
        row = i // 5
        col = i % 5
        ax = axes[row][col]

        img = get_sample_image(cls)
        ax.imshow(img)
        ax.set_title(name, fontsize=9, fontweight='bold', pad=4)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig9_sample_images_grid.png')
    plt.close()
    print("saved fig9_sample_images_grid.png")


if __name__ == "__main__":
    main()
