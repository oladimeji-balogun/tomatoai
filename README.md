# TomatoAI ML Pipeline

Machine learning pipeline for tomato plant disease classification, targeting deployment on mid-range Android devices via a quantized TFLite model. Classifies tomato leaf images into 10 disease categories using transfer learning with two-phase training across three backbone architectures (MobileNetV2, EfficientNetB0, ResNet50).

Built for SOCTHADICKconf'26.

## Hardware Requirements

- Python 3.12+
- 16GB RAM minimum (32GB recommended for training)
- NVIDIA GPU with CUDA support recommended for training (CPU works but is significantly slower)
- ~2GB disk space for PlantVillage dataset
- ~500MB for model artifacts

## Setup

```bash
# clone the repository
git clone <repo-url>
cd tomato-project

# install dependencies via poetry
poetry install
```

## Data Preparation

The pipeline uses the PlantVillage dataset (tomato subset, 10 classes). A download script pulls from HuggingFace and organizes images into class folders:

```bash
poetry run python model/scripts/download_dataset.py
```

This creates `model/data/plantvillage/` with one subdirectory per disease class:

```
model/data/plantvillage/
├── Bacterial_spot/
├── Early_blight/
├── Healthy/
├── Late_blight/
├── Leaf_Mold/
├── Septoria_leaf_spot/
├── Spider_mites/
├── Target_Spot/
├── Tomato_mosaic_virus/
└── Tomato_Yellow_Leaf_Curl_Virus/
```

For domain shift evaluation, place FUTA field-collected images in `model/data/futa_field/` using the same class folder structure. These images are used exclusively for evaluation, never for training.

## Training

Train a model with the two-phase strategy (5 epochs head-only warmup, then fine-tuning top 30 backbone layers):

```bash
poetry run python -m model.src.train \
    --backbone mobilenetv2 \
    --data-dir model/data/plantvillage \
    --output-dir output/mobilenetv2
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--backbone` | mobilenetv2 | One of: mobilenetv2, efficientnetb0, resnet50 |
| `--data-dir` | (required) | Path to image dataset directory |
| `--output-dir` | (required) | Path to save model artifacts and metadata |
| `--epochs` | 30 | Total training epochs (phase 1 + phase 2) |
| `--batch-size` | 32 | Training batch size |
| `--learning-rate` | 1e-4 | Initial learning rate |

Training produces:
- Best model checkpoint (Keras SavedModel format)
- `training_metadata.json` with all hyperparameters, dataset stats, final metrics, and hardware context
- TensorBoard logs in `output/<backbone>/logs/`

Training can be safely interrupted with Ctrl+C. The current model state will be saved before exit.

## Evaluation

Evaluation is performed programmatically via the `model.src.evaluate` module. It computes per-class precision/recall/F1, overall accuracy, macro F1, confidence thresholding, confusion matrix, GradCAM heatmaps, and TFLite benchmarks.

```python
from model.src.evaluate import (
    evaluate_model,
    evaluate_domain_shift,
    generate_gradcam,
    benchmark_tflite,
    generate_comparison_table,
)
```

Key functions:
- `evaluate_model()` - metrics, confusion matrix, confidence thresholding
- `evaluate_domain_shift()` - PlantVillage vs FUTA field comparison
- `generate_gradcam()` - per-class interpretability heatmaps
- `benchmark_tflite()` - inference latency and model size
- `generate_comparison_table()` - cross-backbone results table

## TFLite Conversion

Convert a trained Keras model to TFLite format (float32 + INT8 quantized):

```python
from model.src.convert import convert_to_tflite, build_representative_dataset

# float32 conversion
convert_to_tflite("output/mobilenetv2/best_model.keras", "output/mobilenetv2", quantize=False)

# int8 quantized conversion with calibration data
rep_dataset = build_representative_dataset("model/data/plantvillage", num_samples=100)
convert_to_tflite("output/mobilenetv2/best_model.keras", "output/mobilenetv2", quantize=True, representative_dataset_fn=rep_dataset)
```

The INT8 model targets < 5MB size and < 200ms inference latency on mid-range Android hardware.

## Testing

```bash
# run full test suite
poetry run pytest model/tests/ -v

# run only property-based tests
poetry run pytest model/tests/ -v -k "property"

# run a single test file
poetry run pytest model/tests/test_config.py -v
```

## Project Structure

```
model/
├── src/
│   ├── config.py          # central configuration (hyperparameters, constants)
│   ├── augmentation.py    # training augmentation pipeline
│   ├── dataset.py         # data loading, splitting, normalization
│   ├── model.py           # model factory (backbone selection, classification head)
│   ├── train.py           # two-phase training orchestrator (CLI entry point)
│   ├── evaluate.py        # metrics, GradCAM, benchmarking, comparison
│   └── convert.py         # TFLite export (float32 + INT8 quantization)
├── tests/                 # pytest + hypothesis test suite
├── scripts/
│   └── download_dataset.py
├── data/
│   ├── plantvillage/      # training data (10 class folders)
│   └── futa_field/        # field evaluation data (never used for training)
└── assets/                # exported tflite models
```

## Disease Classes

| Index | Class |
|-------|-------|
| 0 | Bacterial_spot |
| 1 | Early_blight |
| 2 | Healthy |
| 3 | Late_blight |
| 4 | Leaf_Mold |
| 5 | Septoria_leaf_spot |
| 6 | Spider_mites |
| 7 | Target_Spot |
| 8 | Tomato_mosaic_virus |
| 9 | Tomato_Yellow_Leaf_Curl_Virus |
