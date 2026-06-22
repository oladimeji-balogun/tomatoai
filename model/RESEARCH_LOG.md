# TomatoAI Research Log

Paper: "An AI-Powered Offline Diagnostic Tool for Early Detection of Tomato Diseases to Support Sustainable Agriculture in Low-Connectivity Regions"
Authors: Prof. Obe O.O, Oladimeji Balogun
Venue: SOCTHADICKconf'26, University of Ibadan, October 18-21 2026

---

## How to use this log

Each entry records a development milestone and maps it to the paper section it informs.
Append new entries at the bottom. Use the template below.

### Entry template

```
## [DATE] - [SHORT TITLE]

**Task reference:** (spec task number)
**Paper section:** (e.g., 3.1 Methodology, 4.2 Results)

### What was done


### Key decisions and rationale


### Quantitative observations (if any)


### Figures/tables this enables


### Open questions or next steps

```

---

## Entries

(append below this line)

## 2026-06-21 - Project structure and module scaffolding

**Task reference:** 1.1 Create directory structure and __init__.py files
**Paper section:** 3.1 Methodology (implementation architecture)

### What was done

Created the full directory layout for the ML pipeline codebase. Established `model/src/` for reusable pipeline modules, `model/tests/` for unit and property-based tests (with empty conftest.py ready for shared fixtures), `model/data/` for dataset storage, `model/assets/` for exported tflite artifacts, and `model/notebooks/` for experiment notebooks. All directories include either `__init__.py` or `.gitkeep` to ensure they are tracked in version control.

### Key decisions and rationale

- separated src/ from tests/ to enforce clean import boundaries and make it obvious what is library code vs verification code.
- notebooks/ exists but will only import from src/ modules, never contain standalone logic. this keeps the codebase publication-grade and reproducible.
- .gitkeep files used for data/, assets/, notebooks/ since they hold generated or downloaded artifacts that shouldnt be committed but the directories need to exist for scripts to write into.

### Quantitative observations (if any)

n/a - structural task only.

### Figures/tables this enables

n/a directly, but the clean structure supports the "reproducibility" narrative in section 3 and enables the directory layout figure in the methodology section.

### Open questions or next steps

- task 1.2: populate conftest.py with shared test fixtures (tiny_model, sample_images_dir, etc.)
- decide whether to add a top-level model/__init__.py or keep model/ as a namespace-only directory.

## 2026-06-21 - Shared test fixtures for pipeline verification

**Task reference:** 1.2 Create conftest.py with shared test fixtures
**Paper section:** 3.1 Methodology (testing infrastructure), 3.4 Evaluation methodology

### What was done

Implemented four pytest fixtures in `model/tests/conftest.py` that form the testing foundation for the entire pipeline:

- `tiny_model` - minimal keras model with the real architecture's input (224,224,3) and output (10-class softmax) shapes, using GAP + Dense(128) + Dropout + Dense(10) head. avoids loading heavyweight imagenet backbones in tests.
- `sample_images_dir` - creates a temp directory with 10 class folders (matching plantvillage tomato subset classes) containing 5 synthetic 8x8 jpeg images each. exercises data loading paths without filesystem coupling.
- `sample_predictions` - generates 50 synthetic softmax probability vectors with matching one-hot labels using a seeded rng. ensures evaluation metric tests are deterministic.
- `mock_tflite_path` - converts the tiny_model to a float32 tflite file on disk. enables benchmark and conversion tests without real training.

Also wrote a smoke test file (`test_fixtures_smoke.py`) to verify all fixtures produce correct shapes and structures. all 4 tests pass.

### Key decisions and rationale

- tiny_model mirrors the classification head structure from the design (GAP -> Dense(128, relu) -> Dropout(0.3) -> Dense(10, softmax)) so downstream tests exercise realistic model topology without needing imagenet weights.
- used 8x8 images in sample_images_dir rather than full 224x224 to keep test execution fast. the data loading module will resize anyway.
- seeded the rng (seed=42) in sample_predictions to make property tests deterministic across runs.
- used `tmp_path` pytest built-in for automatic cleanup rather than manual tempdir management.

### Quantitative observations (if any)

- full fixture smoke test suite runs in ~3.2 seconds (dominated by tflite conversion in mock_tflite_path).
- 10 classes x 5 images = 50 synthetic images total for data loading tests.

### Figures/tables this enables

n/a directly - but these fixtures underpin all property-based test results that will appear in section 4 (evaluation) and demonstrate testing methodology in section 3.

### Open questions or next steps

- task 2: implement config.py with all constants (these fixtures reference the expected class count and image size but config.py will be the single source of truth).
- consider whether conftest fixtures should import from config.py once it exists, or stay independent for isolation.

## 2026-06-22 - Central configuration module

**Task reference:** 2.1 Create model/src/config.py with all constants
**Paper section:** 3.1 Methodology (experimental setup), 3.2 Hyperparameters

### What was done

Created `model/src/config.py` as the single source of truth for all pipeline hyperparameters and constants. the module is pure data - no functions, no classes. other modules import constants directly. defined: IMAGE_SIZE (224,224), NUM_CLASSES (10), BATCH_SIZE (32), EPOCHS (30), LEARNING_RATE (1e-4), split ratios (0.70/0.15/0.15), RANDOM_SEED (42), CONFIDENCE_THRESHOLD (0.6), DISEASE_CLASSES (10 ordered labels from plantvillage tomato subset), and SUPPORTED_BACKBONES (mobilenetv2, efficientnetb0, resnet50).

### Key decisions and rationale

- pure module-level constants with type annotations. no config class, no dataclass, no env loading - keeps it dead simple and importable without instantiation.
- SCREAMING_SNAKE_CASE enforced as per requirement 1.9 and python convention for module-level constants.
- CONFIDENCE_THRESHOLD set at 0.6 as the boundary between "confident" and "uncertain" predictions. this is a tunable value for the paper's confidence analysis.
- disease class ordering matches the alphabetical directory listing from plantvillage kaggle dataset. this ensures label indices are consistent across data loading and evaluation.
- splits sum to exactly 1.0 (0.70 + 0.15 + 0.15) for clean partitioning with no leftover samples.

### Quantitative observations (if any)

- 3 backbone architectures to compare (mobilenetv2, efficientnetb0, resnet50) - this drives the comparison table in results.
- 30 epochs with patience=5 early stopping means actual training likely 15-25 epochs per backbone.
- 1e-4 learning rate is standard for transfer learning fine-tuning literature.

### Figures/tables this enables

- table 1 (hyperparameter summary) in methodology section - can be generated directly from this module.
- table 2 (backbone comparison) is shaped by SUPPORTED_BACKBONES.
- the confidence threshold analysis in section 4 uses CONFIDENCE_THRESHOLD as the cutoff.

### Open questions or next steps

- task 2.2-2.4: optional property and unit tests for config validation (splits sum to 1.0, naming convention).
- task 3: augmentation module is next in the dependency chain.
- consider whether to parameterize CONFIDENCE_THRESHOLD via CLI for sensitivity analysis in the paper.
