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

## 2026-06-22 - Property test for config split invariant

**Task reference:** 2.2 Write property test: config splits sum to unity
**Paper section:** 3.1 Methodology (verification strategy), 3.3 Correctness properties

### What was done

Implemented the first property-based test using Hypothesis in `model/tests/test_config.py`. the test validates Property 1 from the design document: TRAIN_SPLIT + VAL_SPLIT + TEST_SPLIT must equal 1.0 within floating-point tolerance. also added `[tool.pytest.ini_options]` with `pythonpath = ["."]` to pyproject.toml so test modules can import from `model.src.*` cleanly.

### Key decisions and rationale

- used `hypothesis.strategies.just()` to wrap the actual config values. this may look trivial for a fixed triple, but it establishes the pattern for all 25 property tests and would catch regressions if splits were ever made configurable or loaded from env.
- used `math.isclose` with rel_tol=1e-9 rather than exact equality to handle ieee 754 floating-point representation. 0.70 + 0.15 + 0.15 is exactly 1.0 in this case, but the tolerance future-proofs against split value changes.
- pytest pythonpath configuration was necessary because poetry doesn't auto-install the project as an editable package. the `["."]` root path makes `from model.src.config import ...` work across all test files.

### Quantitative observations (if any)

- test runs 100 hypothesis examples (as per design spec `max_examples=100`) in ~0.2 seconds.
- all existing tests (4 smoke + 1 property) pass with the pythonpath addition.

### Figures/tables this enables

- section 3.3 or 3.4 can reference the property-based testing methodology with concrete examples. "we verified 25 correctness properties using hypothesis, ensuring invariants hold across all valid inputs."
- appendix table of correctness properties can cite this as property 1.

### Open questions or next steps

- tasks 2.3-2.4 (optional): naming convention property test and unit tests for config values.
- task 3: augmentation module implementation is next required task.
- consider whether to consolidate all property tests into a single `test_properties.py` or keep them co-located with unit tests per module.

## 2026-06-22 - Property test for config naming convention

**Task reference:** 2.3 Write property test: config constant naming convention
**Paper section:** 3.1 Methodology (verification strategy), 3.3 Correctness properties

### What was done

Implemented Property 2 from the design document in `model/tests/test_config.py`. the test validates that every public constant exported by `config.py` follows SCREAMING_SNAKE_CASE naming convention (regex `^[A-Z][A-Z0-9_]*$`). uses `hypothesis.strategies.sampled_from()` to draw from the list of all public names in the config module, filtering out dunder and private attributes.

### Key decisions and rationale

- used `dir(config)` filtered by `not name.startswith("_")` to dynamically discover all public symbols. this means the test automatically covers new constants added to config without manual updates.
- `sampled_from` strategy is the right fit here - we have a finite set of real names to validate, not generated strings. hypothesis will still run 100 examples, sampling with replacement, which gives confidence across the full set.
- compiled the regex once at module level (`_SCREAMING_SNAKE_CASE`) to avoid per-example overhead. minor optimization but good practice.

### Quantitative observations (if any)

- 12 public constants currently exported by config module, all passing the naming convention check.
- test runs in ~0.19 seconds combined with the splits property test.

### Figures/tables this enables

- strengthens the "correctness properties" narrative in section 3.3. can cite 2 verified configuration invariants (value and naming) as part of the 25-property suite.
- appendix property table entry for property 2.

### Open questions or next steps

- task 2.4 (optional): unit tests for specific config values and types.
- task 3: augmentation module is the next required implementation task.
- the naming convention test also acts as a lint guard - if someone adds a lowercase constant to config, the property test fails immediately.

## 2026-06-22 - Unit tests for config constant values and types

**Task reference:** 2.4 Write unit tests for config constants
**Paper section:** 3.1 Methodology (verification strategy), 3.2 Hyperparameters

### What was done

Added a `TestConfigConstantValues` class to `model/tests/test_config.py` containing 14 unit tests that verify each config constant has the exact expected value and correct Python type. covers IMAGE_SIZE, NUM_CLASSES, BATCH_SIZE, EPOCHS, LEARNING_RATE, TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, RANDOM_SEED, CONFIDENCE_THRESHOLD, DISEASE_CLASSES, and SUPPORTED_BACKBONES. also verifies DISEASE_CLASSES has exactly 10 elements, contains only strings, and has no duplicates.

### Key decisions and rationale

- unit tests complement the existing property tests (properties 1 and 2) by pinning exact values rather than checking structural invariants. if someone changes BATCH_SIZE from 32 to 64, the unit test catches it while the property tests wouldn't.
- verified both value and type for each constant. this prevents subtle bugs where e.g. LEARNING_RATE becomes an int through accidental assignment.
- added a no-duplicates check on DISEASE_CLASSES as an extra integrity guard - duplicate labels would silently corrupt class mapping.
- kept assertions simple and one-concern-per-test for clear failure messages.

### Quantitative observations (if any)

- 16 total tests in test_config.py now (2 property + 14 unit), all passing in ~0.19 seconds.
- full test suite (including fixture smoke tests) passes cleanly.

### Figures/tables this enables

- the pinned constant values directly populate table 1 (hyperparameter summary) in the methodology section. reviewers can cross-reference the paper table against the test suite for reproducibility evidence.
- supports the "all configuration is centralized and tested" claim in section 3.

### Open questions or next steps

- task 3: augmentation module implementation is next in the dependency chain.
- config module is now fully tested (2 property tests + 14 unit tests). any future constant additions will be caught by the naming convention property test and should get a corresponding unit test added.

## 2026-06-22 - Augmentation pipeline for Nigerian field conditions

**Task reference:** 3.1 Create model/src/augmentation.py
**Paper section:** 3.2 Methodology (data augmentation), 3.3 Training strategy

### What was done

Implemented `model/src/augmentation.py` with a single public function `build_augmentation_pipeline(training: bool = True)` that returns a `tf.keras.Sequential` model. training mode stacks six Keras preprocessing layers designed to simulate the variability of field photography in Nigerian smallholder farms: brightness shifts (0.4), contrast jitter (0.3), horizontal+vertical flips, rotation (0.1), zoom (0.1), and gaussian noise (0.02). inference mode returns an empty Sequential acting as identity passthrough.

### Key decisions and rationale

- used keras preprocessing layers rather than tf.image ops or albumentation. these layers integrate directly into the model graph, meaning augmentation is only active during training=True calls and automatically disabled at inference. eliminates train/serve skew without needing explicit conditionals at prediction time.
- chose `tf.keras.Sequential` as the container rather than a functional model or raw layer list. Sequential gives us `.layers` introspection for testing and a clean callable interface. the empty Sequential for inference mode is the simplest identity representation.
- layer order follows the design spec exactly. brightness and contrast first (photometric), then geometric transforms (flip, rotate, zoom), then noise last. noise after geometric transforms avoids interpolation smoothing the noise out.
- GaussianNoise with stddev=0.02 is subtle enough to not degrade clean images but helps the model handle sensor noise from lower-end phone cameras common in the target deployment region.
- named the Sequential models ("augmentation_training" / "augmentation_inference") to make debugging model summaries easier.

### Quantitative observations (if any)

- 6 augmentation layers in training mode, 0 in inference mode.
- output shape preserved exactly (batch, 224, 224, 3) - verified programmatically.
- module imports and executes cleanly on cpu-only environment (~1.5s cold start for tf import).

### Figures/tables this enables

- table in section 3.2 listing each augmentation type with its parameter value and the field condition it simulates (e.g. RandomBrightness -> variable sunlight/shade in open fields).
- qualitative figure showing original vs augmented image samples across the 6 transforms.
- supports the "domain adaptation" argument in section 5 (discussion) - augmentations chosen specifically for nigerian farming conditions rather than generic imagenet augmentation.

### Open questions or next steps

- tasks 3.2-3.4 (optional): property tests for identity passthrough and output range preservation.
- task 4: dataset loading module that will apply this augmentation pipeline to the training split.
- consider whether to add a rescaling/clipping layer at the end to enforce [0,1] output range, or trust that the individual layers preserve bounds. current design relies on keras layer implementations respecting input range.
