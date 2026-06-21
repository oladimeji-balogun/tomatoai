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
