# Patient Digital Twins for Drug-Induced Tumor State Transitions in Breast Cancer

Code and compact reproducibility outputs accompanying the manuscript **Patient Digital Twins for Simulation of Drug-Induced Tumor State Transitions in Breast Cancer**.

## Overview

This repository implements a transcriptomic Patient Digital Twin framework for breast cancer in which patient tumor state is represented in a 50-dimensional Hallmark pathway space and LINCS-derived drug perturbations are used to simulate patient-specific drug-induced state transitions.

The repository contains the frozen analysis scripts and compact result summaries supporting the manuscript. Large intermediate matrices, full patient-by-drug score tables, serialized models, and source datasets are intentionally not included.

## Reproducibility workflow

```text
21A  observed patient-drug construction
 ↓
21B  model-family and nested-CV development
 ↓
21C/21D  development and patient-state comparator branch
 ↓
24A  matched Real / Shuffled / Average / No-gate datasets
 ↓
24B  final full-cohort models
 ↓
24C  full-library scoring
 ↓
26   final mechanistic decomposition
 
24D-strict  out-of-fold full-library scoring
 ↓
24E-strict  clinical-coherence evaluation
 ↓
24F-strict  fold-stability diagnostics
```

The 24A-24C branch defines the final full-cohort PDT scorer. The 24D-24F branch provides strict out-of-fold therapeutic-ranking validation. Script 26 uses the final 24B Real-gate model and corresponding 24C Real-gate scores.

## Repository structure

- `scripts/` - frozen analysis scripts
- `results/` - compact CSV/JSON validation outputs used to verify reported results
- `environment.yml` - Conda environment specification

## Data

The workflow relies on processed breast-cancer transcriptomic/clinical data and LINCS-derived drug perturbation profiles. Large source and intermediate data files are not redistributed in this repository. Expected paths are documented directly in the analysis scripts.

## Important evaluation distinction

Full-cohort analyses are descriptive/model-characterization analyses. Clinical-coherence analyses reported from the strict 24D-24F branch use held-out full-library scoring with training-fold-only outcome-model preprocessing, model fitting, hyperparameter selection, and calibration.

## Reproducing the environment

```bash
conda env create -f environment.yml
conda activate repurpose-gpu
```

## Citation

Please cite the associated manuscript when using this code or derived results.

## Disclaimer

This framework is intended for retrospective computational research. It is not a clinical decision-support system and does not establish causal treatment benefit.
