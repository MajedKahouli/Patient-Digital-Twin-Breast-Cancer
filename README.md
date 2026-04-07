# Patient Digital Twins for Simulation of Drug-Induced Tumor State Transitions in Breast Cancer

This repository contains the code, processed artifacts, and validation outputs used to reproduce the main analyses of the manuscript:

**“Patient Digital Twins for Simulation of Drug-Induced Tumor State Transitions in Breast Cancer”**

## Overview

This project implements a Patient Digital Twin (PDT) framework for breast cancer that simulates drug-induced tumor-state transitions in pathway space. Each patient is represented by a biologically structured state derived from transcriptomic data, candidate drugs are represented by LINCS-derived pathway perturbation vectors, and a patient-specific gating mechanism modulates drug effects before downstream scoring with a calibrated ExtraTrees outcome model.

The repository is organized to support reproducibility of:
- patient-state construction,
- LINCS perturbation mapping,
- PDT simulation,
- observed-drug and protocol-set validation,
- paper-ready result tables.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── .gitignore
├── environment.yml
├── Makefile
├── data/
│   ├── raw/
│   │   └── README.md
│   └── processed/
│       ├── frozen/
│       ├── lincs/
│       ├── dt_sim/
│       └── dt_sim_patientonly/
├── scripts/
├── results/
│   ├── tables/
│   └── figures/
├── paper/
│   └── manuscript/
└── docs/