# Examples

This directory contains four benchmark problems that demonstrate ArGEnT's ability to learn solution operators over **variable, arbitrary geometries**.

---

## Problem Overview

| Problem | Domain | Physics | Fields | Geometry variation |
|---|---|---|---|---|
| [LidDriven](LidDriven/) | 2-D | Incompressible Navier–Stokes | u, v, p | Triangle/ trapezoid cavity  |
| [Rods](Rods/) | 2-D | Electrochemical + fluid flow | φ_e, η, c_R, u, v, p | Number and position of circular rods |
| [airfrans](airfrans/) | 2-D | Turbulent RANS (k-ω SST) | u, v, p, ν_t | Airfoil shape and angle of attack |
| [bracket](bracket/) | 3-D | Nonlinear static structural analysis | u_x, u_y, u_z, σ_vm | Bracket shpae |

---

## Common Structure

Each problem folder contains:

```
<Problem>/
├── train.py              # Training script
├── run.sh                # SLURM batch script (training)
├── submit.sh             # SLURM training job submission / sweep
├── model_params.toml     # Model hyperparameters for all supported models
├── dataLoader_ArGEnT.py  # Dataset class for ArGEnT
├── dataLoader_Transolver.py  # Dataset class for Transolver / Transolver+
├── dataLoader_PointDeepONet.py  # Dataset class for PointDeepONet
├── data/                 # (Optional) data preparation scripts
├── logs/                 # Training logs and model checkpoints (generated at runtime)
└── postProcess/          # Post-processing notebooks and scripts
    ├── funs.py           # Helper functions (load model, predict, plot)
    ├── plotSolution.ipynb
    ├── getErrors.ipynb
    ├── plotErrorHistory.ipynb
    └── plotGeoSetup.ipynb
```

---

## Supported Models

Supported `--modelName` values (availability depends on the example):

| `modelName` | Description |
|---|---|
| `ArGEnT_self` | ArGEnT with self-attention |
| `ArGEnT_cross` | ArGEnT with cross-attention |
| `ArGEnT_hybrid` | ArGEnT with hybrid attention |
| `Transolver` | Transolver baseline |
| `TransolverPlus` | Transolver+ baseline |
| `PointDeepONet` | PointDeepONet baseline |
| `standardDeepONet` | Standard DeepONet baseline (LidDriven and Rods only) |

---

## Running an Example

Each example provides two SLURM shell scripts:

| Script | Purpose |
|---|---|
| `run.sh` | Submit a **single** training job with explicit arguments |
| `submit.sh` | Submit a **parameter sweep** (loops over repeatIDs, models, fields) |

```bash
# Submit a single training job
cd Examples/LidDriven
sbatch run.sh 0 False False 0 ArGEnT_cross   # repeatID useSAweight useSOAP id_train modelName

# Submit a parameter sweep
bash submit.sh <repeatID_start> <repeatID_end> <partition>

# Post-processing
cd postProcess
jupyter notebook plotSolution.ipynb
```
