# Redox Flow Battery with Circular Rods

## Scientific Motivation

Redox flow batteries (RFBs) are large-scale electrochemical energy-storage systems whose performance depends strongly on electrode geometry, electrolyte transport, species transport, and electrochemical reactions. High-fidelity multiphysics simulations are expensive because they simultaneously solve fluid flow, mass transport, charge transport, and reaction kinetics.

The goal is to build a geometry-aware surrogate model that predicts battery behaviour for different electrode configurations and inlet conditions.

---

## Physics

Reference solutions are generated using **COMSOL**. The simulations solve coupled:

- Fluid flow (Navier–Stokes)
- Species transport
- Charge transport
- Electrochemical reaction kinetics (Butler–Volmer)

This is a **multiphysics** benchmark rather than a pure CFD problem.

---

## Geometry

The computational domain is a rectangular flow channel containing cylindrical rods that represent the solid phase of a distributed porous electrode.

| Property | Value |
|---|---|
| Rod diameter | Fixed (R = 0.07) |
| Rod positions | Variable |
| Rod count | 1, 3, or 5 |

The geometry changes significantly between samples, making explicit parameterisation difficult.

---

## Variable Parameters

The operator depends on:
- Porous-electrode geometry (Ω) — rod positions and count
- Inlet velocity profile (μ) — perturbed by random sinusoidal components

The inlet profile is **not fixed**. Random sinusoidal perturbations with varying amplitudes, frequencies, and phases are added, so the model must simultaneously learn geometry effects and operating-condition effects.

---

## Output Fields

| `id_train` | Field | Description |
|---|---|---|
| 0 | φ_e⁻ | Electrolyte potential (negative electrode) |
| 1 | η⁻ | Overpotential (negative electrode) |
| 2 | c_R | Reduced species concentration |
| 3 | u | x-velocity |
| 4 | v | y-velocity |
| 5 | p | Pressure |

---

## Why This Benchmark Is Difficult

This problem combines:
- Irregular geometry with internal solid obstacles
- Multiphysics coupling (fluid + electrochemical)
- Variable inlet conditions

It is substantially more difficult than a conventional CFD benchmark.

---

## Why ArGEnT Is Useful

The rod locations and counts vary between cases, making explicit geometry parameterisation difficult. ArGEnT directly encodes pore-scale geometry using point clouds and SDF values while simultaneously incorporating inlet-condition information through the branch network.

---

## Data

Datasets: `{nRods}c_VarU_Rec_forTrain.h5` (rectangular channel, variable inlet velocity). Extrapolation dataset: `3c_VarU_Arb_forTrain.h5` (arbitrary channel shape).

Each case contains:
- `xyd` — query point coordinates (x, y, SDF): shape (N_q, 3)
- `field` — target fields (6 fields): shape (N_q, 6)
- `boundaryPoints` — outer wall boundary vertices
- `OPParas` — inlet velocity profile (101 values)
- `GeoParas` — rod centre coordinates (2 × nRods values)

---

## Model Configuration

Hyperparameters are defined in [`model_params.toml`](model_params.toml).

**ArGEnT shared parameters:**

| Parameter | Value | Description |
|---|---|---|
| `dim_query` | 3 | (x, y, SDF) |
| `dim_kv` | 3 | (x, y, SDF) for geometry point cloud |
| `dim_pos` | 2 | (x, y) for RoPE |
| `dim_emb` | 128 | Transformer hidden dimension |
| `num_heads` | 4 | Attention heads |
| `depth` | 2 | Transformer layers |
| `max_freq` | 200 | Maximum RoPE frequency |
| `dim_Op` | 101 | Inlet velocity profile dimension (branch input) |

---

## Training

```bash
# Single job via SLURM (5 rods, field v, repeatID 0)
sbatch run.sh 0 False False 4 ArGEnT_cross 5

# Parameter sweep
bash submit.sh <repeatID_start> <repeatID_end> <partition>

# Direct Python
python train.py \
    --nRods 5 \
    --modelName ArGEnT_cross \
    --repeatID 0 \
    --id_train 4 \
    --useSAweight False \
    --batchSize_case 32 \
    --batchSize_point 3000 \
    --npointCloud_geoRep 5000 \
    --max_num_points -1
```

**Rods-specific argument:**

| Argument | Description |
|---|---|
| `--nRods` | Number of rods (1, 3, or 5) |

---

## Post-Processing

```bash
cd postProcess
jupyter notebook plotSolution.ipynb         # Predictions + extrapolation
jupyter notebook getErrors.ipynb            # Test errors (multi-nRods)
jupyter notebook plotErrorHistory.ipynb     # Training curves
jupyter notebook plotGeoSetup.ipynb         # Geometry visualisation
```

---

## Data Reference

The redox flow battery dataset was generated as part of this work using COMSOL. If you use this dataset, please cite:

```bibtex
@article{chen2026argent,
  title   = {ArGEnT: Arbitrary Geometry-encoded Transformer for Operator Learning},
  author  = {Chen, Wenqian and Wei, Zhi-Feng and Fu, Yucheng and Penwarden, Michael and Roy, Pratanu and Stinis, Panos},
  journal = {arXiv preprint arXiv:2602.11626},
  year    = {2026},
  doi     = {10.48550/arXiv.2602.11626},
  url     = {https://arxiv.org/abs/2602.11626}
}
```
