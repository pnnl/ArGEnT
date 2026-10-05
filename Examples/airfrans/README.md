# Turbulent Airfoil Flow (AirfRANS)

## Scientific Motivation

In practical aerodynamic design, engineers need to evaluate many airfoil geometries under different flow conditions. High-fidelity CFD simulations are expensive because each geometry requires a new mesh and a new flow solve. The goal of this benchmark is to learn a surrogate operator that predicts the turbulent flow field for previously unseen airfoil geometries and freestream conditions.

---

## Physics

Incompressible turbulent flow with the **k-ω SST** turbulence model.

| Parameter | Range |
|---|---|
| Reynolds number | 2×10⁶ ≤ Re ≤ 6×10⁶ |
| Angle of attack | −5° ≤ α ≤ 15° |
| Mach number | < 0.3 (incompressible) |

Reference solutions are generated using CFD with the k-ω SST turbulence model.

---

## Geometry

The dataset contains approximately 1000 airfoils generated from NACA 4-digit and 5-digit families. Each airfoil has a different shape. The computational domain extends around the airfoil and includes the wake region.

---

## Variable Parameters

The operator depends on:
- Airfoil geometry (Ω)
- Freestream velocity components (U_∞, V_∞) — encodes both magnitude and angle of attack

---

## Output Fields

| `id_train` | Field | Description |
|---|---|---|
| 0 | ū | Reynolds-averaged streamwise velocity |
| 1 | v̄ | Reynolds-averaged transverse velocity |
| 2 | p̄ | Pressure |
| 3 | ν_t | Turbulent eddy viscosity |

---

## Why This Benchmark Is Difficult

The problem contains strong geometry variation, boundary-layer effects, flow separation, wake structures, and turbulence modelling. The wake region is particularly challenging because small geometry changes can produce significant downstream differences.

---

## Why ArGEnT Is Useful

Traditional geometry-parameterised models often struggle when the geometry changes significantly. ArGEnT directly encodes geometry through point clouds and SDF values and can evaluate the solution at arbitrary query points without requiring a fixed mesh. The geometry point cloud for cross-attention (keys/values) is sampled in the near-body region (x ∈ [−0.1, 1.1], y ∈ [−0.25, 0.25]) independently from the query points where the solution is evaluated.

---

## Data

Dataset: `airfrans_full.h5` with companion manifest JSON.

Each case contains:
- `xyd` — query point coordinates (x, y, SDF): shape (N_q, 3)
- `field` — target fields (ū, v̄, p̄, ν_t): shape (N_q, 4)
- `boundaryPoints` — airfoil surface boundary vertices
- `OPParas` — freestream velocity (U_∞, V_∞)
- `GeoParas` — geometric parameters

**Dataset path:** please update to your local path (default in `train.py`: `data/airfrans_full.h5`).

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
| `dim_Op` | 2 | Freestream velocity (U_∞, V_∞) |

---

## Training

```bash
# Single job via SLURM (field ū, repeatID 0)
sbatch run.sh 0 True False 0 ArGEnT_cross

# Parameter sweep
bash submit.sh <repeatID_start> <repeatID_end> <partition>

# Direct Python
python train.py \
    --modelName ArGEnT_cross \
    --repeatID 0 \
    --id_train 0 \
    --useSAweight True \
    --batchSize_case 32 \
    --batchSize_point 3000 \
    --npointCloud_geoRep 3000 \
    --max_num_points -1
```

---

## Post-Processing

```bash
cd postProcess
jupyter notebook plotSolution.ipynb      # Visualise predictions + sampling study
jupyter notebook getErrors.ipynb         # Compute test errors
jupyter notebook plotErrorHistory.ipynb  # Training curves
jupyter notebook plotGeoSetup.ipynb      # Geometry visualisation
```

---

## Dataset Reference

If you use the AirfRANS dataset, please cite:

```bibtex
@inproceedings{bonnet2022airfrans,
  title     = {AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier--Stokes Solutions},
  author    = {Bonnet, Francois and Mazari, Jean and Cinnella, Paola and Gallinari, Patrick},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {35},
  pages     = {23463--23478},
  year      = {2022}
}
```
