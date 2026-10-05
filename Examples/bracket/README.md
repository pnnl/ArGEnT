# 3-D Jet Engine Bracket

## Scientific Motivation

This benchmark evaluates geometry-aware operator learning for structural mechanics. The objective is to predict the structural response of a complex three-dimensional engineering component under different loading conditions. Traditional finite-element simulations must be repeated for every loading condition, which becomes expensive during design optimisation.

The bracket geometry is realistic and cannot be represented accurately using a small number of shape parameters, making it a strong test case for arbitrary-geometry learning.

---

## Physics

**Nonlinear static structural analysis.** Reference responses are computed using finite-element simulations.

---

## Geometry

The geometry is a realistic three-dimensional jet engine bracket with:
- Complex surfaces
- Thin features
- Stress-concentration regions around holes and fillets

Unlike simple benchmark geometries, it cannot be described by a small set of shape parameters. The bracket geometries and loading conditions vary across cases.

---

## Variable Parameters

The operator depends on:
- Bracket mass
- Applied load components (F_x, F_y, F_z)

Operator parameters: μ = (mass, F_x, F_y, F_z)

---

## Output Fields

| `id_train` | Field | Description |
|---|---|---|
| 0 | u_x | x-displacement |
| 1 | u_y | y-displacement |
| 2 | u_z | z-displacement |
| 3 | σ_vm | von Mises stress |

---

## Why This Benchmark Is Difficult

The stress field contains localised high-gradient regions. Accurate prediction requires understanding both global geometry and local geometric features (holes, fillets, thin walls). The von Mises stress is particularly challenging because it may contain sharp local gradients around stress-concentration regions.

---

## Why ArGEnT Is Useful

ArGEnT avoids explicit geometry parameterisation and directly uses geometry-aware attention mechanisms. This makes it suitable for realistic engineering components with highly complex 3-D geometries where a low-dimensional parameterisation is not available.

---

## Data

Dataset: `bracket_forTrain.h5` with companion manifest JSON.

Additional pre-computed arrays (`.npz` files):
- `sdf_GeoPoints.npz` — geometry point cloud with SDF values
- `targets.npz` — target fields indexed by case name
- `xyzdmlc.npz` — query point coordinates with load and direction info

Each HDF5 case contains:
- `xyzd` — query point coordinates (x, y, z, SDF): shape (N_q, 4)
- `field` — target fields (u_x, u_y, u_z, σ_vm): shape (N_q, 4)
- `sdf` — SDF values at geometry representation points
- `OPParas` — load parameters (force magnitude |F|, direction d_x, d_y, d_z)

The geometry point cloud for cross-attention (keys/values) is stored in `GeometryPoints.h5` (saved during training). It contains pre-computed SDF values from the case-specific `sdf` dataset.

**Dataset path:** please update to your local path (default in `train.py`: `data/bracket_forTrain.h5`).

---

## Model Configuration

Hyperparameters are defined in [`model_params.toml`](model_params.toml).

**ArGEnT shared parameters:**

| Parameter | Value | Description |
|---|---|---|
| `dim_query` | 4 | (x, y, z, SDF) |
| `dim_kv` | 4 | (x, y, z, SDF) for geometry point cloud |
| `dim_pos` | 3 | (x, y, z) for RoPE |
| `dim_emb` | 128 | Transformer hidden dimension |
| `num_heads` | 4 | Attention heads |
| `depth` | 2 | Transformer layers |
| `max_freq` | 200 | Maximum RoPE frequency |
| `dim_Op` | 4 | Load parameters (|F|, d_x, d_y, d_z) |

---

## Training

```bash
# Single job via SLURM (field u_x, repeatID 0)
sbatch run.sh 0 False False 0 ArGEnT_cross

# Parameter sweep
bash submit.sh <repeatID_start> <repeatID_end> <partition>

# Direct Python
python train.py \
    --modelName ArGEnT_cross \
    --repeatID 0 \
    --id_train 0 \
    --useSAweight False \
    --batchSize_case 32 \
    --batchSize_point 3000 \
    --npointCloud_geoRep 3000 \
    --max_num_points -1
```

---

## Post-Processing

The bracket uses **PyVista** for 3-D mesh visualisation. VTK mesh files must be available at `data/VolumeMesh/VolumeMesh/<caseName>.vtk`.

```bash
cd postProcess
jupyter notebook plotSolution.ipynb   # Visualise predictions on 3-D mesh

# Batch prediction for all test cases
python plot_all_test_pred.py
```

**Note:** `plotSolution.ipynb` uses `pyvista` for off-screen rendering. Ensure a display is available or use a virtual framebuffer (`Xvfb`) on headless servers.

---

## Dataset Reference

The jet engine bracket benchmark uses the dataset released with **Point-DeepONet**, which is constructed based on **DeepJEB** geometries. DeepJEB provides the non-parametric 3-D bracket geometries, while the Point-DeepONet dataset provides the corresponding structural response fields under vertical, horizontal, and diagonal loading conditions. The target outputs include displacement components u_x, u_y, u_z, and von Mises stress σ_vm.

Please cite both:

```bibtex
@article{park2026pointdeeponet,
  title   = {Point-DeepONet: Predicting nonlinear fields on non-parametric geometries under variable load conditions},
  author  = {Park, Jaejun and Kang, Namwoo},
  journal = {Neural Networks},
  pages   = {108560},
  year    = {2026}
}

@article{hong2025deepjeb,
  title   = {DeepJEB: 3D Deep Learning-Based Synthetic Jet Engine Bracket Dataset},
  author  = {Hong, Seungmin and Kwon, Youngwoo and Shin, Donghyeon and Park, Jaejun and Kang, Namwoo},
  journal = {Journal of Mechanical Design},
  volume  = {147},
  number  = {4},
  pages   = {041703},
  year    = {2025}
}
```
