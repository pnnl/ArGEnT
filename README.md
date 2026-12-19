# ArGEnT: Arbitrary Geometry-encoded Transformer for Operator Learning

## Overview

This repository implements **ArGEnT**, a geometry-aware transformer framework for learning PDE solution operators on arbitrary and irregular geometries. Given a physical domain described by a point cloud and signed distance function (SDF), ArGEnT predicts solution fields at arbitrary query locations, conditioned on both the geometry and non-geometric physical parameters such as Reynolds number, inlet velocity profile, or applied load.

ArGEnT can be used as a standalone geometry-query encoder or integrated with DeepONet to form **ArGEnT-DeepONet**, which handles non-geometric physical inputs through a branch network.

---

## Motivation

Learning solution operators on arbitrary geometries is a central challenge in scientific machine learning. Many existing operator-learning methods rely on structured discretisations, explicit geometry parameterisations, or point-cloud formulations that couple the geometry representation with the solution-query points. This limits their flexibility when:

- the domain is irregular or non-parameterised,
- the simulation mesh varies across cases,
- predictions are needed at arbitrary spatial locations,
- geometry and physical parameters vary simultaneously.

ArGEnT addresses these limitations by **decoupling geometry encoding from query-point evaluation**.

---

## Key Idea

In the cross-attention variant of ArGEnT:

- **Geometry points** (sampled independently from the simulation mesh) form the attention **keys** and **values**.
- **Solution-query points** (arbitrary spatial locations) form the attention **queries**.

This design means:
- query points can be sampled independently from geometry points,
- a compact geometry point cloud can condition predictions over many query locations,
- inference can be performed on arbitrary point sets without retraining,
- the model is less sensitive to the query-point distribution than pure self-attention models,
- full self-attention over large simulation meshes is avoided.

---

## Model Variants

### Self-attention ArGEnT (`ArGEnT_self`)

Query points attend to each other. Geometry is encoded implicitly through point coordinates, optional SDF values, and the spatial distribution of the query points. This variant is useful when input and output points follow a consistent distribution, but may be sensitive to the query-point sampling.

### Cross-attention ArGEnT (`ArGEnT_cross`)

Query points cross-attend to a separate geometry point cloud. This is the most flexible variant: geometry and query sampling are fully independent, enabling mesh-independent prediction and arbitrary-location evaluation.

### Hybrid-attention ArGEnT (`ArGEnT_hybrid`)

Combines cross-attention (to inject geometric information) followed by self-attention (to capture relationships among query points). Benefits from both explicit and implicit geometric encoding.

### ArGEnT-DeepONet

ArGEnT acts as the **trunk network** encoding geometry and query locations. A fully-connected **branch network** processes non-geometric physical inputs (Reynolds number, inlet velocity profile, load conditions, etc.). The final prediction is obtained by fusing trunk and branch embeddings via an inner product.

---

<p align="center">
  <img src="figures/Fig_self_attention.png" width="70%">
  <br><em>Self-attention ArGEnT</em>
</p>

<p align="center">
  <img src="figures/Fig_cross_attention.png" width="70%">
  <br><em>Cross-attention ArGEnT</em>
</p>

<p align="center">
  <img src="figures/Fig_hybrid_attention.png" width="70%">
  <br><em>Hybrid-attention ArGEnT</em>
</p>

<p align="center">
  <img src="figures/Fig_ArGENT_DeepONet.png" width="70%">
  <br><em>ArGEnT DeepONet architecture</em>
</p>

---

## Benchmark Problems

### 1. Turbulent Airfoil Flow (AirfRANS)

**Physics:** Incompressible turbulent RANS with k-ω SST turbulence model.

**Geometry variation:** Airfoil shape varies across cases (NACA 4-digit and 5-digit series and variants).

**Physical parameter variation:** Freestream velocity (U_∞, V_∞) varies, covering Reynolds numbers 2×10⁶ ≤ Re ≤ 6×10⁶ and angles of attack −5° ≤ α ≤ 15°.

**Target fields:** ū (streamwise velocity), v̄ (transverse velocity), p̄ (pressure), ν_t (turbulent eddy viscosity).

**Operator:** G: (x̃, Ω, μ) → (ū, v̄, p̄, ν_t), where x̃ are query point features, Ω is the airfoil geometry, and μ = (U_∞, V_∞).

**Key challenge:** Complex wake structures and turbulent regions behind the airfoil. Cross-attention ArGEnT is particularly effective because the geometry point cloud (keys/values) can be sampled in the near-body region independently from the query points where the solution is evaluated.

**Folder:** [`Examples/airfrans/`](Examples/airfrans/)

---

### 2. Lid-Driven Cavity Flow

**Physics:** 2-D incompressible Navier–Stokes (steady-state).

**Geometry variation:** Rectangular cavity with triangular cutouts at the bottom corners; cutout sizes vary across cases.

**Physical parameter variation:** Reynolds number 100 ≤ Re ≤ 1000.

**Target fields:** u (horizontal velocity), v (vertical velocity), p (pressure).

**Operator:** G: (x̃, Ω, μ) → (u, v, p), where μ = Re.

**Key challenge:** Vortex structures and pressure distributions depend on both domain shape and Reynolds number. A critical test is **geometry extrapolation**: ArGEnT is evaluated on a cavity shape outside the original parameterisation used for training (e.g. a half-circle cutout), while keeping Re within the training range. Standard DeepONet cannot handle this case because its input depends on a fixed geometry parameterisation. ArGEnT can still make predictions because it represents geometry directly through point clouds and SDF values.

**Folder:** [`Examples/LidDriven/`](Examples/LidDriven/)

---

### 3. Redox Flow Battery with Circular Rods

**Physics:** Coupled 2-D Navier–Stokes + electrochemical transport (Butler–Volmer kinetics), simulated with COMSOL.

**Geometry variation:** Number of cylindrical rods (1, 3, or 5) and their positions vary across cases. The rods represent the solid phase of a distributed porous electrode.

**Physical parameter variation:** Inlet velocity profile varies; it is perturbed by sinusoidal components with random amplitudes, frequencies, and phases (represented as a 101-dimensional vector).

**Target fields:** u (velocity), v (velocity), p (pressure), φ_e⁻ (electrolyte potential), η⁻ (overpotential), c_R (reactant concentration).

**Operator:** G: (x̃, Ω, μ) → (flow and electrochemical fields), where μ is the inlet velocity profile.

**Key challenge:** Multiphysics coupling between fluid transport, species transport, and electrochemical reactions. Sharp gradients near electrode surfaces. The model must learn the combined effect of pore-scale geometry and non-uniform inlet flow.

**Folder:** [`Examples/Rods/`](Examples/Rods/)

---

### 4. 3-D Jet Engine Bracket

**Physics:** Nonlinear static structural analysis in 3-D, with reference fields computed using finite elements.

**Geometry:** Bracket geometries vary across cases and have complex topology (holes, fillets). They do not admit a simple low-dimensional parameterisation.

**Physical parameter variation:** Bracket mass and load components (F_x, F_y, F_z) vary across cases, including horizontal, vertical, and diagonal loading.

**Target fields:** u_x, u_y, u_z (displacements), σ_vm (von Mises stress).

**Operator:** G: (x̃, Ω, μ) → (u_x, u_y, u_z, σ_vm), where μ = (mass, F_x, F_y, F_z) — bracket mass and applied load components.

**Key challenge:** Predicting both smooth displacement fields and localised stress concentrations around geometric features. Demonstrates ArGEnT's applicability to 3-D engineering components.

**Folder:** [`Examples/bracket/`](Examples/bracket/)

---

## Features

- Handles arbitrary and irregular 2-D and 3-D geometries
- No explicit low-dimensional geometry parameterisation required
- Point-cloud and SDF-based geometry representation
- Arbitrary query-point evaluation (mesh-independent inference)
- Decoupled geometry sampling from solution-query sampling
- Less sensitive to query-point distribution than pure self-attention
- More scalable than full self-attention over large simulation meshes
- Compact geometry point clouds can condition large-scale solution evaluations
- Integration with DeepONet for non-geometric physical parameters
- Supports fluid dynamics, electrochemical, and structural mechanics problems
- Integrated baselines: Transolver, Transolver+, PointDeepONet, standard DeepONet
- Adaptive training weights via BRDR (`--useSAweight`)
- Optimisers: Adam (default) and SOAP (`--useSOAP`)
- Multi-field output: train one field at a time or all fields jointly

---

## Repository Structure

```
.
├── ArGEnT/                        # Core Python package
│   ├── __init__.py                # Public API
│   ├── config.py                  # Device, precision, seed configuration
│   ├── dataLoader.py              # Base dataset class and NumpyDataLoader
│   ├── logger.py                  # Logging utilities
│   ├── model.py                   # model_irregular_geometry training/eval wrapper
│   ├── SAweight.py                # BRDR adaptive training weights
│   ├── sdf.py                     # Signed distance function utilities
│   ├── utils.py                   # Tensor/numpy helpers
│   ├── geometry/                  # Geometry sampling utilities
│   ├── nn_module/
│   │   ├── ArGEnT.py              # Self/cross/hybrid attention ArGEnT
│   │   ├── ArGEnT_DeepONet.py     # ArGEnT trunk + DeepONet branch
│   │   ├── basis.py               # FNN, MFNN, standard/modified DeepONet
│   │   ├── MultiHeadAttetnion.py  # RotaryMHA_ND with N-D RoPE
│   │   ├── pointDeepONet.py       # PointDeepONet baseline
│   │   ├── Transolver.py          # Transolver baseline
│   │   └── TransolverPlus.py      # Transolver+ baseline
│   └── SOAP/
│       └── soap.py                # SOAP optimiser
├── Examples/
│   ├── LidDriven/                 # Lid-driven cavity flow
│   ├── Rods/                      # Redox flow battery
│   ├── airfrans/                  # Turbulent airfoil flow
│   └── bracket/                   # 3-D jet engine bracket
├── figures/                       # Architecture diagrams
└── README.md
```

Each example folder contains:

```
<Example>/
├── train.py                   # Training script
├── run.sh                     # SLURM script: submit a single training job
├── submit.sh                  # SLURM script: submit a parameter sweep
├── model_params.toml          # Model hyperparameters
├── dataLoader_ArGEnT.py       # Dataset class for ArGEnT
├── dataLoader_Transolver.py   # Dataset class for Transolver / Transolver+
├── dataLoader_PointDeepONet.py
└── postProcess/               # Post-processing notebooks and scripts
    ├── funs.py
    ├── plotSolution.ipynb
    ├── getErrors.ipynb
    ├── plotErrorHistory.ipynb
    └── plotGeoSetup.ipynb
```

---

## Installation

```bash
git clone https://github.com/pnnl/ArGEnT.git
cd ArGEnT

# Python ≥ 3.9, PyTorch ≥ 2.0 recommended
pip install -r requirements.txt
```

The SLURM scripts assume a conda environment named `py39` with the above packages installed. Adjust `run.sh` for your cluster environment.

---

## Data Format

Datasets are stored as HDF5 files with a companion manifest JSON. The HDF5 file has the structure:

```
cases/
  <case_name>/
    xyd[:]          # query point coordinates: (N_q, 3) for 2-D → (x, y, SDF)
                    # or xyzd for 3-D → (x, y, z, SDF)
    field[:]        # target fields: (N_q, n_fields)
    boundaryPoints[:] # boundary vertices for SDF computation
    attrs/
      caseID        # integer case identifier
      OPParas       # operator parameters (e.g. Re, inlet velocity, load)
      GeoParas      # geometric parameters (e.g. rod centres)
```

The geometry point cloud for cross-attention (keys/values) is sampled once per training run and saved to `logs/model_ckpt_.../GeometryPoints.h5`. On subsequent runs or during evaluation, this file is loaded automatically to ensure consistent geometry representation.

---

## Training

### Single job (via SLURM)

```bash
cd Examples/LidDriven
sbatch run.sh <repeatID> <useSAweight> <useSOAP> <id_train> <modelName>

# Examples:
sbatch run.sh 0 True False 0 ArGEnT_cross       # cross-attention, field u
sbatch run.sh 0 True False 0 ArGEnT_hybrid      # hybrid attention
```

### Parameter sweep (via SLURM)

```bash
bash submit.sh <repeatID_start> <repeatID_end> <partition>
# Submits one job per (repeatID, modelName, id_train) combination
# defined inside submit.sh
```

### Direct Python invocation

```bash
python train.py \
    --modelName ArGEnT_cross \
    --repeatID 0 \
    --id_train 0 \
    --useSAweight True \
    --useSOAP False \
    --batchSize_case 32 \
    --batchSize_point 3000 \
    --npointCloud_geoRep 3000 \
    --max_num_points -1 \
    --iters 100000
```

**Key arguments:**

| Argument | Description |
|---|---|
| `--modelName` | `ArGEnT_cross`, `ArGEnT_self`, `ArGEnT_hybrid`, `Transolver`, `TransolverPlus`, `PointDeepONet`, `standardDeepONet` (LidDriven and Rods only) |
| `--id_train` | Field index to train (0, 1, 2, … or -1 for all fields jointly) |
| `--repeatID` | Experiment repeat ID (used in checkpoint naming) |
| `--useSAweight` | Enable BRDR adaptive training weights |
| `--useSOAP` | Use SOAP optimiser instead of Adam |
| `--batchSize_case` | Number of cases per mini-batch |
| `--batchSize_point` | Number of query points per case per mini-batch (-1 = all) |
| `--npointCloud_geoRep` | Number of geometry representation points (cross-attention K/V) |
| `--max_num_points` | Maximum query points per case for padding (-1 = auto) |
| `--iters` | Total training iterations |
| `--lr` | Learning rate (default: 1e-3) |
| `--log_dir` | Directory for logs and checkpoints (default: `./logs`) |
| `--dataset_path` | Path to the HDF5 dataset file |

---

## Evaluation

After training, use the post-processing notebooks:

```bash
cd Examples/LidDriven/postProcess
jupyter notebook getErrors.ipynb        # relative L2 error over the test set
jupyter notebook plotSolution.ipynb     # visualise predicted fields
jupyter notebook plotErrorHistory.ipynb # training curve
jupyter notebook plotGeoSetup.ipynb     # geometry visualisation
```

The primary evaluation metric is the **relative L2 error**:

$$\text{error} = \frac{\|u_{\text{pred}} - u_{\text{ref}}\|_2}{\|u_{\text{ref}}\|_2}$$

---

## Prediction / Inference

To predict fields on arbitrary query points using a trained model:

```python
from funs import get_model, get_case_prediction

# Load trained model
file_suffix, model, checkpoint_dir, target_fieldNames = get_model(
    modelName='ArGEnT_cross',
    id_train=0,
    repeatID=0,
    useSAweight=True,
)

# Predict at arbitrary query points
prediction = get_case_prediction(
    model,
    x_query,    # [N_q, dim_query]  — arbitrary query locations
    x_geo,      # [N_g, dim_kv]     — geometry point cloud
    OPParas=OPParas,  # [1, dim_Op] — physical parameters
)
# prediction: [N_q, 1]
```

The geometry point cloud `x_geo` is loaded from `GeometryPoints.h5` (saved during training) to ensure consistency with the training distribution.

---

## Data References

| Problem | Dataset | Reference |
|---|---|---|
| Turbulent airfoil flow | AirfRANS | Bonnet et al., NeurIPS 2022 |
| Lid-driven cavity flow | Generated in this work | Chen et al. 2026 |
| Redox flow battery | Generated in this work (COMSOL) | Chen et al. 2026 |
| Jet engine bracket | Point-DeepONet + DeepJEB | Park & Kang 2026; Hong et al. 2025 |

---

## Citation

If you use this code or the ArGEnT method, please cite:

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

If you use the **AirfRANS** dataset, please also cite:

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

If you use the **jet engine bracket** dataset, please also cite both:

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

---

## License

ArGEnT's original code is licensed under the BSD 2-Clause License.
See [LICENSE](LICENSE) for the license and PNNL disclaimer. Third-party
components retain their original license terms and copyright notices;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
