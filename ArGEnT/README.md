# ArGEnT Package

The `ArGEnT` Python package provides all models, data loaders, and utilities needed to train and evaluate deep operator networks over arbitrary geometries.

---

## Package Structure

```
ArGEnT/
├── __init__.py              # Public API exports
├── config.py                # Global configuration (device, precision, seed)
├── dataLoader.py            # Base dataset class and NumpyDataLoader
├── logger.py                # Logging utilities
├── model.py                 # model_irregular_geometry wrapper (train/eval loop)
├── SAweight.py              # BRDR adaptive training weights
├── sdf.py                   # Signed distance function utilities
├── utils.py                 # Tensor/numpy conversion helpers
├── geometry/                # Geometry sampling utilities (1-D, 2-D, 3-D, N-D)
├── nn_module/               # Neural network modules
│   ├── ArGEnT.py            # Original ArGEnT (self/cross/hybrid attention)
│   ├── ArGEnT_DeepONet.py   # ArGEnT + DeepONet branch network
│   ├── basis.py             # FNN, MFNN, standard/modified DeepONet
│   ├── MultiHeadAttetnion.py# RotaryMHA_ND, FeedForward, ReLUFeedForward
│   ├── pointDeepONet.py     # PointDeepONet baseline
│   ├── Transolver.py        # Transolver baseline
│   └── TransolverPlus.py    # Transolver+ baseline
└── SOAP/
    └── soap.py              # SOAP optimiser
```

---

## Public API

```python
import ArGEnT

# Models
ArGEnT.ArGEnT                # Core transformer (self/cross/hybrid)
ArGEnT.ArGEnT_DeepONet       # ArGEnT trunk + DeepONet branch
ArGEnT.PointDeepONet         # PointDeepONet baseline
ArGEnT.Transolver            # Transolver baseline
ArGEnT.TransolverPlus        # Transolver+ baseline
ArGEnT.standardDeepONet      # Standard DeepONet
ArGEnT.modifiedDeepONet      # Modified DeepONet

# Utilities
ArGEnT.config                # Device / precision / seed configuration
ArGEnT.utils                 # treeToTensor, treeToNumpy, str2bool
ArGEnT.SAweight              # BRDR adaptive weight class
ArGEnT.sdf                   # signed_distance_to_polygon
ArGEnT.SOAP                  # SOAP optimiser
```

---

## Key Modules

### `ArGEnT.py` — Core Transformer

Implements the three ArGEnT attention variants:

| `attention_type` | Description |
|---|---|
| `'self'` | All query points attend to each other; geometry is part of the input features |
| `'cross'` | Query points cross-attend to a separate geometry point cloud |
| `'hybrid'` | Cross-attention followed by self-attention |

**Key constructor arguments:**

| Argument | Default | Description |
|---|---|---|
| `dim_query` | 2 | Input channels of query points (e.g. x, y, sdf) |
| `dim_kv` | 2 | Input channels of geometry (key/value) points |
| `dim_pos` | 2 | Spatial position channels used for RoPE |
| `dim_out` | 1 | Output channels |
| `dim_emb` | 128 | Transformer embedding dimension |
| `num_heads` | 4 | Number of attention heads |
| `depth` | 2 | Number of transformer layers |
| `max_freq` | 64 | Maximum RoPE frequency |
| `attention_type` | `'cross'` | `'self'`, `'cross'`, or `'hybrid'` |

---

### `ArGEnT_DeepONet.py` — ArGEnT + DeepONet

Combines ArGEnT as the trunk network with a fully-connected branch network that encodes non-geometric parameters (Reynolds number, inlet velocity, load, …).

**Forward signature:**
```python
output = model(x_query, x_kv, OPParas, padding_kv)
# x_query  : [B, N_q, dim_query]
# x_kv     : [B, N_g, dim_kv]
# OPParas  : [B, 1, dim_Op]   — operator parameters (branch input)
# padding_kv: [B, N_g, 1]     — geometry padding mask (optional)
```

---


### `dataLoader.py` — Dataset and DataLoader

**`Data`** (base class, subclassed per example):
- Reads HDF5 datasets with a manifest JSON file
- Caches all cases in memory after first load
- Saves/loads geometry point cloud to/from `GeometryPoints.h5` in `checkpoint_dir`
- Subclasses must implement `sample_pointCloud_geoRep()` and optionally `get_sdf()`

**`NumpyDataLoader`**:
- Lightweight NumPy-only data loader (no PyTorch DataLoader overhead)
- Supports random and sequential sampling
- Yields batches as nested dicts/arrays

---

### `model.py` — Training Wrapper

`model_irregular_geometry` wraps any supported model and provides:
- `train(opt, dataLoaders, ...)` — full training loop with logging, checkpointing, LR scheduling
- `getError(dataLoader)` — batched evaluation returning `(avg_mse, avg_mae, avg_errorL2)`
- `resume(filepath)` — load checkpoint
- `saveCheckpoint(filepath, n_iter)` — save checkpoint

---

### `SAweight.py` — BRDR Adaptive Weights

Implements the **Balanced Residual Decay Rate (BRDR)** method. When `useSAweight=True`, training points with lower residual decay rate receive higher weights, improving convergence balance.

---

### `sdf.py` — Signed Distance Function

`signed_distance_to_polygon(points, vertices)` — computes the signed distance from a set of 2-D points to a polygon defined by its boundary vertices. Negative values indicate points inside the polygon.

---

## Configuration

```python
from ArGEnT import config
config.oneKey_configure(use_cuda=True, precision=32, seed=42)
```

Sets the default PyTorch device, float precision, and random seeds globally.

---

## Citation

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
