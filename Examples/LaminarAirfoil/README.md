# LaminarAirfoil Flow

## Overview

This example adapts the LaminarAirfoil dataset to the AirFRANS-style ArGEnT data interface.

The ArGEnT-ready file is:

```text
data/Airfoil_dataset_forTrain.h5
```

## Dataset split

There is no validation dataset.

- Training cases: `caseID` 0–39
- Test cases: `caseID` 40–49

The split is stored in:

```text
data/Airfoil_dataset_forTrain_manifest.json
```

## Spatial domain

Only query points inside the following domain are retained:

```python
lb = [-1.0, -1.0]
ub = [6.0, 1.0]
```

That is:

```text
-1 <= x <= 6
-1 <= y <= 1
```

## HDF5 schema

The generated file follows the shared ArGEnT loader schema:

```text
cases/
  case 0/
    xyd
    field
    boundaryPoints
  case 1/
    xyd
    field
    boundaryPoints
  ...
```

Each case contains:

| Dataset | Shape | Description |
|---|---:|---|
| `xyd` | `(N, 3)` | Query coordinates and signed distance: `(x, y, sdf)` |
| `field` | `(N, 4)` | Physical target fields |
| `boundaryPoints` | `(198, 2)` | Airfoil boundary vertices |

The signed-distance convention is:

- negative inside the airfoil;
- positive outside the airfoil;
- zero on the boundary.

The field-column order is:

```text
field[:, 0] = p
field[:, 1] = rho
field[:, 2] = u
field[:, 3] = v
```

Each case also stores:

```text
caseID
OPParas
GeoParas
```

The group-level metadata includes:

```text
field_names = [p, rho, u, v]
coord_names = [x, y]
OPParas_names = [OP1, OP2]
GeoParas_names = [GeoPara0, GeoPara1, GeoPara2, GeoPara3, GeoPara4]
domain_lb = [-1, -1]
domain_ub = [6, 1]
```

## ArGEnT geometry representation

For ArGEnT cross-attention, geometry points are sampled uniformly over the near-airfoil region:

```text
x ∈ [-0.1, 1.1]
y ∈ [-0.1, 0.2]
```

The shared loader computes the signed-distance channel from each case's `boundaryPoints`, so the geometry key/value representation has shape:

```text
(nPointCloud_geoRep, 3)
```

with channels:

```text
x, y, sdf
```

## Training

The main training entry point is:

```text
train.py
```

The default dataset path is:

```text
data/Airfoil_dataset_forTrain.h5
```

Train pressure using ArGEnT cross-attention:

```bash
python Examples/LaminarAirfoil/train.py \
    --modelName ArGEnT_cross \
    --id_train 0 \
    --repeatID 0 \
    --useSAweight False \
    --useSOAP False \
    --max_num_points -1 \
    --batchSize_case 1 \
    --batchSize_point 3000 \
    --npointCloud_geoRep 3000
```

The `id_train` mapping is:

| `id_train` | Field |
|---:|---|
| `0` | `p` |
| `1` | `rho` |
| `2` | `u` |
| `3` | `v` |
| `-1` or `3210` | all four fields |

To train all four fields together:

```bash
python Examples/LaminarAirfoil/train.py \
    --modelName ArGEnT_cross \
    --id_train -1 \
    --repeatID 0 \
    --useSAweight False \
    --useSOAP False \
    --max_num_points -1 \
    --batchSize_case 1 \
    --batchSize_point 3000 \
    --npointCloud_geoRep 3000
```

The model configuration is stored in:

```text
model_params.toml
```

## Other supported model loaders

The folder includes loaders following the AirFRANS organization:

```text
dataLoader_ArGEnT.py
dataLoader_PointDeepONet.py
dataLoader_Transolver.py
```

The training script selects the loader based on `--modelName`.

## SLURM

The SLURM launcher is:

```text
run.sh
```

It can be submitted through:

```text
submit.sh
```

For example, from `Examples/LaminarAirfoil`:

```bash
bash submit.sh 0 0 <partition>
```

The launcher passes the repeat ID, attention settings, target-field ID, model name, point limits, and geometry representation size to `train.py`.

## Validation

The prepared dataset has been validated for:

- 50 total cases;
- 40 training cases;
- 10 test cases;
- no validation cases;
- aligned `xyd` and `field` point counts;
- finite signed-distance values;
- query points inside `[-1, 6] × [-1, 1]`;
- required ArGEnT metadata;
- valid loader output shapes.

A loader smoke test produced:

```text
train_cases: 40
test_cases: 10
x_query:  (32, 3)
x_kv:     (16, 3)
OPParas:  (1, 2)
GeoParas: (1, 5)
target:   (32, 4)
```
