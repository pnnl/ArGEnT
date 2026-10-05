"""
Post-processing utilities for the bracket example.
"""

import os
import sys
import numpy as np
import pandas as pd
import re

_script_dir  = os.path.dirname(os.path.abspath(__file__))
_example_dir = os.path.dirname(_script_dir)
_repo_root   = os.path.dirname(os.path.dirname(_example_dir))
for _p in [_example_dir, _repo_root]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ArGEnT.utils import treeToTensor, treeToNumpy
from train import set_arguments, setupSystem
from scipy.spatial import cKDTree

import argparse
import h5py
import torch


# ---------------------------------------------------------------------------
# Clipping helpers (unchanged)
# ---------------------------------------------------------------------------

def get_clipping_ranges_for_direction(direction):
    if direction == 'ver':
        return {0: (-0.068, 0.473), 1: (-0.093, 0.073), 2: (-0.003, 0.824), 3: (0., 232.19)}
    elif direction == 'hor':
        return {0: (-0.421, 0.008), 1: (-0.024, 0.029), 2: (-0.388, 0.109), 3: (0., 227.78)}
    elif direction == 'dia':
        return {0: (-0.079, 0.016), 1: (-0.057, 0.056), 2: (-0.006, 0.214), 3: (0., 172.19)}
    else:
        raise ValueError(f"Unknown direction {direction}")


def apply_clipping(field, key):
    direction = key.split('_')[0]
    clipping_ranges_dict = get_clipping_ranges_for_direction(direction)
    for i in range(field.shape[1]):
        min_val, max_val = clipping_ranges_dict[i]
        field[:, i] = np.clip(field[:, i], min_val, max_val)
    return field


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def get_default_options():
    parser = set_arguments(argparse.ArgumentParser(description="Reading hyperparameters"))
    opt, _unknown = parser.parse_known_args(args=[])
    return opt


def get_model(modelName='ArGEnT_cross', id_train=0, repeatID=0,
              useSAweight=False, useSOAP=False, resume=True):
    opt = get_default_options()
    opt.modelName   = modelName
    opt.id_train    = id_train
    opt.repeatID    = repeatID
    opt.useSAweight = useSAweight
    opt.useSOAP     = useSOAP
    file_suffix, checkpoint_dir, model, target_fieldNames = setupSystem(opt)
    if resume:
        modelFile = os.path.join(_example_dir, checkpoint_dir, 'model_checkpoint.ckpt')
        model.resume(modelFile)
    return file_suffix, model, checkpoint_dir, target_fieldNames


# ---------------------------------------------------------------------------
# Prediction helper
# ---------------------------------------------------------------------------

def get_case_prediction(model, x_query, x_geo, pad_query=None, OPParas=None):
    x_query_t, x_geo_t, OPParas_t, pad_query_t = [
        p[None] if p is not None else None
        for p in treeToTensor((x_query, x_geo, OPParas, pad_query))
    ]
    inputs = {
        'x_query':  x_query_t,
        'x_kv':     x_geo_t,
        'OPParas':  OPParas_t,
        'pad_query': pad_query_t,
        'GeoParas': None,
    }
    with torch.no_grad():
        pred = model.forward(inputs)
    return treeToNumpy(pred.squeeze(0))


# ---------------------------------------------------------------------------
# Geometry data helper
# ---------------------------------------------------------------------------

def get_geo_data(caseNames, h5file='', checkpoint_dir=None):
    """Load geometry point cloud for a list of case names.

    Returns
    -------
    x_geo : np.ndarray  [len(caseNames), N_g, 4]
    """
    geo_h5 = os.path.join(_example_dir, checkpoint_dir, 'GeometryPoints.h5')
    with h5py.File(geo_h5, "r") as f:
        x_geo_stored   = f['points'][:]
        idx_points_sdf = f['idx_points_sdf'][:].astype(int)
    x_geos = []
    with h5py.File(h5file, "r") as hf:
        cases_grp = hf["cases"]
        for caseName in caseNames:
            dst = cases_grp[caseName]
            x_geo = np.zeros((len(idx_points_sdf), 4))
            x_geo[:, :3] = x_geo_stored[:, :3]
            x_geo[:, 3]  = dst["sdf"][:].flatten()[idx_points_sdf]
            x_geos.append(x_geo)
    return np.stack(x_geos, axis=0)


# ---------------------------------------------------------------------------
# SDF helper
# ---------------------------------------------------------------------------

def sdf_on_points_kdtree(query_pts, boundary_pts, inside_pts, leafsize=32):
    query_pts    = np.asarray(query_pts,    dtype=np.float32)
    boundary_pts = np.asarray(boundary_pts, dtype=np.float32)
    inside_pts   = np.asarray(inside_pts,   dtype=np.float32)

    btree = cKDTree(boundary_pts, leafsize=leafsize)
    itree = cKDTree(inside_pts,   leafsize=leafsize)

    dB, _ = btree.query(query_pts, k=1, workers=-1)
    dB = dB.astype(np.float32)
    dI, _ = itree.query(query_pts, k=1, workers=-1)
    dI = dI.astype(np.float32)

    inside = dI < dB
    sdf = dB
    sdf[inside] *= -1.0
    return sdf


# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------

def extract_metrics(log_file):
    """Parse a training log file.

    Returns
    -------
    iterations, train_losses, test_l2s, val_l2s, elapsed_seconds
    """
    iterations   = []
    train_losses = []
    test_l2s     = []
    val_l2s      = []
    timestamps   = []

    re_prefix = re.compile(
        r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+\s+-\s+\S+\s+-\s+INFO\s+-\s+"
    )
    re_iter  = re.compile(r"Current iteration:\s*(\d+)")
    re_loss  = re.compile(r"Total loss\s*:\s*([\d.e+\-]+)")
    re_test  = re.compile(
        r"Testing MSE.*?:\s*[\d.e+\-]+,\s*[\d.e+\-]+,\s*([\d.e+\-]+)"
    )
    re_val   = re.compile(
        r"Validation MSE.*?:\s*[\d.e+\-]+,\s*[\d.e+\-]+,\s*([\d.e+\-]+)"
    )

    with open(log_file, "r") as f:
        lines = f.readlines()

    stripped = []
    for line in lines:
        m = re_prefix.match(line)
        if m:
            stripped.append((m.group(1), line[m.end():].rstrip()))
        else:
            stripped.append((None, line.rstrip()))

    n = len(stripped)
    for i in range(n):
        ts, txt = stripped[i]
        m_iter = re_iter.match(txt)
        if not m_iter:
            continue
        block = "\n".join(s[1] for s in stripped[i:min(i + 15, n)])
        m_loss = re_loss.search(block)
        m_test = re_test.search(block)
        m_val  = re_val.search(block)
        if m_loss and m_test and m_val:
            iterations.append(int(m_iter.group(1)))
            train_losses.append(float(m_loss.group(1)))
            test_l2s.append(float(m_test.group(1)))
            val_l2s.append(float(m_val.group(1)))
            timestamps.append(ts if ts is not None else "1970-01-01 00:00:00")

    if timestamps:
        ts_series = pd.to_datetime(timestamps, format="%Y-%m-%d %H:%M:%S")
        elapsed = (ts_series - ts_series[0]).total_seconds().values
    else:
        elapsed = np.array([])

    return (np.array(iterations),
            np.array(train_losses),
            np.array(test_l2s),
            np.array(val_l2s),
            elapsed)
