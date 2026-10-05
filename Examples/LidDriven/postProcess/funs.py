"""
Post-processing utilities for the LidDriven example.

Adapted from the original version to match the current ArGEnT codebase:
  - Imports use the ArGEnT package (ArGEnT.sdf, ArGEnT.utils).
  - get_model() uses the current train.py API (modelName, repeatID, useSAweight,
    useSOAP, id_train).
  - get_case_prediction() passes an inputs-dict to model.forward(inputs).
  - get_case_data() reads the current h5 format ('xyd' key, OPParas/GeoParas attrs).
  - extract_metrics() matches the current log format:
      "Testing MSE, MAE, and L2 relative error: ..."
      "Validation MSE, MAE, and L2 relative error: ..."
      "Total loss : ..."
"""

import os
import sys
import numpy as np
import pandas as pd

# Make sure the LidDriven example directory is on the path so train.py is importable
_script_dir = os.path.dirname(os.path.abspath(__file__))
_example_dir = os.path.dirname(_script_dir)          # Examples/LidDriven
_repo_root   = os.path.dirname(os.path.dirname(_example_dir))  # repo root
for _p in [_example_dir, _repo_root]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ArGEnT.sdf import signed_distance_to_polygon
from ArGEnT.utils import treeToTensor, treeToNumpy
from train import set_arguments, setupSystem

import matplotlib.tri as tri
import argparse
import h5py
import torch
import re


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def get_default_options():
    parser = set_arguments(argparse.ArgumentParser(description="Reading hyperparameters"))
    opt, _unknown = parser.parse_known_args(args=[])
    return opt


def get_model(modelName='ArGEnT_cross', id_train=0, repeatID=0,
              useSAweight=False, useSOAP=False):
    """Load a trained model from its checkpoint.

    Parameters
    ----------
    modelName : str
        One of the model names accepted by train.py
        (e.g. 'ArGEnT_cross', 'Transolver', …).
    id_train : int
        Field index (0=u, 1=v, 2=p).
    repeatID : int
        Experiment repeat ID used when the checkpoint was saved.
    useSAweight : bool
    useSOAP : bool

    Returns
    -------
    file_suffix, model, checkpoint_dir, target_fieldNames
    """
    opt = get_default_options()
    opt.modelName    = modelName
    opt.id_train     = id_train
    opt.repeatID     = repeatID
    opt.useSAweight  = useSAweight
    opt.useSOAP      = useSOAP
    file_suffix, checkpoint_dir, model, target_fieldNames = setupSystem(opt)
    # checkpoint_dir is relative to the example directory (where train.py lives)
    modelFile = os.path.join(_example_dir, checkpoint_dir, 'model_checkpoint.ckpt')
    print(f"Loading model from {modelFile} ...")
    model.resume(modelFile)
    return file_suffix, model, checkpoint_dir, target_fieldNames


# ---------------------------------------------------------------------------
# Prediction helper
# ---------------------------------------------------------------------------

def get_case_prediction(model, x_query, x_geo, pad_query=None, OPParas=None):
    """Run inference for a single case.

    Parameters
    ----------
    model : model_irregular_geometry
    x_query : np.ndarray  [N_q, dim_query]
    x_geo   : np.ndarray  [N_g, dim_kv]
    pad_query : np.ndarray [N_q, 1] or None
    OPParas   : np.ndarray [1, dim_Op] or None

    Returns
    -------
    pred_np : np.ndarray  [N_q, dim_out]
    """
    # Add batch dimension and convert to tensors
    x_query_t  = treeToTensor(x_query[None])    # [1, N_q, dim_query]
    x_geo_t    = treeToTensor(x_geo[None])       # [1, N_g, dim_kv]
    OPParas_t  = treeToTensor(OPParas[None]) if OPParas is not None else None
    pad_query_t = treeToTensor(pad_query[None]) if pad_query is not None else None

    inputs = {
        'x_query':  x_query_t,
        'x_kv':     x_geo_t,
        'OPParas':  OPParas_t,
        'pad_query': pad_query_t,
        'GeoParas': None,
    }
    with torch.no_grad():
        pred = model.forward(inputs)
    pred_np = treeToNumpy(pred.squeeze(0))   # [N_q, dim_out]
    return pred_np


# ---------------------------------------------------------------------------
# Data loading helper
# ---------------------------------------------------------------------------

_cache_data     = {}
_cache_geo      = {}
_cache_h5_index = {}   # h5file → {caseID: group_name}  (built once per file)


def _get_h5_index(h5file):
    """Return a {caseID: group_name} dict for the given h5 file, cached."""
    if h5file not in _cache_h5_index:
        with h5py.File(h5file, "r") as hf:
            cases_grp = hf["cases"]
            _cache_h5_index[h5file] = {
                cases_grp[g].attrs['caseID']: g
                for g in cases_grp.keys()
                if isinstance(cases_grp[g], h5py.Group)
            }
    return _cache_h5_index[h5file]


def get_case_data(caseID, id_train, checkpoint_dir=None,
                  h5file='', nPointCloud_geoRep=3000):
    """Load query points, geometry point cloud, operator parameters and target
    fields for a single case.

    Parameters
    ----------
    caseID : int or str
        Case identifier stored in the h5 file.
    id_train : int or slice or list
        Field index/indices to return as target.
    checkpoint_dir : str or None
        Path (relative to the example dir) where GeometryPoints.h5 was saved
        during training.  If None, a fresh random point cloud is generated.
    h5file : str
        Path to the dataset h5 file.
    nPointCloud_geoRep : int
        Number of geometry representation points to generate when no cached
        file is found.

    Returns
    -------
    x_query, x_geo, OPParas, target, BCvertices
    """
    id_train = id_train if isinstance(id_train, (slice, list, tuple)) else [id_train]

    if (caseID, h5file) not in _cache_data:
        index = _get_h5_index(h5file)   # O(1) after first call
        assert caseID in index, f"caseID {caseID} not found in {h5file}"
        with h5py.File(h5file, "r") as hf:
            dst = hf["cases"][index[caseID]]
            x_query    = dst['xyd'][:]
            target     = dst['field'][:]
            BCvertices = dst['boundaryPoints'][:] if 'boundaryPoints' in dst else None
            OPParas    = dst.attrs['OPParas'].reshape(1, -1)
        _cache_data[(caseID, h5file)] = (x_query, OPParas, target, BCvertices)

    x_query, OPParas, target, BCvertices = _cache_data[(caseID, h5file)]
    target = target[:, id_train]

    # Load or generate geometry point cloud
    cache_key = (checkpoint_dir, h5file)
    if cache_key not in _cache_geo:
        if checkpoint_dir is not None:
            geo_h5 = os.path.join(_example_dir, checkpoint_dir, 'GeometryPoints.h5')
            with h5py.File(geo_h5, "r") as f:
                x_geo = f['points'][:]
        else:
            from pyDOE import lhs
            x_geo = np.zeros((nPointCloud_geoRep, 3))
            x_geo[:, :2] = (lhs(2, nPointCloud_geoRep)
                            * np.array([1.2, -2.2])[None, :]
                            + np.array([-0.6, 0.1])[None, :])
        _cache_geo[cache_key] = x_geo

    x_geo = _cache_geo[cache_key].copy()
    if BCvertices is not None:
        x_geo[:, 2] = signed_distance_to_polygon(x_geo[:, :2], BCvertices)

    return x_query, x_geo, OPParas, target, BCvertices


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def buildTopo(x, BCpointClouds):
    triang = tri.Triangulation(x[:, 0], x[:, 1])
    centers = x[triang.triangles, :].mean(axis=1)
    sdf = signed_distance_to_polygon(centers, BCpointClouds)
    triang.set_mask(sdf > 0)
    return triang


def show_box(ax, xlim, ylim, showlabel=True, color='k', fontsize=10,
             yb_shift=0.2, yu_shift=0):
    points_x = [xlim[0], xlim[0], xlim[1], xlim[1], xlim[0]]
    points_y = [ylim[0], ylim[1], ylim[1], ylim[0], ylim[0]]
    ax.plot(points_x, points_y, color)
    if showlabel:
        ax.text(xlim[0], ylim[0] - yb_shift,
                f'({xlim[0]},{ylim[0]})', fontsize=fontsize,
                verticalalignment='top', horizontalalignment='left')
        ax.text(xlim[1], ylim[0] - yb_shift,
                f'({xlim[1]},{ylim[0]})', fontsize=fontsize,
                verticalalignment='top', horizontalalignment='right')
        ax.text(xlim[1], ylim[1] + yu_shift,
                f'({xlim[1]},{ylim[1]})', fontsize=fontsize,
                verticalalignment='bottom', horizontalalignment='right')
        ax.text(xlim[0], ylim[1] + yu_shift,
                f'({xlim[0]},{ylim[1]})', fontsize=fontsize,
                verticalalignment='bottom', horizontalalignment='left')


def hideAxes(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(left=False, bottom=False,
                   labelleft=False, labelbottom=False)


# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------

def extract_metrics(log_file):
    """Parse a training log file and return iteration counts, errors and
    wall-clock timestamps.

    Matches the current logger format:
        Current iteration: <N>
        Total loss : <val>
        Testing MSE, MAE, and L2 relative error: <mse>, <mae>, <l2>
        Validation MSE, MAE, and L2 relative error: <mse>, <mae>, <l2>

    Returns
    -------
    iterations, train_losses,
    test_l2s, val_l2s,
    timestamps_iter (seconds from first checkpoint)
    """
    iterations     = []
    train_losses   = []
    test_l2s       = []
    val_l2s        = []
    timestamps_raw = []   # one per "Current iteration:" line

    # Logger prefix: "2026-03-25 17:29:06,047 - ArGEnT.model - INFO - "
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

    # Strip logger prefix from each line, keep timestamp separately
    stripped = []
    for line in lines:
        m = re_prefix.match(line)
        if m:
            stripped.append((m.group(1), line[m.end():].rstrip()))
        else:
            stripped.append((None, line.rstrip()))

    # Walk line-by-line collecting checkpoint blocks
    i = 0
    n = len(stripped)
    while i < n:
        ts, txt = stripped[i]
        m_iter = re_iter.match(txt)
        if not m_iter:
            i += 1
            continue
        # Collect the next ~10 lines as the block
        block_lines = [txt]
        for j in range(i + 1, min(i + 15, n)):
            block_lines.append(stripped[j][1])
        block = "\n".join(block_lines)

        m_loss = re_loss.search(block)
        m_test = re_test.search(block)
        m_val  = re_val.search(block)
        if m_loss and m_test and m_val:
            iterations.append(int(m_iter.group(1)))
            train_losses.append(float(m_loss.group(1)))
            test_l2s.append(float(m_test.group(1)))
            val_l2s.append(float(m_val.group(1)))
            timestamps_raw.append(ts if ts is not None else "1970-01-01 00:00:00")
        i += 1

    # Convert timestamps to elapsed seconds
    if timestamps_raw:
        ts_series = pd.to_datetime(timestamps_raw, format="%Y-%m-%d %H:%M:%S")
        elapsed = (ts_series - ts_series[0]).total_seconds().values
    else:
        elapsed = np.array([])

    return (np.array(iterations),
            np.array(train_losses),
            np.array(test_l2s),
            np.array(val_l2s),
            elapsed)
