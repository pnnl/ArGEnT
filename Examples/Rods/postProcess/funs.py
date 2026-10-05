"""
Post-processing utilities for the Rods example.

Adapted to match the current ArGEnT codebase:
  - Path setup uses __file__ instead of hard-coded absolute paths.
  - get_model() uses the current train.py API.
  - get_case_prediction() / get_case_gradient() use treeToNumpy.
  - get_case_data() / get_case_data_GM() use _example_dir for checkpoint paths
    and include h5file in the cache key.
  - extract_metrics() matches the current log format:
      "Testing MSE, MAE, and L2 relative error: ..."
      "Validation MSE, MAE, and L2 relative error: ..."
      "Total loss : ..."
"""

import os
import sys
import numpy as np
import pandas as pd
import re

# Make sure the Rods example directory is on the path so train.py is importable
_script_dir  = os.path.dirname(os.path.abspath(__file__))
_example_dir = os.path.dirname(_script_dir)          # Examples/Rods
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


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def get_default_options():
    parser = set_arguments(argparse.ArgumentParser(description="Reading hyperparameters"))
    opt, _unknown = parser.parse_known_args(args=[])
    return opt


def get_model(modelName='ArGEnT_cross', id_train=0, repeatID=0,
              useSAweight=False, useSOAP=False, nRods=5, resume=True):
    """Load a trained model from its checkpoint.

    Parameters
    ----------
    modelName   : str
    id_train    : int   (0=phie_neg, 1=eta_neg, 2=cR, 3=u, 4=v, 5=p)
    repeatID    : int
    useSAweight, useSOAP : bool
    nRods       : int   (1, 3, or 5)
    resume      : bool  load checkpoint weights

    Returns
    -------
    file_suffix, model, checkpoint_dir, target_fieldNames
    """
    opt = get_default_options()
    opt.modelName   = modelName
    opt.id_train    = id_train
    opt.repeatID    = repeatID
    opt.useSAweight = useSAweight
    opt.useSOAP     = useSOAP
    opt.nRods       = nRods
    file_suffix, checkpoint_dir, model, target_fieldNames = setupSystem(opt)
    if resume:
        modelFile = os.path.join(_example_dir, checkpoint_dir, 'model_checkpoint.ckpt')
        model.resume(modelFile)
    return file_suffix, model, checkpoint_dir, target_fieldNames


# ---------------------------------------------------------------------------
# Prediction / gradient helpers
# ---------------------------------------------------------------------------

def get_case_prediction(model, x_query, x_geo, pad_query=None, OPParas=None):
    """Run inference for a single case.

    Parameters
    ----------
    model     : model_irregular_geometry
    x_query   : np.ndarray  [N_q, dim_query]
    x_geo     : np.ndarray  [N_g, dim_kv]
    pad_query : np.ndarray  [N_q, 1] or None
    OPParas   : np.ndarray  [1, dim_Op] or None

    Returns
    -------
    pred_np : np.ndarray  [N_q, dim_out]
    """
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
    return treeToNumpy(pred.squeeze(0))   # [N_q, dim_out]


def get_case_gradient(model, x_query, x_geo, pad_query=None, OPParas=None):
    """Compute d(pred)/d(x_query) for a single case.

    Returns
    -------
    grads_np : np.ndarray  [N_q, dim_query]
    """
    # Convert x_query to a float tensor explicitly so requires_grad_() is available
    x_query_t: torch.Tensor = torch.as_tensor(
        x_query[None], dtype=torch.get_default_dtype()
    ).requires_grad_(True)
    x_geo_t, OPParas_t, pad_query_t = [
        p[None] if p is not None else None
        for p in treeToTensor((x_geo, OPParas, pad_query))
    ]
    inputs = {
        'x_query':  x_query_t,
        'x_kv':     x_geo_t,
        'OPParas':  OPParas_t,
        'pad_query': pad_query_t,
        'GeoParas': None,
    }
    with torch.enable_grad():
        pred = model.forward(inputs)
        grads = torch.autograd.grad(
            outputs=pred,
            inputs=x_query_t,
            grad_outputs=torch.ones_like(pred),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
    return treeToNumpy(grads.detach().squeeze(0))   # [N_q, dim_query]


# ---------------------------------------------------------------------------
# Data loading helpers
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
                  h5file='', nPointCloud_geoRep=3000, circle_R=0.07):
    """Load data for a single Rods case (circular rods geometry).

    Returns
    -------
    x_query, x_geo, OPParas, GeoParas, target, BCvertices
    """
    id_train = id_train if isinstance(id_train, (slice, list, tuple)) else [id_train]

    if (caseID, h5file) not in _cache_data:
        index = _get_h5_index(h5file)   # O(1) after first call
        assert caseID in index, f"caseID {caseID} not found in {h5file}"
        with h5py.File(h5file, "r") as hf:
            dst = hf["cases"][index[caseID]]
            x_query    = dst['xyd'][:]
            target     = dst['field'][:]
            BCvertices = dst['boundaryPoints'][:]
            OPParas    = dst.attrs['OPParas'].reshape(1, -1)
            GeoParas   = dst.attrs['GeoParas'].reshape(1, -1)
        _cache_data[(caseID, h5file)] = (x_query, OPParas, GeoParas, target, BCvertices)

    x_query, OPParas, GeoParas, target, BCvertices = _cache_data[(caseID, h5file)]
    target = target[:, id_train]

    cache_key = (checkpoint_dir, h5file)
    if cache_key not in _cache_geo:
        if checkpoint_dir is not None:
            geo_h5 = os.path.join(_example_dir, checkpoint_dir, 'GeometryPoints.h5')
            with h5py.File(geo_h5, "r") as f:
                x_geo = f['points'][:]
        else:
            from pyDOE import lhs
            x_geo = np.zeros((nPointCloud_geoRep, 3))
            x_geo[:, :2] = lhs(2, nPointCloud_geoRep) * np.array([1, 1.2])[None, :]
        _cache_geo[cache_key] = x_geo

    x_geo = _cache_geo[cache_key].copy()
    # Compute composite SDF: fluid is inside outer wall AND outside all rods
    dis_wall = -signed_distance_to_polygon(x_geo[:, :2], BCvertices)
    centers  = GeoParas.reshape(-1, 2)
    dis_rod  = (np.linalg.norm(x_geo[:, None, :2] - centers[None, :, :], axis=2).min(axis=1)
                - circle_R)
    x_geo[:, 2] = -np.hstack((dis_wall[:, None], dis_rod[:, None])).min(axis=1)

    return x_query, x_geo, OPParas, GeoParas, target, BCvertices


def get_case_data_GM(caseID, id_train, checkpoint_dir=None,
                     h5file='', nPointCloud_geoRep=3000):
    """Load data for a single Rods case with GM (generalised mesh) geometry.

    Returns
    -------
    x_query, x_geo, OPParas, GeoParas, target, BCvertices_GM, BCvertices_out
    """
    id_train = id_train if isinstance(id_train, (slice, list, tuple)) else [id_train]

    if (caseID, h5file) not in _cache_data:
        index = _get_h5_index(h5file)   # O(1) after first call
        assert caseID in index, f"caseID {caseID} not found in {h5file}"
        with h5py.File(h5file, "r") as hf:
            dst = hf["cases"][index[caseID]]
            x_query        = dst['xyd'][:]
            target         = dst['field'][:]
            BCvertices_GM  = dst['boundaryPoints_GM'][:]
            BCvertices_out = dst['boundaryPoints_out'][:]
            OPParas  = dst.attrs['OPParas'].reshape(1, -1)
            GeoParas = dst.attrs['GeoParas'].reshape(1, -1)
        _cache_data[(caseID, h5file)] = (
            x_query, OPParas, GeoParas, target, BCvertices_GM, BCvertices_out
        )

    x_query, OPParas, GeoParas, target, BCvertices_GM, BCvertices_out = _cache_data[(caseID, h5file)]
    target = target[:, id_train]

    cache_key = (checkpoint_dir, h5file)
    if cache_key not in _cache_geo:
        if checkpoint_dir is not None:
            geo_h5 = os.path.join(_example_dir, checkpoint_dir, 'GeometryPoints.h5')
            with h5py.File(geo_h5, "r") as f:
                x_geo = f['points'][:]
        else:
            from pyDOE import lhs
            x_geo = np.zeros((nPointCloud_geoRep, 3))
            x_geo[:, :2] = lhs(2, nPointCloud_geoRep) * np.array([1, 1.2])[None, :]
        _cache_geo[cache_key] = x_geo

    x_geo = _cache_geo[cache_key].copy()
    dis_wall = -signed_distance_to_polygon(x_geo[:, :2], BCvertices_out)
    # Split GM boundary into segments separated by NaN rows
    ind_nan = np.where(np.isnan(BCvertices_GM[:, 0]))[0]
    slices  = np.split(BCvertices_GM, ind_nan + 1)
    dis_GM  = []
    for seg in slices:
        seg = seg[np.isfinite(seg[:, 0])]
        if len(seg) > 0:
            dis_GM.append(signed_distance_to_polygon(x_geo[:, :2], seg)[:, None])
    dis_GM = np.hstack(dis_GM)
    x_geo[:, 2] = -np.hstack((dis_wall[:, None], dis_GM)).min(axis=1)

    return x_query, x_geo, OPParas, GeoParas, target, BCvertices_GM, BCvertices_out


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def buildTopo(x, BCpointClouds, circle_centers, circle_R=0.07):
    triang  = tri.Triangulation(x[:, 0], x[:, 1])
    centers = x[triang.triangles, :].mean(axis=1)
    sdf     = signed_distance_to_polygon(centers, BCpointClouds)
    dis_rod = (np.linalg.norm(centers[:, None, :2] - circle_centers[None, :, :], axis=2).min(axis=1)
               - circle_R)
    triang.set_mask((sdf > 0) | (dis_rod < 0))
    return triang


def buildTopo_GM(x, BCpointClouds_GM, BCpointClouds_out):
    triang  = tri.Triangulation(x[:, 0], x[:, 1])
    centers = x[triang.triangles, :].mean(axis=1)
    dis_wall = -signed_distance_to_polygon(centers, BCpointClouds_out)
    ind_nan  = np.where(np.isnan(BCpointClouds_GM[:, 0]))[0]
    slices   = np.split(BCpointClouds_GM, ind_nan + 1)
    dis_GM   = []
    for seg in slices:
        seg = seg[np.isfinite(seg[:, 0])]
        if len(seg) > 0:
            dis_GM.append(signed_distance_to_polygon(centers, seg)[:, None])
    dis_GM = np.hstack(dis_GM)
    sdf    = -np.hstack((dis_wall[:, None], dis_GM)).min(axis=1)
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
