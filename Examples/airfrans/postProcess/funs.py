"""
Post-processing utilities for the airfrans example.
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
# Data loading helpers
# ---------------------------------------------------------------------------

_cache_data     = {}
_cache_geo      = {}
_cache_h5_index = {}


def _get_h5_index(h5file):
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
    id_train = id_train if isinstance(id_train, (slice, list, tuple)) else [id_train]

    if (caseID, h5file) not in _cache_data:
        index = _get_h5_index(h5file)
        assert caseID in index, f"caseID {caseID} not found in {h5file}"
        with h5py.File(h5file, "r") as hf:
            dst = hf["cases"][index[caseID]]
            x_query    = dst['xyd'][:]
            target     = dst['field'][:]
            BCvertices = dst['boundaryPoints'][:] if 'boundaryPoints' in dst else None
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
            x_geo[:, :2] = (lhs(2, nPointCloud_geoRep)
                            * np.array([6.0, 3.0])[None, :]
                            + np.array([-2.0, -1.5])[None, :])
        _cache_geo[cache_key] = x_geo

    x_geo = _cache_geo[cache_key].copy()
    if BCvertices is not None:
        x_geo[:, 2] = signed_distance_to_polygon(x_geo[:, :2], BCvertices)

    return x_query, x_geo, OPParas, GeoParas, target, BCvertices


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def buildTopo(x, BCpointClouds):
    triang  = tri.Triangulation(x[:, 0], x[:, 1])
    centers = x[triang.triangles, :].mean(axis=1)
    sdf     = signed_distance_to_polygon(centers, BCpointClouds)
    triang.set_mask(sdf <= 0)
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
