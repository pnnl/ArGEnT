# %%
import os, sys
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
})
import json

from funs import get_clipping_ranges_for_direction, get_geo_data
from funs import get_case_prediction, get_model

data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
h5file   = os.path.join(data_dir, "bracket_forTrain.h5")
varNames = ["ux", "uy", "uz", "vms"]

OPPara_names = ['mass', 'load', 'dircetion_x', 'dircetion_y', 'dircetion_z']

sdf_file     = os.path.join(data_dir, "sdf_GeoPoints.npz")
targets_file = os.path.join(data_dir, "targets.npz")
xyzdmlc_file = os.path.join(data_dir, "xyzdmlc.npz")

manifestFile = h5file.replace('.h5', '_manifest.json')
with open(manifestFile, 'r') as f:
    manifest = json.load(f)
xyzd_mean    = manifest['xyzd_mean']
xyzd_std     = manifest['xyzd_std']
opParas_mean = manifest['opParas_mean']
opParas_std  = manifest['opParas_std']
field_mean   = manifest['field_mean']
field_std    = manifest['field_std']
caseIDs_train   = manifest['train_full']
caseIDs_test    = manifest['test_full']
caseNames_train = manifest['train_full_caseNames']
caseNames_test  = manifest['test_full_caseNames']
caseDict = {i: name for i, name in zip(caseIDs_train + caseIDs_test,
                                        caseNames_train + caseNames_test)}

caseID_plot   = caseIDs_test[6]
caseName_plot = caseDict[caseID_plot]
batchSize     = 3000
useSAweight   = False

data_sdf      = np.load(sdf_file)
data_targets  = np.load(targets_file)
data_xyzdmlc  = np.load(xyzdmlc_file)


# %%
import pyvista as pv
_cache = {}


def plot_case_prediction_ax(ax, caseName, scalar_field, name_show, range):
    a_min, a_max = range
    mesh_file = caseName[len(caseName.split('_')[0]) + 1:]
    mesh_file = os.path.join(data_dir, 'VolumeMesh', 'VolumeMesh', f'{mesh_file}.vtk')
    if mesh_file in _cache:
        msh = _cache[mesh_file]
    else:
        msh = pv.read(mesh_file)
        print(f"Successfully loaded mesh with {msh.n_cells} cells and {msh.n_points} points")
        _cache[mesh_file] = msh
    msh[name_show] = np.append(scalar_field, [0.] * 5)
    pl = pv.Plotter(off_screen=True)
    pl.add_mesh(msh, show_edges=False, lighting=True, ambient=0.3, diffuse=0.7,
                specular=0.3, specular_power=30, scalars=name_show, cmap='jet',
                clim=(a_min, a_max), point_size=10, render_points_as_spheres=True,
                show_scalar_bar=False, opacity=1.0)
    pl.reset_camera(msh.bounds)
    pl.camera.zoom(1.25)
    pl.remove_bounds_axes()
    pl.enable_eye_dome_lighting()
    img = pl.screenshot(return_img=True)
    pl.close()
    ax.imshow(img)
    import matplotlib as mpl
    norm = mpl.colors.Normalize(vmin=a_min, vmax=a_max)
    sm = plt.cm.ScalarMappable(cmap='jet', norm=norm)
    cb = plt.colorbar(sm, ax=ax, shrink=0.8, location='top', pad=-0.05)
    cb.set_label(name_show, fontsize=14)
    cb.set_ticks([a_min, (a_min + a_max) / 2, a_max])
    cb.ax.tick_params(labelsize=12)
    ax.axis('off')


# %%
def plot_case_prediction(caseName, predictions, varNames_plot,
                         height=6, fontsize=14, labelpad=10, plotTruth=False):
    targets = data_targets[caseName]
    nFields = len(predictions)
    nrows = 2
    fig, axes = plt.subplots(
        nrows, nFields, figsize=(4*nFields, height/2*nrows),
        gridspec_kw={'hspace': 0.005, 'wspace': 0.1}
    )
    axes = axes.reshape(nrows, nFields)
    direction = caseName.split('_')[0]
    clipping_ranges = get_clipping_ranges_for_direction(direction)
    for idx_var in range(nFields):
        iVar_component = varNames.index(varNames_plot[idx_var])
        targets_i = targets[:, iVar_component]
        pred_i    = predictions[idx_var][:, 0]
        a_min, a_max = clipping_ranges[iVar_component]
        targets_i = np.clip(targets_i, a_min, a_max)
        fieldName_latex = [r"u_x", r"u_y", fr"u_z", r"\sigma_{vm}"][iVar_component]
        vmin, vmax = targets_i.min(), targets_i.max()
        for j in range(nrows):
            if j == 0:
                pltVar = pred_i
                label  = fr'${fieldName_latex}$ prediction'
            elif plotTruth and j == 1:
                pltVar = targets_i
                label  = fr'${fieldName_latex}$ truth'
            ax = axes[j, idx_var]
            plot_case_prediction_ax(ax, caseName, pltVar, label, (vmin, vmax))


# %%
def predict_and_plot(caseName_plot, id_test=0):
    predictions     = []
    varNames_toPlot = varNames[:]
    for varName in varNames_toPlot:
        iVar = varNames.index(varName)
        file_suffix, model, checkpoint_dir, target_fieldNames = get_model(
            modelName='ArGEnT_cross',
            id_train=varNames_toPlot.index(varName),
            repeatID=444,
            useSAweight=useSAweight,
        )
        x_geo = get_geo_data([caseName_plot], h5file, checkpoint_dir)[0]

        xyzdmlc = data_xyzdmlc[caseName_plot]
        i_start = np.arange(0, xyzdmlc.shape[0], batchSize)
        prediction = np.empty((0, 1))
        from tqdm import tqdm
        for ii in tqdm(i_start):
            i_end = min(ii + batchSize, xyzdmlc.shape[0])
            x_query_batch = (xyzdmlc[ii:i_end, :4] - xyzd_mean) / xyzd_std
            load    = xyzdmlc[0, 5:6] * xyzdmlc[0, 6:9]
            OPParas = np.concatenate([xyzdmlc[0, 4:5], load]).reshape(1, -1)
            OPParas = (OPParas - opParas_mean) / opParas_std
            prediction_batch = get_case_prediction(
                model, x_query_batch, x_geo, pad_query=None, OPParas=OPParas
            )
            prediction = np.vstack([prediction, prediction_batch])
        prediction = prediction * field_std[0][iVar] + field_mean[0][iVar]
        predictions.append(prediction)

    targets = data_targets[caseName_plot]
    predictions_array = np.concatenate(predictions, axis=1)
    err_L2 = (np.linalg.norm(predictions_array - targets, axis=0)
              / np.linalg.norm(targets, axis=0))
    print(f"L2 relative error for case {caseName_plot}:")
    print(err_L2)
    plot_case_prediction(caseName_plot, predictions, varNames_toPlot,
                         height=8, fontsize=24, labelpad=20, plotTruth=True)
    plt.savefig(f'Fig_bracket_casePrediction_{id_test:04d}.png', dpi=600)


if __name__ == "__main__":
    from tqdm import tqdm
    id_test = -1
    for caseID_plot in tqdm(caseIDs_test):
        caseName_plot = caseDict[caseID_plot]
        if 'dia' not in caseName_plot:
            continue
        id_test += 1
        print(f"Processing case {caseName_plot} with ID {id_test}")
        predict_and_plot(caseName_plot, id_test=id_test)
