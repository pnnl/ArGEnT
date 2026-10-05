import copy
import os, sys
import numpy as np
import torch
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from train import set_arguments, setupSystem
import h5py
import argparse
from ArGEnT.utils import treeToNumpy, treeToTensor
from ArGEnT.dataLoader import NumpyDataLoader
from tqdm import tqdm

def get_data_class(model_name: str):
    if model_name == 'PointDeepONet':
        from dataLoader_PointDeepONet import Data
    elif 'ArGEnT' in model_name or model_name in ['standardDeepONet', 'modifiedDeepONet', 'DeepONet']:
        from dataLoader_ArGEnT import Data
    elif 'Transolver' in model_name:
        from dataLoader_Transolver import Data
    else:
        raise ValueError(f'DataLoader for model {model_name} not implemented yet.')
    return Data


def build_test_set(opt, checkpoint_dir, target_fieldNames):
    Data = get_data_class(opt.modelName)
    return Data(
        opt.dataset_path,
        use_fields=target_fieldNames,
        nPointCloud_geoRep=opt.npointCloud_geoRep,
        max_num_points=opt.max_num_points,
        checkpoint_dir=checkpoint_dir,
        dim_space=3,
        task='test',
    )


def build_case_lookup(dataset_path, case_ids_chosen):
    case_no_to_name = {}
    case_no_to_ID = {}
    case_no = -1
    with h5py.File(dataset_path, "r") as hf:
        cases_grp = hf["cases"]
        for caseName, case_grp in cases_grp.items():
            if not isinstance(case_grp, h5py.Group):
                continue
            caseID = case_grp.attrs['caseID']
            if caseID not in case_ids_chosen:
                continue
            case_no += 1
            case_no_to_name[case_no] = caseName
            case_no_to_ID[case_no] = caseID
    return case_no_to_name, case_no_to_ID


def evaluate_model(opt):
    file_suffix, checkpoint_dir, model, target_fieldNames = setupSystem(opt)

    print(f"{file_suffix}, {checkpoint_dir}")

    filepath_to_resume = os.path.join(checkpoint_dir, 'model_checkpoint.ckpt')
    if not os.path.exists(filepath_to_resume):
        print(f"Checkpoint not found, skipping model {opt.modelName}: {filepath_to_resume}")
        return
    model.resume(filepath_to_resume)

    testSet = build_test_set(opt, checkpoint_dir, target_fieldNames)
    case_no_to_name, _case_no_to_ID = build_case_lookup(opt.dataset_path, testSet.caseIDs_chosen)

    testLoader = NumpyDataLoader(
        testSet,
        batchsize_case=opt.batchSize_case,
        batchsize_point=opt.batchSize_point,  # -1 for ArGEnT (all points), 32000 for Transolver
        sampleMethod='sequential',
        drop_last=False,
        shuffle=False,
    )
    pred_all = {}
    target_all = {}
    with torch.no_grad():
        for data in tqdm(testLoader, desc=opt.modelName):
            inputs, target, extra = treeToTensor(data)
            pred = model.forward(inputs)
            pred_numpy = treeToNumpy(pred)
            target_numpy = treeToNumpy(target)

            pad_query_numpy = treeToNumpy(inputs['pad_query'])  # (B, N, 1) bool
            idxBC_case = extra[0] if isinstance(extra, (list, tuple)) else extra
            idxBC_case_numpy = np.asarray(treeToNumpy(idxBC_case)).astype(int).reshape(-1)
            for i, case_no in enumerate(idxBC_case_numpy):
                valid = pad_query_numpy[i, :, 0].astype(bool)  # (N,)
                pred_all[case_no] = pred_numpy[i][valid]    # (n_valid, 1)
                target_all[case_no] = target_numpy[i][valid]

    mean = np.array(testSet.manifest['field_mean'][0][opt.id_train]).reshape(-1, 1)
    std = np.array(testSet.manifest['field_std'][0][opt.id_train]).reshape(-1, 1)

    print(f"\n===== {opt.modelName} =====")
    for direction in ['ver', 'hor', 'dia']:
        pred_cat = np.empty((0, mean.shape[0]))
        target_cat = np.empty((0, mean.shape[0]))
        for case_no in pred_all.keys():
            case_name = case_no_to_name[case_no]
            direction_cur = case_name.split('_')[0]
            if direction_cur != direction:
                continue
            pred_cat = np.concatenate((pred_cat, pred_all[case_no]), axis=0)
            target_cat = np.concatenate((target_cat, target_all[case_no]), axis=0)
        if pred_cat.size == 0:
            print(f"Errors for direction-{direction}")
            print('No cases found.')
            continue
        pred_cat = pred_cat * std + mean
        target_cat = target_cat * std + mean
        error = pred_cat - target_cat
        MAE = np.abs(error).mean()
        RMSE = np.square(error).mean() ** 0.5
        L2 = np.linalg.norm(error) / np.linalg.norm(target_cat)
        print(f"Errors for direction-{direction}")
        print(f'MAE={MAE}, RMSE={RMSE}, L2={L2}')

def main():
    parser = set_arguments(argparse.ArgumentParser(description="Reading hyperparameters"))
    parser.add_argument(
        '--modelNames',
        type=str,
        default='',
        help='Comma-separated list of model names to evaluate. Defaults to the single --modelName value.',
    )
    opt = parser.parse_args()

    model_names = [name.strip() for name in opt.modelNames.split(',') if name.strip()]
    if not model_names:
        model_names = [opt.modelName]

    for model_name in model_names:
        model_opt = copy.deepcopy(opt)
        model_opt.modelName = model_name
        if 'Transolver' in model_name:
            model_opt.batchSize_case = 1
            model_opt.max_num_points = -1
            model_opt.batchSize_point = 32000  # match training; avoids OOM on large cases
        else:
            model_opt.batchSize_case = 32
            model_opt.batchSize_point = -1  # evaluate on all valid points
        evaluate_model(model_opt)

if __name__ == '__main__':
    main()








