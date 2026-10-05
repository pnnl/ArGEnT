# -*- coding: utf-8 -*-
"""
Created on Mon Feb  5 10:35:48 2024

@author: chen096
"""
#%%

import os,sys
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(os.path.dirname(script_dir))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
try:
    import tomllib
except ImportError:
    import tomli as tomllib
from ArGEnT import config
config.oneKey_configure(use_cuda=True, precision=32, seed=42)

from ArGEnT.utils import str2bool
from ArGEnT.model import model_irregular_geometry
import argparse
import torch


import socket
hostname = socket.gethostname().lower()
 

default_data_dir = os.path.join(script_dir, 'data')

def set_arguments(parser):
    # problem related
    
    # basic training settings
    parser.add_argument('--lr', type=float, default=1e-3, help='learing rate for Adam optimizer')
    parser.add_argument('--iters', type=int, default=100000, help='Number of training iterations.')   
    parser.add_argument('--lr_decayRate', type=float, default=0.99, help='decay rate for learning rate for every iters/400 steps')  
    parser.add_argument('--lr_SOAP', type=float, default=1e-3, help='learning rate for SOAP optimizer')
    parser.add_argument('--freq_SOAP', type=int, default=2, help='precondition frequency for SOAP optimizer, the higher the less frequent')
         
    # for dataset
    parser.add_argument('--nRods', type=int, default=5, help='number of rods in the domain (1,3,5), used to choose dataset.')  
    parser.add_argument('--id_train', type=int, default=0, help='0: phie_neg, 1: eta_neg, 2: cR, 3: u, 4:v, 5:p, 543210 / -1: all fields')
    parser.add_argument('--npointCloud_geoRep', type=int, default=200, help='number of points for geometry representation, used for cross attention')
    parser.add_argument('--batchSize_case', type=int, default=1, help='number of cases in each batch ')
    parser.add_argument('--batchSize_point', type=int, default=500, help='number points  in each batch of each case, set to -1 to use all points')
    
    # method related
    parser.add_argument('--repeatID', type=int, default=0, help='repeatID')
    parser.add_argument('--useSAweight', type=str2bool, default=True, help='whether use Self-Attention weight')
    parser.add_argument('--max_num_points', type=int, default=3000, help='maximum number of points to pad to for each case, None for using 95 percentile')
    parser.add_argument('--useSOAP', type=str2bool, default=False, help='whether use SOAP')
    parser.add_argument('--modelName', type=str, default='standardDeepONet', help='model name: ArGEnT_cross, ArGEnT_self, ArGEnT_hybrid, PointDeepONet, Transolver, TransolverPlus, standardDeepONet, modifiedDeepONet')
    
    # model checkpoints
    parser.add_argument('--resume', type=str2bool, default=False, help='If set resumes training from provided checkpoint.')
    parser.add_argument('--path_to_resume', type=str, default='', help='Path to checkpoint to resume training.')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Path to log, save checkpoints.')
    parser.add_argument('--ckpt_every', type=int, default=100, help='Save model checkpoints every certain iterations.')    
    return parser

def get_dataLoader(opt, checkpoint_dir, target_fieldNames):
    if opt.modelName=='PointDeepONet':
        from dataLoader_PointDeepONet import Data
    elif 'ArGEnT' in opt.modelName or opt.modelName in ['standardDeepONet', 'modifiedDeepONet']:     
        from dataLoader_ArGEnT import Data
    elif 'Transolver' in opt.modelName:    
        from dataLoader_Transolver import Data
    else:
        raise ValueError(f'DataLoader for model {opt.modelName} not implemented yet.')
    trainSet = Data(opt.dataset_path,
                use_fields=target_fieldNames,
                nPointCloud_geoRep=opt.npointCloud_geoRep,
                max_num_points=opt.max_num_points,
                checkpoint_dir=checkpoint_dir,
                task='train',
                dim_space=2)
    testSet = Data(opt.dataset_path,
                use_fields=target_fieldNames,
                max_num_points=trainSet.max_num_points,
                checkpoint_dir=checkpoint_dir,
                task='test',
                dim_space=2)
    from ArGEnT.dataLoader import NumpyDataLoader
    loaders = []
    for i, dset in enumerate([trainSet,trainSet, testSet]):
        loader = NumpyDataLoader(
            dset,
            batchsize_case=opt.batchSize_case,
            batchsize_point=opt.batchSize_point,
            sampleMethod='sequential',
            drop_last=True if i==0 else False,
            shuffle=True,  )
        loaders.append(loader)    
    return loaders #trainLoader, validateLoader, testLoader


def setupSystem(opt):
    opt.dataset_path = os.path.join(default_data_dir, f'{opt.nRods}c_VarU_Rec_forTrain.h5')
    
    file_suffix=f"_nRods={opt.nRods}_repeatID={opt.repeatID}_useSAweight={opt.useSAweight}_useSOAP={opt.useSOAP}_modelName={opt.modelName}_idTrain={opt.id_train}"
    checkpoint_dir = os.path.join(opt.log_dir, 'model_ckpt'+file_suffix)
    os.makedirs(checkpoint_dir, exist_ok=True)    


    if opt.id_train in [0,1,2,3,4,5]:
        id_train=opt.id_train
    elif opt.id_train==543210 or opt.id_train==-1:
        id_train=slice(0,6)
    else:
        raise ValueError('id_train not recognized, should be 0,1,2,3 for training one target at a time  or 3210/-1 for training all targets together')
    
    target_fieldNames=["phie_neg","eta_neg","cR","u","v","p"][id_train]
    Nout = len(target_fieldNames) if isinstance(target_fieldNames, list) else 1
    
    # load model parameters
    model_params_path = os.path.join(script_dir, 'model_params.toml')
    with open(model_params_path, 'rb') as f:
        model_params_all = tomllib.load(f)
    assert opt.modelName in ['ArGEnT_cross', 'ArGEnT_self', 'ArGEnT_hybrid',
                              'PointDeepONet', 'Transolver', 'TransolverPlus',
                              'standardDeepONet', 'modifiedDeepONet'], f'Model {opt.modelName} not recognized'

    identity = opt.modelName
    identity = 'ArGEnT' if 'ArGEnT' in identity else identity
    identity = 'Transolver' if 'Transolver' in identity else identity
    identity = 'DeepONet' if identity in ['standardDeepONet', 'modifiedDeepONet'] else identity
    model_params = model_params_all[identity]['model_params']
    if opt.modelName == 'TransolverPlus':
        # in TransolverPlus, the query points and condition parameters are treated as separate inputs rather than being concatenated as one input in Transolver
        model_params['space_dim'] = 3  # xyd
        model_params['cond_dim'] = 101  # U_inf, V_inf
    if opt.modelName in ['standardDeepONet', 'modifiedDeepONet']:
        model_params['dim_params'] = opt.nRods*2 + 101 # rod center coordinates + inlet velocity profile

                        
    if 'ArGEnT' in opt.modelName:
        dim_query = 2 if 'no_sdf' in opt.modelName else 3  # (x,y) or (x,y,sdf)
        if 'self' in opt.modelName:
            dim_kv = dim_query 
        elif 'cross' in opt.modelName or 'hybrid' in opt.modelName:
            dim_kv = 3 # (x,y,sdf), sdf is mandatory for cross and hybrid attention to represent the geometry
        model_params['dim_query'] = dim_query
        model_params['dim_kv'] = dim_kv
    if 'ArGEnT' in opt.modelName or opt.modelName in ['standardDeepONet', 'modifiedDeepONet']:
        model_params['dim_out'] = Nout 
    elif opt.modelName=='PointDeepONet':
        model_params['D_out'] = Nout 
    elif 'Transolver' in opt.modelName:
        model_params['out_dim'] = Nout 

    model= model_irregular_geometry(modelName=opt.modelName,
                                    modelParas=model_params,)      
    return file_suffix, checkpoint_dir, model, target_fieldNames



if __name__ == "__main__":
    parser = set_arguments(argparse.ArgumentParser(description="Reading hyperparameters"))
    opt = parser.parse_args()
    if 'Transolver' in opt.modelName:
        opt.batchSize_case = 1  #Transolver/TransolverPlus models only support batch size 1, following the original implementation
        opt.max_num_points = -1 # use all points by default for Transolver/TransolverPlus models
        opt.batchSize_point = -1 # use full batch by default for Transolver/TransolverPlus models
        opt.iters = 800000 # use about 400 epochs for Transolver/TransolverPlus models, following the original implementation 
        opt.ckpt_every = 2000 #  epoch size        
    
    file_suffix, checkpoint_dir, model, target_fieldNames = setupSystem(opt)
    from ArGEnT.logger import getLogger
    logFile = os.path.join(opt.log_dir, 'logging_info'+file_suffix+'.txt')
    logger=getLogger(logFile=logFile)
    logger.info('=======Option used=======')
    for arg in vars(opt):
        logger.info(f'{arg}: {getattr(opt, arg)}')    
    logger.info('=========================')
    logger.info('=======Model=======')
    for k, v in model.model.input_params.items():
        logger.info(f'{k}: {v}')
    logger.info(f'Total trainable parameters: {model.numParas}')
    logger.info('=========================')
    
    dataLoaders = get_dataLoader(opt, checkpoint_dir, target_fieldNames)
    # train the model
    model.train(opt, dataLoaders=dataLoaders, target_fieldNames=target_fieldNames, checkpoint_dir=checkpoint_dir)

