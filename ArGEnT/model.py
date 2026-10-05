# -*- coding: utf-8 -*-
"""
Created on Mon Feb  5 10:35:48 2024

@author: chen096
"""
#%%

import torch
import numpy as np
from tqdm import tqdm
import time
import os
import ArGEnT
from ArGEnT.utils import  treeToNumpy, treeToTensor
import logging
logger = logging.getLogger(__name__)


torch.backends.cudnn.benchmark     =  True
torch.backends.cudnn.deterministic =  True
os.environ["CUDA_LAUNCH_BLOCKING"] =  "1"
seed=666
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.multiprocessing.set_sharing_strategy('file_system')
torch.autograd.set_detect_anomaly(True)



# Support for different types of models for irregular geometry: ArGEnT, PointDeepONet, Transolver
class model_irregular_geometry():
    def __init__(self, modelName='ArGEnT_cross',
                       modelParas=None,):
        self.modelName = modelName
        self.modelParas = modelParas
        if 'ArGEnT' in modelName:            
            if 'self' in modelName:
                modelParas['attention_type'] = 'self'
            elif 'cross' in modelName:
                modelParas['attention_type'] = 'cross'
            elif 'hybrid' in modelName:
                modelParas['attention_type'] = 'hybrid'
                modelParas['depth'] = modelParas['depth'] // 2
                logger.info(f"Using hybrid attention, the first half of the layers will use cross attention and the second half will use self attention.")
            else:
                raise ValueError(f"Unknown attention type in model name: {modelName}")
            self.model = ArGEnT.ArGEnT_DeepONet(**modelParas)
        elif modelName=='standardDeepONet':
            self.model = ArGEnT.standardDeepONet(**modelParas)
        elif modelName=='modifiedDeepONet':
            self.model = ArGEnT.modifiedDeepONet(**modelParas)
        elif modelName=='PointDeepONet':
            self.model = ArGEnT.PointDeepONet(**modelParas)
        elif modelName=='Transolver':
            self.model = ArGEnT.Transolver(**modelParas) 
        elif modelName=='TransolverPlus':
            self.model = ArGEnT.TransolverPlus(**modelParas) 
        else:
            raise NotImplementedError(f"Model {modelName} is not implemented")       
        self.numParas = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return 

    def forward(self, inputs):
        if 'ArGEnT' in self.modelName:
            x_query, x_geo, OPParas, pad_query = inputs['x_query'], inputs['x_kv'], inputs['OPParas'], inputs['pad_query']
            dim_kv = self.modelParas['dim_kv']
            dim_query = self.modelParas['dim_query']
            x_query = x_query[..., :dim_query]
            x_geo = x_geo[..., :dim_kv]
            padding_kv = None
            if 'self' in self.modelName:
                x_geo = x_query
                padding_kv = pad_query
            if 'hybrid' in self.modelName:
                padding_kv = pad_query

            outputs = self.model(x_query=x_query, x_kv=x_geo, OPParas=OPParas, padding_kv=padding_kv)
        elif self.modelName in ['standardDeepONet', 'modifiedDeepONet']:
            x_query, OPParas, GeoParas = inputs['x_query'], inputs['OPParas'], inputs['GeoParas']
            outputs = self.model(x_query=x_query, Paras=torch.cat([OPParas, GeoParas], dim=-1))
        elif self.modelName=='PointDeepONet':
            trunk, geom, cond, pad_query = inputs['trunk'], inputs['geom'], inputs['cond'], inputs['pad_query']
            outputs = self.model(trunk=trunk, geom=geom, cond=cond)            
        elif 'Transolver' in self.modelName:
            x_query = inputs['x_query']
            OPParas = inputs['OPParas']
            pad_query = inputs['pad_query']
            pos = inputs['pos']
            assert x_query.shape[0] == 1 # Transolver only works for batchsize 1 in their implementation
            pad_query_oneCase = pad_query[0,:,0].bool()
            x_query_in = x_query[:,pad_query_oneCase,:]
            pos_in = pos[:,pad_query_oneCase,:]
            if self.modelName=='TransolverPlus':
                data = (x_query_in, pos_in, OPParas.squeeze(1))
            else:
                x_query_in_merge =torch.cat((x_query_in, torch.tile(OPParas, (1, x_query_in.shape[1], 1))), dim=-1)
                data = (x_query_in_merge, pos_in)
            outputs_in = self.model(data)
            output_all = torch.zeros(
                (1, pad_query.shape[1], outputs_in.shape[-1]),
                dtype=outputs_in.dtype,
                device=outputs_in.device,
            )
            output_all[0, pad_query_oneCase, :] = outputs_in[0]
            outputs = output_all
        return outputs


    def autograd_x(self, u, x, component=0):
        """
        Input:
            u: predicted points data, [b, n, d_output]
            x: input points data, [b, n, d_input]
        Return:
            grad_pred: gradient of pred w.r.t. x, [b, n, d_input]
        """
        grad_pred = torch.autograd.grad(u[...,component], x, grad_outputs=torch.ones_like(u[...,component]),
                                        create_graph=True)[0]
        return grad_pred

    def resume(self, filepath_to_resume):
        print(f'Resuming checkpoint from: {filepath_to_resume}')
        ckpt = torch.load(filepath_to_resume, map_location=lambda storage, loc: storage)
        self.model.load_state_dict(ckpt['model'])
        logging.info(' [*] Loading checkpoint from %s succeed!' % filepath_to_resume)
        return
    def saveCheckpoint(self, filepath_to_save, n_iter):
        # save checkpoint if needed
        ckpt = {
            'model': self.model.state_dict(),
            'n_iter': n_iter,
        }
        torch.save(ckpt, filepath_to_save)
        logging.info(' [*] Saving checkpoint to %s succeed!' % filepath_to_save)
        del ckpt
        return

    def getError(self, dataLoader, sizeRatio_limit=1.0, batch_limit=10000000):
        was_training = self.model.training
        self.model.eval()
        all_mse = np.empty(0)
        all_mae = np.empty(0)
        all_errorL2 = np.empty(0)
        n_points = len(dataLoader.dataset)*dataLoader.dataset.max_num_points
        n_points_test = 0
        try:
            for j, data in enumerate(tqdm(dataLoader)):
                inputs, targets, extras = treeToTensor(data)
                pad_query = inputs['pad_query']
                if n_points_test >= int(n_points*sizeRatio_limit) and j >= batch_limit: break
                n_points_test += pad_query.shape[0]*pad_query.shape[1]
                pred=self.forward(inputs)            
                with torch.no_grad():
                    nValid = torch.sum(pad_query, dim=(1,2))*pred.shape[-1]
                    mse = torch.sum(torch.square(pred-targets)*pad_query, dim=(1,2))/nValid
                    mae = torch.sum(torch.abs(pred-targets)*pad_query, dim=(1,2))/nValid
                    ms  = torch.sum(torch.square(targets)*pad_query, dim=(1,2))/nValid
                    error = torch.sqrt(mse/ms)
                    all_errorL2 =np.concatenate((all_errorL2,   treeToNumpy(error)))
                    all_mse =np.concatenate((all_mse, treeToNumpy(mse)))
                    all_mae =np.concatenate((all_mae, treeToNumpy(mae)))
        finally:
            if was_training:
                self.model.train()
            
        avg_mse = all_mse.mean()
        avg_mae = all_mae.mean()
        avg_errorL2=all_errorL2.mean()    
        return avg_mse, avg_mae, avg_errorL2




    def train(self, opt, 
              dataLoaders=None,
              target_fieldNames=["u","v","w","p"], 
              file_suffix='--', 
              checkpoint_dir='.'):            
        # adaptive weights for training points
        from ArGEnT import SAweight
        trainLoader, validateLoader, testLoader = dataLoaders
        if opt.useSAweight:
            b,n,c=len(trainLoader.dataset), trainLoader.dataset.max_num_points,trainLoader.dataset.Nout
            SAweights = SAweight((b,n,c), doUpdate=opt.useSAweight)

        # create optimizers
        all_parameters = list(self.model.parameters())
        if not opt.useSOAP:
            enc_optim = torch.optim.Adam(all_parameters,
                                    lr=opt.lr, weight_decay=0)
            enc_scheduler = torch.optim.lr_scheduler.LambdaLR(enc_optim,
                                         lr_lambda=lambda step: opt.lr_decayRate**(step/max(1, opt.iters//400)) )
            # use OneCycleLR for Transolver and TransolverPlus according to their implementation
            if opt.modelName in ['Transolver', 'TransolverPlus']: 
                enc_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    enc_optim,
                    max_lr=opt.lr,
                    total_steps=opt.iters,
                )        
        else:
            from ArGEnT.SOAP.soap import SOAP
            enc_optim = SOAP(all_parameters, lr = opt.lr_SOAP, betas=(.95, .95), weight_decay=0, precondition_frequency=opt.freq_SOAP)
            # dummy scheduler
            enc_scheduler = torch.optim.lr_scheduler.LambdaLR(enc_optim,
                                        lr_lambda=lambda step: 1.0 )


        # load checkpoint if needed/ wanted
        start_n_iter = 0        
        if opt.resume:
            self.resume(opt.path_to_resume)
        avg_error_validate_best = 1e10
        # Optional low-overhead training profiler. Profiling is disabled unless
        # explicitly enabled by the caller.
        profile_enabled = bool(getattr(opt, "profile_performance", False))
        profile_every = max(1, int(getattr(opt, "profile_every", 100)))
        profile_records = []
        profile_device = next(self.model.parameters()).device

        # now we start the main loop
        self.model.train()
        with tqdm(total=opt.iters) as pbar:
            pbar.update(start_n_iter)
            train_data_iter = iter(trainLoader)
            for n_iter in range(start_n_iter, opt.iters):
                self.model.train()
                should_profile = (
                    profile_enabled
                    and n_iter % profile_every == 0
                )
                if should_profile:
                    if profile_device.type == "cuda":
                        torch.cuda.synchronize(profile_device)
                        torch.cuda.reset_peak_memory_stats(profile_device)
                    profile_start = time.perf_counter()

                lr = min([para['lr'] for para in enc_optim.param_groups ])
                try:
                    dat_train = next(train_data_iter)
                except StopIteration:
                    # StopIteration is thrown if dataset ends and then reinitialize data loader
                    del train_data_iter
                    train_data_iter = iter(trainLoader)
                    dat_train = next(train_data_iter)

                inputs, targets, (idx_case, idx_points) = treeToTensor(dat_train)
                pad_query = inputs['pad_query']
                pred=self.forward(inputs)
                R2= torch.square(pred - targets)*pad_query
                
                if opt.useSAweight:                
                    idx_case = treeToNumpy(idx_case).astype(np.int64)
                    idx_points = treeToNumpy(idx_points).astype(np.int64)                     
                    irdr =SAweights.update_step1(treeToNumpy(R2),
                                                idx_case, idx_points, pad_query.sum().item(), n_iter+1)

                    irdrMean = irdr.mean()
                    weights = SAweights.update_step2(irdr, irdrMean, idx_case, idx_points, n_iter+1)

                    loss = treeToTensor(SAweights.lamda) * torch.mean(treeToTensor(weights)*R2)*pad_query.numel()/torch.sum(pad_query)
                loss_noweights = torch.mean(R2)*pad_query.numel()/torch.sum(pad_query)
                if not opt.useSAweight:
                    loss = loss_noweights
                    
                enc_optim.zero_grad()
                loss.backward()
                if opt.useSAweight:
                    SAweights.updateLamda(enc_optim, lr)

                # Unscales gradients and calls
                enc_optim.step()

                enc_scheduler.step()

                if should_profile:
                    if profile_device.type == "cuda":
                        torch.cuda.synchronize(profile_device)
                    profile_record = {
                        "iteration": n_iter,
                        "step_time_seconds": time.perf_counter() - profile_start,
                        "loss": float(loss_noweights.detach().cpu()),
                    }
                    if profile_device.type == "cuda":
                        profile_record.update(
                            {
                                "peak_gpu_memory_allocated_gb": (
                                    torch.cuda.max_memory_allocated(profile_device)
                                    / (1024**3)
                                ),
                                "peak_gpu_memory_reserved_gb": (
                                    torch.cuda.max_memory_reserved(profile_device)
                                    / (1024**3)
                                ),
                            }
                        )
                    else:
                        profile_record.update(
                            {
                                "peak_gpu_memory_allocated_gb": None,
                                "peak_gpu_memory_reserved_gb": None,
                            }
                        )
                    profile_records.append(profile_record)
                    logger.info(
                        "PROFILE iteration=%d step_time_seconds=%.6f "
                        "loss=%.8e peak_gpu_memory_allocated_gb=%s "
                        "peak_gpu_memory_reserved_gb=%s",
                        profile_record["iteration"],
                        profile_record["step_time_seconds"],
                        profile_record["loss"],
                        profile_record["peak_gpu_memory_allocated_gb"],
                        profile_record["peak_gpu_memory_reserved_gb"],
                    )

                pbar.set_description(f'iter {n_iter}--Total loss : {loss_noweights.item():11.4e} ||')
                pbar.update(1)

                start_time = time.time()

                if (n_iter-1) % opt.ckpt_every == 0 or n_iter >= opt.iters:
                    logger.info('Testing')
                    #print('Testing')
                    
                    avg_mse, avg_mae, avg_errorL2 = self.getError(testLoader)
                    avg_mse_validate, avg_mae_validate, avg_errorL2_validate = self.getError(validateLoader, sizeRatio_limit=0.1, batch_limit=3)

                    # Print testing results
                    logger.info(f'Current iteration: {n_iter}')
                    logger.info(f'Total loss : {loss_noweights.item():11.4e}')
                    logger.info(f'Testing MSE, MAE, and L2 relative error: {avg_mse:11.4e}, {avg_mae:11.4e}, {avg_errorL2:11.4e}')
                    logger.info(f'Validation MSE, MAE, and L2 relative error: {avg_mse_validate:11.4e}, {avg_mae_validate:11.4e}, {avg_errorL2_validate:11.4e}')
                    # save current checkpoint and best model if applicable
                    self.saveCheckpoint(os.path.join(checkpoint_dir,f'model_checkpoint.ckpt'), n_iter)      
                    if avg_errorL2_validate < avg_error_validate_best:
                        avg_error_validate_best = avg_errorL2_validate
                        self.saveCheckpoint(os.path.join(checkpoint_dir,f'model_checkpoint_best.ckpt'), n_iter)   
                        if n_iter >= opt.iters:
                            break

        if profile_enabled:
            profile_summary = {
                "profiling_enabled": True,
                "profile_every": profile_every,
                "profiled_iterations": len(profile_records),
                "device": str(profile_device),
                "gpu_name": (
                    torch.cuda.get_device_name(profile_device)
                    if profile_device.type == "cuda"
                    else None
                ),
                "records": profile_records,
            }
            if profile_records:
                step_times = [
                    record["step_time_seconds"] for record in profile_records
                ]
                profile_summary.update(
                    {
                        "mean_step_time_seconds": float(np.mean(step_times)),
                        "peak_gpu_memory_allocated_gb": max(
                            record["peak_gpu_memory_allocated_gb"]
                            for record in profile_records
                            if record["peak_gpu_memory_allocated_gb"] is not None
                        )
                        if profile_device.type == "cuda"
                        else None,
                        "peak_gpu_memory_reserved_gb": max(
                            record["peak_gpu_memory_reserved_gb"]
                            for record in profile_records
                            if record["peak_gpu_memory_reserved_gb"] is not None
                        )
                        if profile_device.type == "cuda"
                        else None,
                    }
                )
            logger.info(
                "PROFILE SUMMARY enabled=%s profile_every=%d "
                "profiled_iterations=%d mean_step_time_seconds=%s "
                "peak_gpu_memory_allocated_gb=%s "
                "peak_gpu_memory_reserved_gb=%s",
                profile_summary["profiling_enabled"],
                profile_summary["profile_every"],
                profile_summary["profiled_iterations"],
                profile_summary.get("mean_step_time_seconds"),
                profile_summary.get("peak_gpu_memory_allocated_gb"),
                profile_summary.get("peak_gpu_memory_reserved_gb"),
            )
