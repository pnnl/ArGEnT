import numpy as np
import torch

class SAweight():
    def __init__(self, shape, doUpdate=True, betaC=0.999, betaW=0.999, eps=1e-8):
        self.SAweights=np.ones(shape)
        self.exp_sq=np.zeros(shape)
        self.last_seen=np.zeros(shape)
        self.lamda = 1
        self.doUpdate = doUpdate
        self.weights_L2 = 1
        self.betaC=betaC   
        self.betaW=betaW
        self.eps=eps
    def update_step1(self, lossVec, idx_case,idx_points,nValid, step):
        if not self.doUpdate:
            return None
        idx = (idx_case[:,None], idx_points)
        eps=1e-8
        dd_step=(step-self.last_seen[idx])

        beta_effect  = self.betaC**(dd_step)        
        self.exp_sq[idx] = self.exp_sq[idx]*beta_effect + (1-beta_effect)*lossVec**2
        exp_sq_tilde = self.exp_sq[idx]/(1-self.betaC**step)
        irdr = lossVec/(np.sqrt(exp_sq_tilde)+self.eps)
        return irdr
    def update_step2(self, irdr, irdrMean, idx_case, idx_points, step):
        idx = (idx_case[:,None], idx_points)
        if not self.doUpdate:
            return self.SAweights[idx]
        ref_weights=irdr/irdrMean
        dd_step=(step-self.last_seen[idx])
        betaW_effect = self.betaW**(dd_step)
        self.last_seen[idx] = step
        self.SAweights[idx] = betaW_effect*self.SAweights[idx] + (1-betaW_effect)*ref_weights        
        return self.SAweights[idx]
    
    def updateLamda(self, optim, lr):
        if not self.doUpdate:
            return
        # return
        with torch.no_grad():
            NTK=0
            for paras in optim.param_groups:
                for th in paras['params']:
                    if th.grad is not None:
                         NTK += th.grad.square().sum()/self.lamda
            lamda  = (1-lr)*self.lamda+ lr*(2/lr/(NTK.item()+1E-8))
            for paras in optim.param_groups:
                for th in paras['params']:
                    if th.grad is not None:
                         th.grad *=lamda/self.lamda
            self.lamda = lamda
        return 
   
        
    

        
