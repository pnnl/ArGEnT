import os, sys
import numpy as np
from ArGEnT.dataLoader import Data as Data_parent

class Data(Data_parent):
    def __init__(self,
                 data_path=None,               # path to train data, a pickle file
                 max_num_points = None,
                 nPointCloud_geoRep=2000,
                 use_fields=[],
                 dtype=np.float32,
                 checkpoint_dir=None,
                 dim_space=2,
                 task='train',
                 ):
        super().__init__(data_path=data_path, max_num_points=max_num_points, nPointCloud_geoRep=nPointCloud_geoRep,
                         use_fields=use_fields, dtype=dtype, checkpoint_dir=checkpoint_dir, dim_space=dim_space, task=task)
    def sample_pointCloud_geoRep(self):
        points = np.zeros((self.nPointCloud_geoRep, 3))
        from pyDOE import lhs
        # sample points at the airfoil region [-0.1,1.1]x[-0.25,0.25]
        points[:,:2] = lhs(2, samples=self.nPointCloud_geoRep)*np.array([1.2,0.5])[None,:] + np.array([-0.1,-0.25])[None,:]
        return points    
    