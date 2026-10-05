import os, sys
import numpy as np
from ArGEnT.dataLoader import Data as Data_parent
from ArGEnT.sdf import signed_distance_to_polygon
import h5py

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
        with h5py.File(data_path, "r") as hf:
            cases_grp = hf["cases"]
            self.circle_R = cases_grp.attrs['circle_R']        
        super().__init__(data_path=data_path, max_num_points=max_num_points, nPointCloud_geoRep=nPointCloud_geoRep,
                         use_fields=use_fields, dtype=dtype, checkpoint_dir=checkpoint_dir, dim_space=dim_space, task=task)
    def sample_pointCloud_geoRep(self):
        points = np.zeros((self.nPointCloud_geoRep, 3))
        from pyDOE import lhs
        points[:,:2] = lhs(2, self.nPointCloud_geoRep)*np.array([1,1.2])[None,:]
        return points
    
    def get_sdf(self, points, geoParas=None, vertices=None, **kwargs):
        dis_wall = -signed_distance_to_polygon(points, vertices)
        centers = geoParas['values'].reshape(-1,2)
        dis_rod = np.min( np.linalg.norm( points[:,None,:]-centers[None,:,:], axis=2), axis=1 )[:,None]-self.circle_R
        dis = -np.hstack((dis_wall[:,None], dis_rod)).min(axis=1)
        return dis
    