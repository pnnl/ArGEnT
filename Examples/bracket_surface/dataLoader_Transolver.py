import os, sys
import numpy as np
from dataLoader_ArGEnT import Data as Data_parent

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
                    only_near_surface_points=False, # whether only use points near the surface (|sdf|<1) for training, which are more informative for learning surface solution.
                 ):
        super().__init__(data_path=data_path, max_num_points=max_num_points, nPointCloud_geoRep=nPointCloud_geoRep,
                         use_fields=use_fields, dtype=dtype, checkpoint_dir=checkpoint_dir, dim_space=dim_space, task=task, only_near_surface_points=only_near_surface_points)
    def sample_pointCloud_geoRep(self):
        # not used in Transolver
        points = np.zeros((self.nPointCloud_geoRep, 3))
        return points 

    def getitem(self, idx, batchsize_point=None):
        x_query, x_geo, OPParas, GeoParas, target, pad_query, idx_points = self.sample_points(idx, batchsize_point=batchsize_point)
        # x_query = np.concatenate((x_query, np.tile(OPParas, (x_query.shape[0], 1))), axis=-1)
        inputs ={'x_query': x_query, 
                 'OPParas': OPParas,
                 'pad_query': pad_query, 
                 'pos': x_query[...,:self.dim_space] ,              
                }
        extra  = (idx, idx_points)
        return inputs, target, extra       
    