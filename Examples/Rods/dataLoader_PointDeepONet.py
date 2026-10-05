import os
import sys
from matplotlib.pylab import cond
import numpy as np
from ArGEnT.dataLoader import Data as Data_parent
import logging
logger = logging.getLogger(__name__)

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
                         use_fields=use_fields, dtype=dtype, checkpoint_dir=checkpoint_dir, task=task)
        self.dim_space = dim_space
    def TBD_pre(self):
        if not 'train' in self.task.lower(): return # only prepare min max for normalization in training, for test/val we will directly use the min max from saved npz file to avoid data leakage
        
        nRods = int(os.path.basename(self.data_path).split('_')[0][:1]) # extract number of rods from file name
        # define min max for normalization, mainly for SIREN model in PointDeepONet
        self.x_query_min = np.array([np.inf]*3)
        self.x_query_max = np.array([-np.inf]*3)
        self.x_geo_min = np.array([np.inf]*2)
        self.x_geo_max = np.array([-np.inf]*2)
        self.OPParas_min = np.array([np.inf]*101)
        self.OPParas_max = np.array([-np.inf]*101)
        self.GeoParas_min = np.array([np.inf]*nRods*2) 
        self.GeoParas_max = np.array([-np.inf]*nRods*2)
    def TBD_post(self):
        norm_params_file = os.path.join(self.checkpoint_dir, 'data_minmax_norm.npz')
        assert os.path.exists(norm_params_file) or 'train' in self.task.lower(), f'Min-max normalization parameters file {norm_params_file} not found for task {self.task}. Please run training first to generate the min-max parameters file.'
        
        if 'train' in self.task.lower():
            norm_params = {
                'x_query_min': self.x_query_min,
                'x_query_max': self.x_query_max,
                'x_geo_min': self.x_geo_min,
                'x_geo_max': self.x_geo_max,
                'OPParas_min': self.OPParas_min,
                'OPParas_max': self.OPParas_max,
                'GeoParas_min': self.GeoParas_min,
                'GeoParas_max': self.GeoParas_max,
            }
            np.savez(norm_params_file, **norm_params)        
        if not 'train' in self.task.lower(): 
                # for test/val we will directly use the min max from saved npz file to avoid data leakage                
                norm_params = np.load(norm_params_file)
                self.x_query_min = norm_params['x_query_min']
                self.x_query_max = norm_params['x_query_max']
                self.x_geo_min = norm_params['x_geo_min']
                self.x_geo_max = norm_params['x_geo_max']
                self.OPParas_min = norm_params['OPParas_min']
                self.OPParas_max = norm_params['OPParas_max']
                self.GeoParas_min = norm_params['GeoParas_min']
                self.GeoParas_max = norm_params['GeoParas_max']        
        
        for case_no in self.cache:
            x_query, x_geo, OPParas, GeoParas, target, pad_query = self.cache[case_no]
            # update cache with updated x_geo
            eps = 1e-12
            x_query_norm = 2 * (x_query - self.x_query_min) / (self.x_query_max - self.x_query_min + eps) - 1
            x_geo_norm = 2 * (x_geo - self.x_geo_min) / (self.x_geo_max - self.x_geo_min + eps) - 1
            OPParas_norm = 2 * (OPParas - self.OPParas_min) / (self.OPParas_max - self.OPParas_min + eps) - 1
            GeoParas_norm = 2 * (GeoParas - self.GeoParas_min) / (self.GeoParas_max - self.GeoParas_min + eps) - 1
            self.cache[case_no] = (x_query_norm, x_geo_norm, OPParas_norm, GeoParas_norm, target, pad_query)
        logger.info(f'Prepared {len(self.cache)} cases for task {self.task} from dataset {self.data_path} ')
        
                
    def _build_case_arrays(self, dst):
        x_query = dst['xyd'][:] if self.dim_space == 2 else dst['xyzd'][:]
        target  = dst['field'][:][:, self.id_fields]
        OPParas = dst.attrs['OPParas'].reshape(1, -1)
        GeoParas = dst.attrs['GeoParas'].reshape(1, -1)

        x_geo = np.zeros((self.nPointCloud_geoRep, self.dim_space), ) 
        nPoints = x_query.shape[0]
        idx = np.random.choice(nPoints, self.nPointCloud_geoRep, replace=False if self.nPointCloud_geoRep<=nPoints else True)
        x_geo[:,:self.dim_space] = x_query[idx,:self.dim_space] # use query points as point cloud for geometry in PointDeepONet

        if 'train' in self.task.lower(): # only update min max for normalization in training, for test/val we will directly use the min max from saved npz file to avoid data leakage
            self.x_query_min = np.minimum(self.x_query_min, x_query.min(axis=0))
            self.x_query_max = np.maximum(self.x_query_max, x_query.max(axis=0))
            self.x_geo_min = np.minimum(self.x_geo_min, x_geo.min(axis=0))
            self.x_geo_max = np.maximum(self.x_geo_max, x_geo.max(axis=0))
            self.OPParas_min = np.minimum(self.OPParas_min, OPParas.min(axis=0))
            self.OPParas_max = np.maximum(self.OPParas_max, OPParas.max(axis=0))
            self.GeoParas_min = np.minimum(self.GeoParas_min, GeoParas.min(axis=0))
            self.GeoParas_max = np.maximum(self.GeoParas_max, GeoParas.max(axis=0))
        
        return x_query, x_geo, OPParas, GeoParas, target    


    def getitem(self, idx, batchsize_point=None):
        x_query, x_geo, OPParas, GeoParas, target, pad_query, idx_points = self.sample_points(idx, batchsize_point=batchsize_point)
        inputs ={'trunk': x_query,
                 'geom': x_geo[...,:self.dim_space], # only use spatial coordinates for the point cloud in PointDeepONet
                 'cond': OPParas.squeeze(0), 
                 'pad_query': pad_query,                
                }
        extra  = (idx, idx_points)
        return inputs, target, extra    