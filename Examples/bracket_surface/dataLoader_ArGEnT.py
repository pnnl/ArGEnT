import os, sys
import numpy as np
from ArGEnT.dataLoader import Data as Data_parent
import h5py
import logging
logger = logging.getLogger(__name__)
_points={"set":None}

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
        self.sdf_stored = {}
        self.only_near_surface_points = only_near_surface_points
        with h5py.File(data_path, "r") as hf:
            cases_grp = hf["cases"]
            xyzd_mean = cases_grp.attrs['xyzd_mean']
            xyzd_std = cases_grp.attrs['xyzd_std']            
            self.points_sdf= cases_grp["points_geo"][:]  
            self.is_nearBC = np.zeros_like(self.points_sdf[:,0], dtype=bool)
            for case_grp in cases_grp.keys():
                dst = cases_grp[case_grp]
                if not isinstance(dst, h5py.Group): continue
                sdf_norm = dst["sdf"][:].flatten()
                sdf = sdf_norm*xyzd_std[3] + xyzd_mean[3]
                self.is_nearBC |= ( np.abs(sdf) < 1)
            if not self.only_near_surface_points:
                self.is_nearBC = np.ones_like(self.is_nearBC, dtype=bool) 
            for case_grp in cases_grp.keys():             
                dst = cases_grp[case_grp]
                if not isinstance(dst, h5py.Group): continue
                caseID = dst.attrs['caseID']
                self.sdf_stored[caseID] = dst["sdf"][:].flatten()   
                  
        super().__init__(data_path=data_path, max_num_points=max_num_points, nPointCloud_geoRep=nPointCloud_geoRep,
                         use_fields=use_fields, dtype=dtype, checkpoint_dir=checkpoint_dir, dim_space=dim_space, task=task)  

    def prepare_data(self):
        case_no = -1
        with h5py.File(self.data_path, "r") as hf:
            cases_grp = hf["cases"]
            xyzd_mean = cases_grp.attrs['xyzd_mean']
            xyzd_std = cases_grp.attrs['xyzd_std']
            for case_grp in cases_grp.keys():
                dst = cases_grp[case_grp]
                print(case_grp)
                if not isinstance(dst, h5py.Group): continue
                caseID = dst.attrs['caseID']
                if caseID not in self.caseIDs_chosen: continue
                x_query = dst['xyzd'][:] # x,y, sdf
                sdf = x_query[:,3]*xyzd_std[3] + xyzd_mean[3]
                is_BC = np.abs(sdf) < 0.1
                x_query = x_query[is_BC,:] # only learn surface solution.
                logger.info(f'Case {caseID}: total points, surface points, ratio: {dst["xyzd"].shape[0]}, {x_query.shape[0]}, {x_query.shape[0]/dst["xyzd"].shape[0]:.2%}. sdf min, max: {sdf[is_BC].min():.2f}, {sdf[is_BC].max():.2f}')
                
                target  = dst['field'][:][:, self.id_fields]           
                target = target[is_BC,:] # only learn surface solution.     
                OPParas= dst.attrs['OPParas'].reshape(1,-1)              
                GeoParas = dst.attrs['GeoParas'].reshape(1,-1)                        
                if _points['set'] is None:
                    n_nearBC_points = self.points_sdf[self.is_nearBC].shape[0]
                    self.idx_points_sdf = np.random.choice(n_nearBC_points, self.nPointCloud_geoRep, replace=False if self.nPointCloud_geoRep<=n_nearBC_points else True)
                    self.idx_points_sdf = np.arange(self.points_sdf.shape[0])[self.is_nearBC][self.idx_points_sdf] # global idx of points chosen for geometry representation
                    points_chosen  = self.points_sdf[self.idx_points_sdf,:]
                    _points['set'] = np.zeros((self.nPointCloud_geoRep, 4))
                    _points['set'][:,:3] = points_chosen
                    _points['idx'] = self.idx_points_sdf
                    if self.checkpoint_dir is not None:
                        points_h5File = os.path.join(self.checkpoint_dir, 'GeometryPoints.h5')
                        with h5py.File(points_h5File, 'w') as f:
                            f.create_dataset("points", data=_points['set'])     
                            f.create_dataset("idx_points_sdf", data=self.idx_points_sdf)                       
                x_geo = _points['set'].copy()
                idx_points_sdf = _points['idx']
                x_geo[:,3] = self.sdf_stored[caseID][idx_points_sdf]

                max_points = int(self.max_num_points)
                num_points = target.shape[0]
                if num_points > max_points:
                    logger.warning(f'Warning: the number of points {num_points} is larger than max_num_points {max_points}')
                    ind=np.random.permutation(num_points)[:max_points]
                    x_query, target = x_query[ind], target[ind]
                    num_points = max_points
                pad_query = np.zeros((max_points, 1), dtype=bool)
                pad_query[:num_points] = True

                pad_size = max_points - num_points
                pad_x_query = np.zeros((pad_size, x_query.shape[1]), dtype=x_query.dtype)
                pad_target = np.zeros((pad_size, target.shape[1]), dtype=target.dtype)

                x_query = np.concatenate((x_query, pad_x_query), axis=0)
                target = np.concatenate((target, pad_target), axis=0)
                case_no +=1                
                
                self.cache[case_no] = (
                    x_query.astype(self.dtype, copy=False),
                    x_geo.astype(self.dtype, copy=False),
                    OPParas.astype(self.dtype, copy=False),
                    GeoParas.astype(self.dtype, copy=False),
                    target.astype(self.dtype, copy=False),
                    pad_query,
                )   
        logger.info(f'Prepared {len(self.cache)} cases for task {self.task} from dataset {self.data_path} ')                