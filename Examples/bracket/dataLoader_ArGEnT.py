import os, sys
import numpy as np
from ArGEnT.dataLoader import Data as Data_parent
import h5py
import logging
logger = logging.getLogger(__name__)
# Geometry point cloud cache: keyed by checkpoint_dir (or "__random__" when no dir is set).
_points = {}   # checkpoint_dir_key → {"set": np.ndarray, "idx": np.ndarray}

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
        self.sdf_stored = {}
        with h5py.File(data_path, "r") as hf:
            cases_grp = hf["cases"]
            self.points_sdf= cases_grp["points_geo"][:]  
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
            for case_grp in cases_grp.keys():
                dst = cases_grp[case_grp]
                print(case_grp)
                if not isinstance(dst, h5py.Group): continue
                caseID = dst.attrs['caseID']
                if caseID not in self.caseIDs_chosen: continue
                x_query = dst['xyzd'][:] # x,y, sdf
                target  = dst['field'][:][:, self.id_fields]                
                OPParas= dst.attrs['OPParas'].reshape(1,-1)              
                GeoParas = dst.attrs['GeoParas'].reshape(1,-1)                        
                _cache_key = self.checkpoint_dir if self.checkpoint_dir is not None else "__random__"
                if _cache_key not in _points:
                    # Try to load saved geometry points first (ensures consistency with training)
                    loaded = False
                    if self.checkpoint_dir is not None:
                        points_h5File = os.path.join(self.checkpoint_dir, 'GeometryPoints.h5')
                        if os.path.exists(points_h5File):
                            with h5py.File(points_h5File, 'r') as f:
                                pts = f['points'][:]
                                idx = f['idx_points_sdf'][:].astype(int)
                            _points[_cache_key] = {'set': pts, 'idx': idx}
                            self.idx_points_sdf = idx
                            loaded = True
                            logger.info(f'Loaded geometry points from {points_h5File}')
                    if not loaded:
                        self.idx_points_sdf = np.random.choice(
                            self.points_sdf.shape[0], self.nPointCloud_geoRep,
                            replace=False if self.nPointCloud_geoRep <= self.points_sdf.shape[0] else True
                        )
                        points_chosen = self.points_sdf[self.idx_points_sdf, :]
                        pts = np.zeros((self.nPointCloud_geoRep, 4))
                        pts[:, :3] = points_chosen
                        _points[_cache_key] = {'set': pts, 'idx': self.idx_points_sdf}
                        if self.checkpoint_dir is not None:
                            with h5py.File(points_h5File, 'w') as f:
                                f.create_dataset("points", data=pts)
                                f.create_dataset("idx_points_sdf", data=self.idx_points_sdf)
                            logger.info(f'Saved geometry points to {points_h5File}')
                x_geo = _points[_cache_key]['set'].copy()
                idx_points_sdf = _points[_cache_key]['idx']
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