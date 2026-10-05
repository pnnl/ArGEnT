# -*- coding: utf-8 -*-
#%%
import os,sys
sys.path.insert(0, '../sharedLibs')
import numpy as np
import h5py
from ArGEnT.sdf import signed_distance_to_polygon
import json
import logging
from typing import Optional
logger = logging.getLogger(__name__)

# Geometry point cloud cache: keyed by checkpoint_dir (or "__random__" when no dir is set).
# Using a per-checkpoint-dir key ensures that different Data instances with different
# checkpoint directories each get their own geometry point cloud, avoiding the bug where
# a second Data object silently reuses the first one's geometry points.
_points = {}   # checkpoint_dir_key → np.ndarray
class Data: # dataset for ArGEnT models
    def __init__(self,
                 data_path=None, # path to train data, a h5 file along with a manifest json file
                 max_num_points: Optional[int] = None, # maximum number of points per case (for padding/truncating)
                 nPointCloud_geoRep=2000, # number of points for geometry representation, used for cross attention
                 use_fields=[], # list of field names to be used as target variables
                 dtype=np.float32, # float data type
                 checkpoint_dir=None, # path to directory to save/load sampled geometry point cloud
                 dim_space=2, # spatial dimension (2D or 3D)
                 task='train', # task type defined in manifest json file
                 ):        
        assert data_path is not None
        self.data_path = data_path
        self.dtype = dtype
        self.nPointCloud_geoRep = nPointCloud_geoRep
        self.checkpoint_dir = checkpoint_dir
        self.task = task # task type defined in manifest json file
        self.dim_space = dim_space
        
        self.manifestFile = data_path.replace('.h5', '_manifest.json')
        with open(self.manifestFile, 'r') as f:
            self.manifest = json.load(f)
        self.caseIDs_chosen = self.manifest[task]
        
        max_num_points_analysis = self._analyze_dataset(data_path, self.caseIDs_chosen)
        
        if  not isinstance(use_fields, list):
            use_fields=[use_fields]
        self.id_fields=[]
        for var in use_fields:
            assert var in self.field_names
            self.id_fields.append(self.field_names.index(var))
        self.Nout= len(self.id_fields)
        
        self.max_num_points = max_num_points_analysis if max_num_points is None or max_num_points <= 0 else max_num_points

        self.TBD_pre() # to be overridden by user if necessary

        self.cache = {}
        self.prepare_data()
        
        self.TBD_post() # to be overridden by user if necessary
        
        
        self.input_dim = self.cache[0][0].shape[1]
        self.output_dim = self.Nout
        pass  
    
    def TBD_pre(self):
        pass
    def TBD_post(self):
        pass
    
    def __len__(self):
        return len(self.cache)
    
    # need to override by user
    def sample_pointCloud_geoRep(self):
        raise NotImplementedError('need to implement sample_pointCloud_geoRep method in child class')
    
    # need to override by user if necessary (only used for simply connected geometry)
    def get_sdf(self, points, geoParas=None, vertices=None, **kwargs):
        assert vertices is not None, "need to override get_sdf method for complex geometry"
        dis = signed_distance_to_polygon(points, vertices)
        return dis
    
    def _analyze_dataset(self, data_path, caseIDs_chosen):
        num_points = {}
        with h5py.File(data_path, "r") as hf:
            cases_grp = hf["cases"]
            self.field_names = [c.decode() for c in cases_grp.attrs["field_names"]]
            self.coord_names = [c.decode() for c in cases_grp.attrs["coord_names"]]
            self.GeoParas_names = [c.decode() for c in cases_grp.attrs["GeoParas_names"]]
            self.OPParas_names  = [c.decode() for c in cases_grp.attrs["OPParas_names"]]
            logger.info(f'Field names: {self.field_names}')
            logger.info(f'Coord names: {self.coord_names}')
            for caseName, dst in cases_grp.items():
                if not isinstance(dst, h5py.Group): continue
                caseID = dst.attrs['caseID']
                if caseID not in caseIDs_chosen: continue
                field = dst['field'][:]
                num_points[caseID] = field.shape[0]
        num_points =np.array(list(num_points.values()))
        
        max_num_points = int(np.percentile(num_points, 95))
        logger.info(f'Max num of points: {np.max(num_points)}')
        logger.info(f'95% num of points: {np.percentile(num_points, 95)}')
        logger.info(f'Min num of points: {np.min(num_points)}')
        logger.info(f'Mean num of points: {np.mean(num_points)}')
        logger.info(f'Median num of points: {np.median(num_points)}')                
        return max_num_points
    def prepare_data(self):
        with h5py.File(self.data_path, "r") as hf:
            cases_grp = hf["cases"]
            case_no = -1
            for case_name in cases_grp.keys():
                dst = cases_grp[case_name]
                if not isinstance(dst, h5py.Group): continue
                caseID = dst.attrs['caseID']
                if caseID not in self.caseIDs_chosen: continue
                x_query, x_geo, OPParas, GeoParas, target = self._build_case_arrays(dst)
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

    def _build_case_arrays(self, dst):
        x_query = dst['xyd'][:] if self.dim_space == 2 else dst['xyzd'][:]
        target  = dst['field'][:][:, self.id_fields]
        OPParas = dst.attrs['OPParas'].reshape(1, -1)
        GeoParas = dst.attrs['GeoParas'].reshape(1, -1)

        # Use checkpoint_dir as the cache key so different Data instances with different
        # checkpoint directories each maintain their own geometry point cloud.
        _cache_key = self.checkpoint_dir if self.checkpoint_dir is not None else "__random__"
        if _cache_key not in _points:
            # Try to load saved geometry points from a previous training run first.
            # This ensures evaluation uses the exact same geometry point cloud as training.
            loaded = False
            if self.checkpoint_dir is not None:
                points_h5File = os.path.join(self.checkpoint_dir, 'GeometryPoints.h5')
                if os.path.exists(points_h5File):
                    with h5py.File(points_h5File, 'r') as f:
                        _points[_cache_key] = f['points'][:]
                    loaded = True
                    logger.info(f'Loaded geometry points from {points_h5File}')
            if not loaded:
                # No saved file — generate a fresh random point cloud and save it.
                _points[_cache_key] = self.sample_pointCloud_geoRep()
                if self.checkpoint_dir is not None:
                    with h5py.File(points_h5File, 'w') as f:
                        f.create_dataset("points", data=_points[_cache_key])
                    logger.info(f'Saved geometry points to {points_h5File}')

        x_geo = _points[_cache_key].copy()
        vertices = dst['boundaryPoints'][:] if 'boundaryPoints' in dst else None
        x_geo[:, self.dim_space] = self.get_sdf(
            x_geo[:, :self.dim_space],
            vertices=vertices,
            geoParas={'names': self.GeoParas_names, 'values': GeoParas[0]}
        )
        return x_query, x_geo, OPParas, GeoParas, target


    def sample_points(self, idx, batchsize_point=None):
        if batchsize_point is None or batchsize_point <= 0:
            batchsize_point = self.max_num_points
        x_query, x_geo, OPParas, GeoParas, target, pad_query = self.cache[idx]
        max_points = int(self.max_num_points)
        x_query, x_geo, OPParas, GeoParas, target, pad_query = self.cache[idx]

        idx_points = np.arange(max_points)
        if batchsize_point is not None and batchsize_point > 0 and max_points > batchsize_point:
            nValid = int(np.sum(pad_query))
            if nValid >= batchsize_point:
                idx_points = np.random.choice(nValid, batchsize_point, replace=False)
                idx_points = np.arange(max_points)[pad_query[:, 0]][idx_points]
            else:
                idx_points = np.arange(max_points)[pad_query[:, 0]]
                idx_pad = np.random.choice(max_points - nValid, batchsize_point - nValid, replace=False)
                idx_pad = np.arange(max_points)[~pad_query[:, 0]][idx_pad]
                idx_points = np.concatenate((idx_points, idx_pad), axis=0)     
        return x_query[idx_points], x_geo, OPParas, GeoParas, target[idx_points], pad_query[idx_points], idx_points
    
    def getitem(self, idx, batchsize_point=None):
        x_query, x_geo, OPParas, GeoParas, target, pad_query, idx_points = self.sample_points(idx, batchsize_point=batchsize_point)
        inputs ={'x_query': x_query,
                 'x_kv': x_geo,
                 'OPParas': OPParas,
                 'pad_query': pad_query,
                 'GeoParas': GeoParas,
                }
        extra  = (idx, idx_points)
        return inputs, target, extra


class NumpyDataLoader:
    """
    Lightweight NumPy-only data loader.
    Input must be a `Data` instance.
    Yields batches in the same nested structure as dataset samples, stacked on batch dimension.
    """
    def __init__(self,
                 dataset, # dataset instance
                 batchsize_case=100, # number of cases per batch
                 batchsize_point=-1, # number of points per case (-1 for all points),
                 sampleMethod='random', # sampling method for points within each case, 'random' or 'sequential'
                 drop_last=False, # whether to drop the last incomplete batch
                 shuffle=True, # whether to shuffle the cases, only used when sampleMethod is 'sequential'
                 seed=None, # random seed for shuffling
                 ):
        self.dataset = dataset
        self.batchsize_case = int(batchsize_case)
        self.rng = np.random.default_rng(seed)
        self._n_case = len(self.dataset)
        self.batchsize_point = batchsize_point
        self.sampleMethod = sampleMethod
        self.drop_last = drop_last
        self.shuffle = shuffle
        assert sampleMethod.lower() in ['random', 'sequential'], "sampleMethod must be 'random' or 'sequential'"

    def __len__(self):
        n = self._n_case
        return int(np.ceil(n/self.batchsize_case)) if not self.drop_last else n//self.batchsize_case
    def __iter__(self):
        n = self._n_case
        replace = self.batchsize_case > n
        if self.sampleMethod.lower() == 'random':
            for _ in range(len(self)):
                batch_idx = self.rng.choice(n, size=self.batchsize_case, replace=replace)
                samples = [self.dataset.getitem(i, self.batchsize_point) for i in batch_idx]
                yield self._collate(samples)
        else:  # sequential
            indices = np.arange(n)
            if self.shuffle:
                indices = self.rng.permutation(n)
            for i in range(len(self)):
                batch_idx = indices[i*self.batchsize_case:(i+1)*self.batchsize_case]
                samples = [self.dataset.getitem(i, self.batchsize_point) for i in batch_idx]
                yield self._collate(samples)

    @staticmethod
    def _stack(items):
        if isinstance(items[0], np.ndarray):
            return np.stack(items, axis=0)
        if isinstance(items[0], (tuple, list)):
            return tuple(NumpyDataLoader._stack([it[k] for it in items]) for k in range(len(items[0])))
        elif isinstance(items[0], dict):
            return {k: NumpyDataLoader._stack([it[k] for it in items]) for k in items[0].keys()}
        elif items[0] is None:
            return None
        elif isinstance(items[0], (int, float, np.number)):
            return np.array(items)
        else:
            raise TypeError(f"Unsupported data type: {type(items[0])}")

    @staticmethod
    def _collate(samples):
        inputs = [s[0] for s in samples]
        targets = [s[1] for s in samples]
        extras = [s[2] for s in samples]
        return (
            NumpyDataLoader._stack(inputs),
            NumpyDataLoader._stack(targets),
            NumpyDataLoader._stack(extras),
        )

#%%
