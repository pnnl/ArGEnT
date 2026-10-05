"""PointDeepONet data loader for LaminarAirfoil."""

from __future__ import annotations

import logging
import os

import numpy as np

from ArGEnT.dataLoader import Data as DataParent

logger = logging.getLogger(__name__)


class Data(DataParent):
    """PointDeepONet adapter for the AirFRANS-style LaminarAirfoil data."""

    def __init__(
        self,
        data_path=None,
        max_num_points=None,
        nPointCloud_geoRep=2000,
        use_fields=None,
        dtype=np.float32,
        checkpoint_dir=None,
        dim_space=2,
        task="train",
    ):
        if use_fields is None:
            use_fields = []
        super().__init__(
            data_path=data_path,
            max_num_points=max_num_points,
            nPointCloud_geoRep=nPointCloud_geoRep,
            use_fields=use_fields,
            dtype=dtype,
            checkpoint_dir=checkpoint_dir,
            task=task,
            dim_space=dim_space,
        )

    def TBD_pre(self):
        if "train" not in self.task.lower():
            return

        self.x_query_min = np.full(3, np.inf, dtype=self.dtype)
        self.x_query_max = np.full(3, -np.inf, dtype=self.dtype)
        self.x_geo_min = np.full(2, np.inf, dtype=self.dtype)
        self.x_geo_max = np.full(2, -np.inf, dtype=self.dtype)
        self.OPParas_min = np.full(2, np.inf, dtype=self.dtype)
        self.OPParas_max = np.full(2, -np.inf, dtype=self.dtype)
        self.GeoParas_min = np.full(5, np.inf, dtype=self.dtype)
        self.GeoParas_max = np.full(5, -np.inf, dtype=self.dtype)

    def TBD_post(self):
        if self.checkpoint_dir is None:
            raise ValueError(
                "PointDeepONet requires checkpoint_dir for normalization statistics."
            )

        norm_params_file = os.path.join(
            self.checkpoint_dir, "data_minmax_norm.npz"
        )
        if "train" in self.task.lower():
            np.savez(
                norm_params_file,
                x_query_min=self.x_query_min,
                x_query_max=self.x_query_max,
                x_geo_min=self.x_geo_min,
                x_geo_max=self.x_geo_max,
                OPParas_min=self.OPParas_min,
                OPParas_max=self.OPParas_max,
                GeoParas_min=self.GeoParas_min,
                GeoParas_max=self.GeoParas_max,
            )
        else:
            if not os.path.exists(norm_params_file):
                raise FileNotFoundError(
                    f"Normalization file not found: {norm_params_file}"
                )
            norm_params = np.load(norm_params_file)
            self.x_query_min = norm_params["x_query_min"]
            self.x_query_max = norm_params["x_query_max"]
            self.x_geo_min = norm_params["x_geo_min"]
            self.x_geo_max = norm_params["x_geo_max"]
            self.OPParas_min = norm_params["OPParas_min"]
            self.OPParas_max = norm_params["OPParas_max"]
            self.GeoParas_min = norm_params["GeoParas_min"]
            self.GeoParas_max = norm_params["GeoParas_max"]

        eps = 1e-12
        for case_no in self.cache:
            x_query, x_geo, op_paras, geo_paras, target, pad_query = (
                self.cache[case_no]
            )
            x_query = (
                2
                * (x_query - self.x_query_min)
                / (self.x_query_max - self.x_query_min + eps)
                - 1
            )
            x_geo = (
                2
                * (x_geo - self.x_geo_min)
                / (self.x_geo_max - self.x_geo_min + eps)
                - 1
            )
            op_paras = (
                2
                * (op_paras - self.OPParas_min)
                / (self.OPParas_max - self.OPParas_min + eps)
                - 1
            )
            geo_paras = (
                2
                * (geo_paras - self.GeoParas_min)
                / (self.GeoParas_max - self.GeoParas_min + eps)
                - 1
            )
            self.cache[case_no] = (
                x_query,
                x_geo,
                op_paras,
                geo_paras,
                target,
                pad_query,
            )

        logger.info(
            "Prepared %d cases for task %s from dataset %s",
            len(self.cache),
            self.task,
            self.data_path,
        )

    def _build_case_arrays(self, dst):
        x_query = np.asarray(dst["xyd"][:], dtype=self.dtype)
        target = np.asarray(dst["field"][:][:, self.id_fields], dtype=self.dtype)
        op_paras = np.asarray(dst.attrs["OPParas"], dtype=self.dtype).reshape(1, -1)
        geo_paras = np.asarray(dst.attrs["GeoParas"], dtype=self.dtype).reshape(1, -1)

        x_geo = np.zeros(
            (self.nPointCloud_geoRep, self.dim_space), dtype=self.dtype
        )
        n_points = x_query.shape[0]
        indices = np.random.choice(
            n_points,
            self.nPointCloud_geoRep,
            replace=self.nPointCloud_geoRep > n_points,
        )
        x_geo[:, : self.dim_space] = x_query[indices, : self.dim_space]

        if "train" in self.task.lower():
            self.x_query_min = np.minimum(
                self.x_query_min, x_query.min(axis=0)
            )
            self.x_query_max = np.maximum(
                self.x_query_max, x_query.max(axis=0)
            )
            self.x_geo_min = np.minimum(self.x_geo_min, x_geo.min(axis=0))
            self.x_geo_max = np.maximum(self.x_geo_max, x_geo.max(axis=0))
            self.OPParas_min = np.minimum(
                self.OPParas_min, op_paras.min(axis=0)
            )
            self.OPParas_max = np.maximum(
                self.OPParas_max, op_paras.max(axis=0)
            )
            self.GeoParas_min = np.minimum(
                self.GeoParas_min, geo_paras.min(axis=0)
            )
            self.GeoParas_max = np.maximum(
                self.GeoParas_max, geo_paras.max(axis=0)
            )

        return x_query, x_geo, op_paras, geo_paras, target

    def getitem(self, idx, batchsize_point=None):
        x_query, x_geo, op_paras, _, target, pad_query, idx_points = (
            self.sample_points(idx, batchsize_point=batchsize_point)
        )
        inputs = {
            "trunk": x_query,
            "geom": x_geo[:, : self.dim_space],
            "cond": op_paras.squeeze(0),
            "pad_query": pad_query,
        }
        return inputs, target, (idx, idx_points)