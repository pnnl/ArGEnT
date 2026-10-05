"""AirFRANS-style ArGEnT loader for the LaminarAirfoil dataset."""

from __future__ import annotations

import numpy as np

from ArGEnT.dataLoader import Data as DataParent


class Data(DataParent):
    """LaminarAirfoil adapter using the shared ArGEnT HDF5 loader.

    The generated dataset must provide:
      cases/case */xyd
      cases/case */field
      cases/case */boundaryPoints
      cases/case *.attrs[OPParas, GeoParas, caseID]

    The companion manifest is expected at:
      solutions_manifest.json
    """

    GEOMETRY_DOMAIN_LB = np.array([-0.1, -0.1], dtype=np.float32)
    GEOMETRY_DOMAIN_UB = np.array([1.1, 0.2], dtype=np.float32)
    #GEOMETRY_DOMAIN_LB = np.array([-1, -1], dtype=np.float32)
    #GEOMETRY_DOMAIN_UB = np.array([6, 1], dtype=np.float32)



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

        if dim_space != 2:
            raise ValueError("LaminarAirfoil is a two-dimensional dataset.")

        super().__init__(
            data_path=data_path,
            max_num_points=max_num_points,
            nPointCloud_geoRep=nPointCloud_geoRep,
            use_fields=use_fields,
            dtype=dtype,
            checkpoint_dir=checkpoint_dir,
            dim_space=dim_space,
            task=task,
        )

    def sample_pointCloud_geoRep(self):
        """Sample geometry points over the LaminarAirfoil computational domain.

        The shared loader appends the signed-distance channel to these points,
        producing geometry keys/values with shape (nPointCloud_geoRep, 3).
        """
        points = np.zeros(
            (self.nPointCloud_geoRep, self.dim_space + 1),
            dtype=self.dtype,
        )
        from pyDOE import lhs
        points[:, : self.dim_space] = lhs(2, samples=self.nPointCloud_geoRep)*(self.GEOMETRY_DOMAIN_UB-self.GEOMETRY_DOMAIN_LB)[None,:] + self.GEOMETRY_DOMAIN_LB[None,:]
        return points
