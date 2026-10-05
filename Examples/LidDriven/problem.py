import numpy as np
# geometry parameters
L=1
vars=["delta_left", "delta_right", "D", "Re"]
lb=[0, 0, 0.5*L, 100 ]
ub=[L, L, 2.0*L, 200]
# coord range [-0.6,0.6]x[-2.1,0.1]

def sample_pointCloud_geoRep(self):
    points = np.zeros((self.nPointCloud_geoRep, 3))
    from pyDOE import lhs
    points[:,:2] = lhs(2, self.nPointCloud_geoRep)*np.array([1.2,-2.2])[None,:]+np.array([-0.6, 0.1])[None,:]
    return points