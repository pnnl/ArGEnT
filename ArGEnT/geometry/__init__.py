# Adapted from DeepXDE geometry/sampling code (LGPL-2.1).
# Attribution and original license: ../../THIRD_PARTY_NOTICES.md
# Attribution notice added on 2026-10-02.

__all__ = [
    "CSGDifference",
    "CSGIntersection",
    "CSGUnion",
    "Cuboid",
    "Disk",
    "Geometry",
    "GeometryXTime",
    "Hypercube",
    "Hypersphere",
    "Interval",
    "PointSet",
    "Polygon",
    "Rectangle",
    "Sphere",
    "TimeDomain",
    "Triangle",
    "sample",
]

from .csg import CSGDifference, CSGIntersection, CSGUnion
from .geometry import Geometry
from .geometry_1d import Interval
from .geometry_2d import Disk, Polygon, Rectangle, Triangle
from .geometry_3d import Cuboid, Sphere
from .geometry_nd import Hypercube, Hypersphere
from .sampler import sample
from .timedomain import GeometryXTime, TimeDomain
