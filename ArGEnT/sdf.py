import numpy as np

from matplotlib.path import Path

def points_to_segment_distances(Ps, A, B):

    """

    Compute distances from multiple points to a single line segment AB.

    Parameters:

        Ps : (N, 2) array_like

            N points.

        A, B : (2,) array_like

            Endpoints of the segment.

    Returns:

        distances : (N,) ndarray

            Minimum distances from each point to segment AB.

    """

    Ps = np.asarray(Ps, dtype=float)

    A = np.asarray(A, dtype=float)

    B = np.asarray(B, dtype=float)

    AB = B - A

    AB_squared = np.dot(AB, AB)

    AP = Ps - A

    if AB_squared == 0:

        # Segment is a single point

        return np.linalg.norm(AP, axis=1)

    # Projection scalar t of point onto line AB

    t = (AP @ AB) / AB_squared

    t = np.clip(t, 0.0, 1.0)  # Clamp to segment

    # Closest point on segment to each Ps

    closest = A + np.outer(t, AB)

    distances = np.linalg.norm(Ps - closest, axis=1)

    return distances

def points_to_polygon_distance(Ps, polygon_vertices, force_closed=True):

    """

    Compute the minimum distance from each point to any edge of the polygon.

    Parameters:

        Ps : (N, 2) array_like

            N query points.

        polygon_vertices : (M, 2) array_like

            Vertices of the polygon.

    Returns:

        distances : (N,) ndarray

            Minimum distances to polygon boundary.

    """

    Ps = np.asarray(Ps, dtype=float)

    V = np.asarray(polygon_vertices, dtype=float)

    if not np.array_equal(V[0], V[-1]) and force_closed:

        V = np.vstack([V, V[0]])  # Ensure closed polygon

    distances = np.full(len(Ps), np.inf)

    for i in range(len(V) - 1):

        A = V[i]

        B = V[i + 1]

        d = points_to_segment_distances(Ps, A, B)

        distances = np.minimum(distances, d)

    return distances

def signed_distance_to_polygon(Ps, polygon_vertices):

    """

    Compute signed distances from points to a polygon boundary.

    Parameters:

        Ps : (N, 2) array_like

            N query points.

        polygon_vertices : (M, 2) array_like

            Polygon vertices in order.

    Returns:

        signed_distances : (N,) ndarray

            Negative if inside polygon, positive if outside, 0 if on edge.

    """

    Ps = np.asarray(Ps, dtype=float)

    polygon_vertices = np.asarray(polygon_vertices, dtype=float)

    # Step 1: Compute unsigned distances

    unsigned_distances = points_to_polygon_distance(Ps, polygon_vertices)

    # Step 2: Determine point-in-polygon

    polygon_path = Path(polygon_vertices)

    inside_flags = polygon_path.contains_points(Ps)

    # Step 3: Apply sign

    signed_distances = np.where(inside_flags, -unsigned_distances, unsigned_distances)

    return signed_distances
 