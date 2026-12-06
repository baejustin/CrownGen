

import numpy as np
import trimesh
import os
from scipy.spatial import ConvexHull, QhullError

def bounding_cylinder_z_axis(points_3d):
    """
    Find the minimum enclosing Z-aligned cylinder.

    Returns:
        cx, cy, cz : Cylinder center
        h          : Cylinder height
        r          : Cylinder radius
    """

    if len(points_3d) == 0:
        raise ValueError("Mesh has no vertices.")

    if not np.isfinite(points_3d).all():
        raise ValueError("Mesh contains non-finite vertices.")

    # 1. Minimum height along Z
    z_min = points_3d[:, 2].min()
    z_max = points_3d[:, 2].max()

    cz = 0.5 * z_min + 0.5 * z_max
    h = z_max - z_min

    # 2. Project vertices onto XY plane
    xy = points_3d[:, :2]

    # Shift coordinates for numerical stability
    offset = 0.5 * xy.min(axis=0) + 0.5 * xy.max(axis=0)
    points = xy - offset

    # 3. Retain only convex hull vertices
    if len(points) >= 3:
        try:
            hull = ConvexHull(points)
            points = points[hull.vertices]
        except QhullError:
            pass  # Handle collinear or degenerate geometry

    # 4. Randomized incremental minimum enclosing circle
    rng = np.random.default_rng(0)
    points = points[rng.permutation(len(points))]

    cx = cy = r2 = 0.0
    tol = 1.0 + 1e-12

    for i, (px, py) in enumerate(points):
        if i == 0 or (px - cx)**2 + (py - cy)**2 > r2 * tol:
            cx, cy, r2 = px, py, 0.0

            for j in range(i):
                qx, qy = points[j]

                if (qx - cx)**2 + (qy - cy)**2 > r2 * tol:
                    # Circle with diameter P-Q
                    cx = (px + qx) / 2
                    cy = (py + qy) / 2
                    r2 = (px - cx)**2 + (py - cy)**2

                    for k in range(j):
                        tx, ty = points[k]

                        if (tx - cx)**2 + (ty - cy)**2 > r2 * tol:
                            # Circle through P, Q, T
                            ax, ay = qx - px, qy - py
                            bx, by = tx - px, ty - py

                            aa = ax * ax + ay * ay
                            bb = bx * bx + by * by
                            cross = ax * by - ay * bx

                            if abs(cross) > 1e-14 * (aa + bb):
                                cx = px + (aa * by - bb * ay) / (2 * cross)
                                cy = py + (bb * ax - aa * bx) / (2 * cross)
                            else:
                                # Collinear: use the farthest pair
                                cc = (qx - tx)**2 + (qy - ty)**2

                                if aa >= bb and aa >= cc:
                                    a, b = (px, py), (qx, qy)
                                elif bb >= cc:
                                    a, b = (px, py), (tx, ty)
                                else:
                                    a, b = (qx, qy), (tx, ty)

                                cx = (a[0] + b[0]) / 2
                                cy = (a[1] + b[1]) / 2

                            r2 = max(
                                (px - cx)**2 + (py - cy)**2,
                                (qx - cx)**2 + (qy - cy)**2,
                                (tx - cx)**2 + (ty - cy)**2,
                            )

    # Restore original coordinates
    cx += offset[0]
    cy += offset[1]

    # Ensure all original vertices are enclosed
    r = np.sqrt(np.max(np.sum((xy - [cx, cy])**2, axis=1)))

    return float(cx), float(cy), float(cz), float(h), float(r)


def unnormalize_bound(pred_bound_arr, shift, scale):
    pred_bound_center = (pred_bound_arr[:3]*scale) + shift
    pred_bound_size = pred_bound_arr[3:]*scale

    return np.concatenate([pred_bound_center, pred_bound_size],1).astype(float)

def create_cylinder_trimesh(cx, cy, cz, h, r):
    """
    Create a trimesh cylinder aligned with the z-axis such that:
      - The cylinder center in xy is (cx, cy).
      - The radius is r.
      - The bottom is at zmin and the top is at zmax.
    """
    # Create a cylinder of given radius and height centered at origin
    cylinder_mesh = trimesh.primitives.Cylinder(
        radius=r,
        height=h,
        sections=32  # number of radial segments, adjust as needed
    )

    transform = np.eye(4)
    transform[0, 3] = cx
    transform[1, 3] = cy
    transform[2, 3] = cz
    
    # Apply the transformation
    cylinder_mesh.apply_transform(transform)
    
    return cylinder_mesh


def export_dentition(id, dir, points, shift, scale, combine_teeth=False):

    # points: (nT, 3, P)
    
    os.makedirs(dir, exist_ok=True)
    points = points.transpose(0,2,1)
    points = points * scale + shift  

    if combine_teeth or points.shape[0] == 1:
        points = points.reshape(-1,3)
        save_path = os.path.join(dir, '{}.npy'.format(id))
        np.save(save_path, points)
        trimesh.PointCloud(points).export(save_path.replace('.npy', '.ply'))
    else:
        for i in range(points.shape[0]):
            points_tooth = points[i].reshape(-1,3)
            save_path = os.path.join(dir, '{}_{}.npy'.format(id, i))
            np.save(save_path, points_tooth)
            trimesh.PointCloud(points_tooth).export(save_path.replace('.npy', '.ply'))
