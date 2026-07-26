"""Homography estimation from pitch line correspondences."""

from __future__ import annotations

import numpy as np

from src.soccerpitch import SoccerPitch


def normalization_transform(points):
    """
    Similarity transform: center the point cloud at (0, 0) with avg distance sqrt(2).
    """
    center = np.mean(points, axis=0)

    d = 0.0
    nelems = 0
    for p in points:
        nelems += 1
        x = p[0] - center[0]
        y = p[1] - center[1]
        di = np.sqrt(x**2 + y**2)
        d += (di - d) / nelems

    s = 1.0 if d <= 0.0 else np.sqrt(2) / d
    t = np.zeros((3, 3))
    t[0, 0] = s
    t[0, 2] = -s * center[0]
    t[1, 1] = s
    t[1, 2] = -s * center[1]
    t[2, 2] = 1
    return t


def estimate_homography_from_line_correspondences(
    lines, t1=np.eye(3), t2=np.eye(3)
):
    """
    Estimate homography from pitch-line to image-line correspondences.
    Returns (success, homography).
    """
    homography = np.eye(3)
    a = np.zeros((len(lines) * 2, 9))

    for i, line_pair in enumerate(lines):
        src_line = np.transpose(np.linalg.inv(t1)) @ line_pair[0]
        target_line = np.transpose(np.linalg.inv(t2)) @ line_pair[1]
        u, v, w = src_line
        x, y, z = target_line

        a[2 * i, 0] = 0
        a[2 * i, 1] = x * w
        a[2 * i, 2] = -x * v
        a[2 * i, 3] = 0
        a[2 * i, 4] = y * w
        a[2 * i, 5] = -v * y
        a[2 * i, 6] = 0
        a[2 * i, 7] = z * w
        a[2 * i, 8] = -v * z

        a[2 * i + 1, 0] = x * w
        a[2 * i + 1, 1] = 0
        a[2 * i + 1, 2] = -x * u
        a[2 * i + 1, 3] = y * w
        a[2 * i + 1, 4] = 0
        a[2 * i + 1, 5] = -u * y
        a[2 * i + 1, 6] = z * w
        a[2 * i + 1, 7] = 0
        a[2 * i + 1, 8] = -u * z

    try:
        _, s, vh = np.linalg.svd(a)
    except np.linalg.LinAlgError:
        return False, homography

    v = np.eye(3)
    has_positive_singular_value = False
    for i in range(s.shape[0] - 1, -2, -1):
        v = np.reshape(vh[i], (3, 3))
        if s[i] > 0:
            has_positive_singular_value = True
            break

    if not has_positive_singular_value:
        return False, homography

    homography = np.reshape(v, (3, 3))
    homography = np.linalg.inv(t2) @ homography @ t1
    if abs(homography[2, 2]) < 1e-12 or not np.isfinite(homography).all():
        return False, np.eye(3)

    homography /= homography[2, 2]
    return True, homography


def build_line_matches(
    extremities: dict,
    field: SoccerPitch,
    width: int,
    height: int,
) -> tuple[list, dict, list]:
    """
    Parse normalized extremities into line correspondences.

    Returns (line_matches, potential_3d_2d_matches, src_pts).
    """
    line_matches = []
    potential_3d_2d_matches: dict = {}
    src_pts = []

    for k, v in extremities.items():
        if k == "Circle central" or "unknown" in k:
            continue
        if k not in field.line_extremities_keys:
            continue

        p1 = np.array([v[0]["x"] * width, v[0]["y"] * height, 1.0])
        p2 = np.array([v[1]["x"] * width, v[1]["y"] * height, 1.0])
        if np.linalg.norm(p1[:2] - p2[:2]) < 1.0:
            continue

        src_pts.extend([p1, p2])
        p3d1 = field.line_extremities_keys[k][0]
        p3d2 = field.line_extremities_keys[k][1]
        potential_3d_2d_matches.setdefault(p3d1, []).extend([p1, p2])
        potential_3d_2d_matches.setdefault(p3d2, []).extend([p1, p2])

        line = np.cross(p1, p2)
        if np.isnan(np.sum(line)) or np.isinf(np.sum(line)):
            continue

        line_pitch = field.get_2d_homogeneous_line(k)
        if line_pitch is not None:
            line_matches.append((line_pitch, line))

    return line_matches, potential_3d_2d_matches, src_pts


def homography_from_extremities(
    extremities: dict,
    field: SoccerPitch,
    width: int,
    height: int,
) -> tuple[bool, np.ndarray | None, dict]:
    """
    Estimate homography from extremities.

    Returns (success, H, potential_3d_2d_matches).
    H maps pitch-plane coordinates (meters) to image pixels.
    """
    line_matches, potential_3d_2d_matches, src_pts = build_line_matches(
        extremities, field, width, height
    )
    if len(line_matches) < 4:
        return False, None, potential_3d_2d_matches

    target_pts = [field.point_dict[k][:2] for k in potential_3d_2d_matches.keys()]
    t1 = normalization_transform(target_pts)
    t2 = normalization_transform(src_pts)
    success, homography = estimate_homography_from_line_correspondences(
        line_matches, t1, t2
    )
    if not success:
        return False, None, potential_3d_2d_matches

    return True, homography, potential_3d_2d_matches
