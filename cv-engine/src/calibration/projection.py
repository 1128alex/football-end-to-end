"""Map image pixels to pitch-plane coordinates."""

from __future__ import annotations

import numpy as np

from src.camera import unproject_image_point


def image_to_pitch(
    homography: np.ndarray,
    foot_u: float,
    foot_v: float,
) -> tuple[float, float]:
    """
    Convert an image foot position to pitch coordinates in meters.
    Assumes the point lies on the ground plane (Z=0).
    """
    pt = unproject_image_point(
        homography, np.array([foot_u, foot_v, 1.0], dtype=np.float64)
    )
    return float(pt[0]), float(pt[1])


def pitch_to_image(
    homography: np.ndarray,
    pitch_x: float,
    pitch_y: float,
) -> tuple[float, float] | None:
    """Convert pitch-plane coordinates (meters) to image pixel coordinates."""
    pt = homography @ np.array([pitch_x, pitch_y, 1.0], dtype=np.float64)
    if abs(pt[2]) < 1e-12 or not np.isfinite(pt).all():
        return None
    return float(pt[0] / pt[2]), float(pt[1] / pt[2])
