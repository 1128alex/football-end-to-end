"""
Pitch calibration package.

Public API for line detection, homography estimation, and coordinate projection.
"""

from src.calibration.calibrator import PitchCalibrator, DEFAULT_RESOURCES_DIR
from src.calibration.camera_estimator import camera_params_from_extremities
from src.calibration.homography import (
    build_line_matches,
    estimate_homography_from_line_correspondences,
    homography_from_extremities,
    normalization_transform,
)
from src.calibration.projection import image_to_pitch, pitch_to_image

__all__ = [
    "PitchCalibrator",
    "DEFAULT_RESOURCES_DIR",
    "camera_params_from_extremities",
    "build_line_matches",
    "estimate_homography_from_line_correspondences",
    "homography_from_extremities",
    "normalization_transform",
    "image_to_pitch",
    "pitch_to_image",
]
