"""Camera parameter estimation from homography (SoccerNet baseline step 2)."""

from __future__ import annotations

import numpy as np

from src.camera import Camera
from src.calibration.homography import homography_from_extremities
from src.soccerpitch import SoccerPitch


def camera_params_from_extremities(
    extremities: dict,
    field: SoccerPitch,
    width: int,
    height: int,
) -> dict | None:
    """
    Estimate refined camera parameters from line extremities.
    Returns a JSON-serializable dict or None on failure.
    """
    success, homography, potential_3d_2d_matches = homography_from_extremities(
        extremities, field, width, height
    )
    if not success or homography is None:
        return None

    cam = Camera(width, height)
    try:
        success = cam.from_homography(homography)
    except np.linalg.LinAlgError:
        return None

    if not success:
        return None

    point_matches = []
    for k, potential_matches in potential_3d_2d_matches.items():
        p3d = field.point_dict[k]
        projected = cam.project_point(p3d)
        if not (0 < projected[0] < width and 0 < projected[1] < height):
            continue

        dist = np.array(
            [
                np.sqrt(
                    (projected[0] - m[0]) ** 2 + (projected[1] - m[1]) ** 2
                )
                for m in potential_matches
            ]
        )
        selected = int(np.argmin(dist))
        if dist[selected] < 100:
            point_matches.append((p3d, potential_matches[selected][:2]))

    if len(point_matches) > 3:
        cam.refine_camera(point_matches)

    return cam.to_json_parameters()
