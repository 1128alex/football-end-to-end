"""Fallback pitch homography from visible grass region."""

from __future__ import annotations

import cv2
import numpy as np

from src.calibration.projection import image_to_pitch


def order_quad_points(points: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.array(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def validate_homography(
    homography: np.ndarray,
    width: int,
    height: int,
    min_inliers: int = 2,
) -> bool:
    """Reject homographies that project typical image points far off the pitch."""
    if homography is None or not np.isfinite(homography).all():
        return False
    if abs(homography[2, 2]) < 1e-12:
        return False

    probes = [
        (width // 2, int(height * 0.55)),
        (width // 3, int(height * 0.65)),
        (2 * width // 3, int(height * 0.65)),
        (width // 2, int(height * 0.75)),
    ]
    inliers = 0
    for u, v in probes:
        px, py = image_to_pitch(homography, u, v)
        if -55.0 <= px <= 55.0 and -36.0 <= py <= 36.0:
            inliers += 1
    return inliers >= min_inliers


def estimate_homography_from_grass(frame: np.ndarray) -> np.ndarray | None:
    """
    Estimate homography by fitting the largest grass blob to the full pitch rectangle.
    Maps pitch coordinates (meters) to image pixels.
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 30, 30), (90, 255, 255))

    kernel = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < width * height * 0.08:
        return None

    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps_scale in (0.01, 0.02, 0.05, 0.1):
        approx = cv2.approxPolyDP(hull, eps_scale * peri, True)
        if len(approx) == 4:
            quad = order_quad_points(approx.reshape(-1, 2))
            break
    if quad is None:
        return None

    pitch_corners = np.array(
        [
            [-52.5, -34.0],
            [52.5, -34.0],
            [52.5, 34.0],
            [-52.5, 34.0],
        ],
        dtype=np.float32,
    )
    homography, _ = cv2.findHomography(pitch_corners, quad, 0)
    if homography is None or not validate_homography(homography, width, height):
        return None
    return homography
