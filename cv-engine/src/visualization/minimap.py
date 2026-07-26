"""Top-down pitch minimap overlay."""

from __future__ import annotations

import cv2
import numpy as np

from src.soccerpitch import SoccerPitch

# Default pitch extents (meters), matching SoccerPitch / main.py convention.
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
HALF_L = PITCH_LENGTH / 2.0
HALF_W = PITCH_WIDTH / 2.0


def pitch_to_minimap(
    px: float,
    py: float,
    x0: int,
    y0: int,
    map_w: int,
    map_h: int,
) -> tuple[int, int]:
    """Map pitch meters (center origin) to minimap pixel coordinates."""
    u = int(x0 + (px + HALF_L) / PITCH_LENGTH * map_w)
    v = int(y0 + (py + HALF_W) / PITCH_WIDTH * map_h)
    return u, v


def _line(
    img: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    x0: int,
    y0: int,
    map_w: int,
    map_h: int,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
) -> None:
    a = pitch_to_minimap(p1[0], p1[1], x0, y0, map_w, map_h)
    b = pitch_to_minimap(p2[0], p2[1], x0, y0, map_w, map_h)
    cv2.line(img, a, b, color, thickness, lineType=cv2.LINE_AA)


def _polyline(
    img: np.ndarray,
    points: list[tuple[float, float]],
    x0: int,
    y0: int,
    map_w: int,
    map_h: int,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
    closed: bool = False,
) -> None:
    pts = np.array(
        [pitch_to_minimap(px, py, x0, y0, map_w, map_h) for px, py in points],
        dtype=np.int32,
    )
    cv2.polylines(img, [pts], closed, color, thickness, lineType=cv2.LINE_AA)


def draw_pitch_template(
    img: np.ndarray,
    x0: int,
    y0: int,
    map_w: int,
    map_h: int,
    color: tuple[int, int, int] = (220, 220, 220),
) -> None:
    """
    Draw a fixed FIFA-style pitch diagram in minimap coordinates.

    This is a template (not detected lines). Player dots are plotted on top
    using the same pitch meter → minimap mapping.
    """
    # Outer boundary
    _polyline(
        img,
        [
            (-HALF_L, -HALF_W),
            (HALF_L, -HALF_W),
            (HALF_L, HALF_W),
            (-HALF_L, HALF_W),
        ],
        x0,
        y0,
        map_w,
        map_h,
        color,
        1,
        closed=True,
    )

    # Halfway line
    _line(img, (0.0, -HALF_W), (0.0, HALF_W), x0, y0, map_w, map_h, color, 1)

    # Center circle + spot
    center = pitch_to_minimap(0.0, 0.0, x0, y0, map_w, map_h)
    rx = max(1, int(SoccerPitch.CENTER_CIRCLE_RADIUS / PITCH_LENGTH * map_w))
    ry = max(1, int(SoccerPitch.CENTER_CIRCLE_RADIUS / PITCH_WIDTH * map_h))
    cv2.ellipse(img, center, (rx, ry), 0, 0, 360, color, 1, lineType=cv2.LINE_AA)
    cv2.circle(img, center, 2, color, -1, lineType=cv2.LINE_AA)

    pa_l = SoccerPitch.PENALTY_AREA_LENGTH
    pa_w = SoccerPitch.PENALTY_AREA_WIDTH
    ga_l = SoccerPitch.GOAL_AREA_LENGTH
    ga_w = SoccerPitch.GOAL_AREA_WIDTH

    # Left / right penalty areas
    for sign in (-1.0, 1.0):
        x_goal = sign * HALF_L
        x_box = sign * (HALF_L - pa_l)
        _polyline(
            img,
            [
                (x_goal, -pa_w / 2),
                (x_box, -pa_w / 2),
                (x_box, pa_w / 2),
                (x_goal, pa_w / 2),
            ],
            x0,
            y0,
            map_w,
            map_h,
            color,
            1,
            closed=False,
        )
        x_ga = sign * (HALF_L - ga_l)
        _polyline(
            img,
            [
                (x_goal, -ga_w / 2),
                (x_ga, -ga_w / 2),
                (x_ga, ga_w / 2),
                (x_goal, ga_w / 2),
            ],
            x0,
            y0,
            map_w,
            map_h,
            color,
            1,
            closed=False,
        )
        # Penalty spot
        spot = pitch_to_minimap(
            sign * (HALF_L - SoccerPitch.GOAL_LINE_TO_PENALTY_MARK),
            0.0,
            x0,
            y0,
            map_w,
            map_h,
        )
        cv2.circle(img, spot, 1, color, -1, lineType=cv2.LINE_AA)


def draw_minimap(
    frame: np.ndarray,
    pitch_positions: dict,
    pitch_trails: dict | None = None,
    size: tuple[int, int] = (315, 204),
    margin: int = 10,
) -> np.ndarray:
    """
    Overlay a top-down pitch minimap (template + player dots) on ``frame``.

    ``pitch_positions`` / ``pitch_trails`` use pitch meters with origin at center.
    """
    map_w, map_h = size
    x0 = frame.shape[1] - map_w - margin
    y0 = margin
    overlay = frame.copy()

    cv2.rectangle(overlay, (x0, y0), (x0 + map_w, y0 + map_h), (20, 80, 20), -1)
    draw_pitch_template(overlay, x0, y0, map_w, map_h)

    # if pitch_trails:
    #     for points in pitch_trails.values():
    #         for px, py in points:
    #             u, v = pitch_to_minimap(px, py, x0, y0, map_w, map_h)
    #             if x0 <= u < x0 + map_w and y0 <= v < y0 + map_h:
    #                 cv2.circle(overlay, (u, v), 2, (0, 255, 0), -1)

    for px, py in pitch_positions.values():
        u, v = pitch_to_minimap(px, py, x0, y0, map_w, map_h)
        if x0 <= u < x0 + map_w and y0 <= v < y0 + map_h:
            cv2.circle(overlay, (u, v), 4, (0, 0, 255), -1)

    return cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
