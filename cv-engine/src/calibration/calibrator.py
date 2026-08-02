"""Per-frame pitch calibration for video pipelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.calibration.field_mask import (
    estimate_homography_from_grass,
    validate_homography,
)
from src.calibration.homography import homography_from_extremities
from src.detect_extremities import (
    SegmentationNetwork,
    generate_class_synthesis,
    get_line_extremities,
)
from src.soccerpitch import SoccerPitch

CV_ENGINE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RESOURCES_DIR = CV_ENGINE_ROOT / "resources"

# Tuned to match calibrate_image.py (less aggressive synthesis).
DEFAULT_DISK_RADIUS = 4
DEFAULT_JOIN_MAXDIST = 60


class PitchCalibrator:
    """
    Loads the segmentation model once and estimates homography per frame.

    Default path is **line-based** H (SoccerPitch line classes → image lines).
    Grass-mask H is optional and usually wrong for partial-pitch broadcast views,
    because it maps the visible grass quad onto the full 105×68m rectangle.

    Usage:
        calibrator = PitchCalibrator()
        H = calibrator.estimate_homography(frame)
    """

    def __init__(
        self,
        resources_dir: Path | str | None = None,
        verbose: bool = False,
        use_grass: bool = False,
        disk_radius: int = DEFAULT_DISK_RADIUS,
        join_maxdist: int = DEFAULT_JOIN_MAXDIST,
    ):
        resources_dir = Path(resources_dir or DEFAULT_RESOURCES_DIR)
        num_classes = len(SoccerPitch.lines_classes) + 1

        self.field = SoccerPitch()
        self.verbose = verbose
        self.use_grass = use_grass
        self.disk_radius = disk_radius
        self.join_maxdist = join_maxdist
        self.last_homography: np.ndarray | None = None
        self.last_method: str | None = None
        self._accumulated_extremities: dict = {}

        self._net = SegmentationNetwork(
            str(resources_dir / "soccer_pitch_segmentation.pth"),
            str(resources_dir / "mean.npy"),
            str(resources_dir / "std.npy"),
            num_classes=num_classes,
        )

    def detect_extremities(self, frame: np.ndarray) -> dict:
        """
        Return normalized extremities in [0, 1] relative to the *model*
        output grid. Callers that estimate H for the original frame must
        denormalize with the original width/height (see estimate_homography).
        """
        semlines = self._net.analyse_image(frame, verbose=self.verbose)
        skeletons = generate_class_synthesis(semlines, self.disk_radius)
        return get_line_extremities(
            skeletons,
            self.join_maxdist,
            self._net.width,
            self._net.height,
        )

    def estimate_homography(self, frame: np.ndarray) -> np.ndarray | None:
        """
        Estimate H for one frame (pitch meters → image pixels).

        Prefers line-based calibration. Optionally tries grass first when
        ``use_grass=True`` (not recommended for zoomed/partial pitch).
        Reuses the last successful H when estimation fails.
        """
        h, w = frame.shape[:2]

        if self.use_grass:
            grass_homography = estimate_homography_from_grass(frame)
            if grass_homography is not None:
                self.last_homography = grass_homography
                self.last_method = "grass"
                return grass_homography

        extremities = self.detect_extremities(frame)
        self._accumulated_extremities.update(extremities)

        success, homography, _ = homography_from_extremities(
            self._accumulated_extremities, self.field, w, h
        )
        if success and homography is not None and validate_homography(homography, w, h):
            #     self.last_homography = homography
            #     self.last_method = "lines"
            #     return self.last_homography

            # return self.last_homography
            return homography

        return None

    def reset(self) -> None:
        """Clear cached homography (e.g. on camera cut)."""
        self.last_homography = None
        self.last_method = None
        self._accumulated_extremities = {}
