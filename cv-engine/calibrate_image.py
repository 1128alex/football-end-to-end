"""Single-image pitch calibration.

Standalone alternative to the SoccerNet batch CLI in ``src/detect_extremities.py``.
Takes one image path and produces, in the chosen output folder:

- ``{stem}.png``            : indexed mask on a black background, colored per line class
- ``extremities_{stem}.json``: detected line extremities in normalized coords
- ``H_{stem}.npy`` / ``H_{stem}.json`` : 3x3 homography mapping pitch meters to image pixels

Usage::

    python calibrate_image.py path/to/frame.jpg -o output
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.calibration.homography import homography_from_extremities
from src.detect_extremities import (
    SegmentationNetwork,
    generate_class_synthesis,
    get_line_extremities,
)
from src.soccerpitch import SoccerPitch


def _build_mask_palette() -> list[int]:
    palette = [0, 0, 0]
    for line_class in SoccerPitch.lines_classes:
        palette.extend(SoccerPitch.palette[line_class])
    return palette


def _save_mask_png(semlines: np.ndarray, path: Path) -> None:
    mask = Image.fromarray(semlines.astype(np.uint8)).convert("P")
    mask.putpalette(_build_mask_palette())
    mask.save(str(path))


def _save_extremities_json(extremities: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(extremities, f, indent=4)


def _save_homography(H: np.ndarray, out_dir: Path, stem: str) -> None:
    np.save(str(out_dir / f"H_{stem}.npy"), H)
    with (out_dir / f"H_{stem}.json").open("w", encoding="utf-8") as f:
        json.dump({"H": H.tolist()}, f, indent=4)


def calibrate_image(
    image_path: Path,
    output_dir: Path,
    resources_dir: Path,
    save_mask: bool = True,
    verbose: bool = False,
) -> np.ndarray | None:
    """
    Run the pitch-line calibration pipeline on a single image.

    Returns the 3x3 homography that maps pitch coordinates (meters) to image
    pixels, or ``None`` if fewer than four line correspondences were detected.
    """
    image = cv.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")

    height, width = image.shape[:2]
    stem = image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    num_classes = len(SoccerPitch.lines_classes) + 1
    net = SegmentationNetwork(
        str(resources_dir / "soccer_pitch_segmentation.pth"),
        str(resources_dir / "mean.npy"),
        str(resources_dir / "std.npy"),
        num_classes=num_classes,
    )

    semlines = net.analyse_image(image, verbose=verbose)
    if save_mask:
        _save_mask_png(semlines, output_dir / f"{stem}.png")

    # Skeleton points live in the model's output space (net.width x net.height),
    # so normalize by those dims. The subsequent homography call denormalizes
    # by the original image dims, giving H in real pixel coordinates.
    skeletons = generate_class_synthesis(semlines, 4)
    extremities = get_line_extremities(skeletons, 60, net.width, net.height)
    _save_extremities_json(extremities, output_dir / f"extremities_{stem}.json")

    field = SoccerPitch()
    success, H, _ = homography_from_extremities(extremities, field, width, height)
    if not success or H is None:
        print(
            f"H 추정 실패: {image_path.name} — 매칭된 라인이 4개 미만이거나 "
            "정합에 실패했습니다."
        )
        return None

    _save_homography(H, output_dir, stem)
    print(f"H 저장: {output_dir / f'H_{stem}.npy'}")
    return H


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect pitch lines in a single image and estimate the "
            "pitch-to-image homography H."
        )
    )
    parser.add_argument("image", type=Path, help="입력 이미지 파일 경로")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=BASE_DIR / "output",
        help="결과 파일을 저장할 폴더 (기본: cv-engine/output)",
    )
    parser.add_argument(
        "--resources",
        type=Path,
        default=BASE_DIR / "resources",
        help="가중치와 정규화 파일이 있는 폴더",
    )
    parser.add_argument(
        "--no-mask",
        action="store_true",
        help="검정 배경 PNG 저장을 건너뜁니다",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    calibrate_image(
        args.image,
        args.output,
        args.resources,
        save_mask=not args.no_mask,
        verbose=args.verbose,
    )
