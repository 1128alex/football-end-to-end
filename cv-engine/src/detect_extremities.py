import argparse
import copy
import json
import os.path
import random
import sys
from collections import deque
from pathlib import Path

# Allow `python src/detect_extremities.py` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2 as cv
import numpy as np
import torch
import torch.backends.cudnn
import torch.nn as nn
from PIL import Image
from torchvision.models.segmentation import (
    deeplabv3_resnet50,
    DeepLabV3_ResNet50_Weights,
)
from tqdm import tqdm

from src.soccerpitch import SoccerPitch


def generate_class_synthesis(semantic_mask, radius):
    """
    This function selects for each class present in the semantic mask, a set of circles that cover most of the semantic
    class blobs.
    :param semantic_mask: a image containing the segmentation predictions
    :param radius: circle radius
    :return: a dictionary which associates with each class detected a list of points ( the circles centers)
    """
    buckets = dict()
    kernel = np.ones((5, 5), np.uint8)
    # semantic_mask = cv.erode(semantic_mask, kernel, iterations=1)
    for k, class_name in enumerate(SoccerPitch.lines_classes):
        mask = semantic_mask == k + 1
        if mask.sum() > 0:
            disk_list = synthesize_mask(mask, radius)
            if len(disk_list):
                buckets[class_name] = disk_list

    return buckets


def join_points(point_list, maxdist):
    """
    Given a list of points that were extracted from the blobs belonging to a same semantic class, this function creates
    polylines by linking close points together if their distance is below the maxdist threshold.
    :param point_list: List of points of the same line class
    :param maxdist: minimal distance between two polylines.
    :return: a list of polylines
    """
    polylines = []

    if not len(point_list):
        return polylines
    head = point_list[0]
    tail = point_list[0]
    polyline = deque()
    polyline.append(point_list[0])
    remaining_points = copy.deepcopy(point_list[1:])

    while len(remaining_points) > 0:
        min_dist_tail = 1000
        min_dist_head = 1000
        best_head = -1
        best_tail = -1
        for j, point in enumerate(remaining_points):
            dist_tail = np.sqrt(np.sum(np.square(point - tail)))
            dist_head = np.sqrt(np.sum(np.square(point - head)))
            if dist_tail < min_dist_tail:
                min_dist_tail = dist_tail
                best_tail = j
            if dist_head < min_dist_head:
                min_dist_head = dist_head
                best_head = j

        if min_dist_head <= min_dist_tail and min_dist_head < maxdist:
            polyline.appendleft(remaining_points[best_head])
            head = polyline[0]
            remaining_points.pop(best_head)
        elif min_dist_tail < min_dist_head and min_dist_tail < maxdist:
            polyline.append(remaining_points[best_tail])
            tail = polyline[-1]
            remaining_points.pop(best_tail)
        else:
            polylines.append(list(polyline.copy()))
            head = remaining_points[0]
            tail = remaining_points[0]
            polyline = deque()
            polyline.append(head)
            remaining_points.pop(0)
    polylines.append(list(polyline))
    return polylines


def get_line_extremities(buckets, maxdist, width, height):
    """
    Given the dictionary {lines_class: points}, finds plausible extremities of each line, i.e the extremities
    of the longest polyline that can be built on the class blobs,  and normalize its coordinates
    by the image size.
    :param buckets: The dictionary associating line classes to the set of circle centers that covers best the class
    prediction blobs in the segmentation mask
    :param maxdist: the maximal distance between two circle centers belonging to the same blob (heuristic)
    :param width: image width
    :param height: image height
    :return: a dictionary associating to each class its extremities
    """
    extremities = dict()
    for class_name, disks_list in buckets.items():
        polyline_list = join_points(disks_list, maxdist)
        max_len = 0
        longest_polyline = []
        for polyline in polyline_list:
            if len(polyline) > max_len:
                max_len = len(polyline)
                longest_polyline = polyline
        extremities[class_name] = [
            {"x": longest_polyline[0][1] / width, "y": longest_polyline[0][0] / height},
            {
                "x": longest_polyline[-1][1] / width,
                "y": longest_polyline[-1][0] / height,
            },
        ]
    return extremities


def get_support_center(mask, start, disk_radius, min_support=0.1):
    """
    Returns the barycenter of the True pixels under the area of the mask delimited by the circle of center start and
    radius of disk_radius pixels.
    :param mask: Boolean mask
    :param start: A point located on a true pixel of the mask
    :param disk_radius: the radius of the circles
    :param min_support: proportion of the area under the circle area that should be True in order to get enough support
    :return: A boolean indicating if there is enough support in the circle area, the barycenter of the True pixels under
      the circle
    """
    x = int(start[0])
    y = int(start[1])
    support_pixels = 1
    result = [x, y]
    xstart = x - disk_radius
    if xstart < 0:
        xstart = 0
    xend = x + disk_radius
    if xend > mask.shape[0]:
        xend = mask.shape[0] - 1

    ystart = y - disk_radius
    if ystart < 0:
        ystart = 0
    yend = y + disk_radius
    if yend > mask.shape[1]:
        yend = mask.shape[1] - 1

    for i in range(xstart, xend + 1):
        for j in range(ystart, yend + 1):
            dist = np.sqrt(np.square(x - i) + np.square(y - j))
            if dist < disk_radius and mask[i, j] > 0:
                support_pixels += 1
                result[0] += i
                result[1] += j
    support = True
    if support_pixels < min_support * np.square(disk_radius) * np.pi:
        support = False

    result = np.array(result)
    result = np.true_divide(result, support_pixels)

    return support, result


def synthesize_mask(semantic_mask, disk_radius):
    """
    Fits circles on the True pixels of the mask and returns those which have enough support : meaning that the
    proportion of the area of the circle covering True pixels is higher that a certain threshold in order to avoid
    fitting circles on alone pixels.
    :param semantic_mask: boolean mask
    :param disk_radius: radius of the circles
    :return: a list of disk centers, that have enough support
    """
    mask = semantic_mask.copy().astype(np.uint8)
    points = np.transpose(np.nonzero(mask))
    disks = []
    while len(points):

        random_idx = np.random.randint(len(points))
        start = points[random_idx]

        dist = 10.0
        success = True
        while dist > 1.0:
            enough_support, center = get_support_center(mask, start, disk_radius)
            if not enough_support:
                bad_point = np.round(center).astype(np.int32)
                cv.circle(mask, (bad_point[1], bad_point[0]), disk_radius, (0), -1)
                success = False
            dist = np.sqrt(np.sum(np.square(center - start)))
            start = center
        if success:
            disks.append(np.round(start).astype(np.int32))
            cv.circle(mask, (disks[-1][1], disks[-1][0]), disk_radius, 0, -1)
        points = np.transpose(np.nonzero(mask))

    return disks


class SegmentationNetwork:
    def __init__(
        self, model_file, mean_file, std_file, num_classes=29, width=640, height=360
    ):
        file_path = Path(model_file).resolve()

        # Build the same architecture used during training, then load weights.
        model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
        model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=(1, 1))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(str(file_path), map_location=self.device)

        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        # [수정 사항 2] 이제 num_classes 채널 수가 일치하므로 가중치가 깨끗하게 로드됩니다.
        model.load_state_dict(state_dict, strict=True)

        # 가중치 결합 완료 후 가속 모듈 래핑
        model = nn.DataParallel(model)
        model.eval()
        self.model = model.to(self.device)

        file_path = Path(mean_file).resolve()
        self.mean = np.load(str(file_path))
        file_path = Path(std_file).resolve()
        self.std = np.load(str(file_path))
        self.width = width
        self.height = height

    def init_weight(
        self, feature, conv_init, norm_layer, bn_eps, bn_momentum, **kwargs
    ):
        for name, m in feature.named_modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                conv_init(m.weight, **kwargs)
            elif isinstance(m, norm_layer):
                m.eps = bn_eps
                m.momentum = bn_momentum
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def analyse_image(self, image, verbose=False):
        """
        Process image and perform inference, returns mask of detected classes
        :param image: BGR image
        :param verbose: print per-frame diagnostics when True
        :return: predicted classes mask
        """
        img = cv.resize(image, (self.width, self.height), interpolation=cv.INTER_LINEAR)
        img = np.asarray(img, np.float32) / 255.0
        img = (img - self.mean) / self.std

        img = img.transpose((2, 0, 1))
        img = torch.from_numpy(img).to(self.device).unsqueeze(0)

        with torch.no_grad():
            cuda_result = self.model.forward(img.float())
            logits = cuda_result["out"]  # [1, 27, 360, 640]

            preds = torch.argmax(logits, dim=1).squeeze(0)  # [360, 640]
            output = preds.cpu().numpy().astype(np.uint8)

        if verbose:
            print(
                f"\n📊 모델 출력값 범위: 최소={logits.min().item():.2f}, 최대={logits.max().item():.2f}"
            )
            print(f"🎯 배경이 아닌 라인으로 예측된 픽셀 수: {np.sum(output > 0)}개")

        return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test")

    parser.add_argument(
        "-s",
        "--soccernet",
        default="/home/fmg/data/SN23/calibration-2023-bis/",
        type=str,
        help="Path to the SoccerNet-V3 dataset folder",
    )
    parser.add_argument(
        "-p",
        "--prediction",
        default="/home/fmg/results/SN23-tests/",
        required=False,
        type=str,
        help="Path to the prediction folder",
    )
    parser.add_argument(
        "--split",
        required=False,
        type=str,
        default="challenge",
        help="Select the split of data",
    )
    parser.add_argument(
        "--masks",
        required=False,
        type=bool,
        default=False,
        help="Save masks in prediction directory",
    )
    parser.add_argument(
        "--resolution_width",
        required=False,
        type=int,
        default=640,
        help="width resolution of the images",
    )
    parser.add_argument(
        "--resolution_height",
        required=False,
        type=int,
        default=360,
        help="height resolution of the images",
    )
    args = parser.parse_args()

    lines_palette = [0, 0, 0]
    for line_class in SoccerPitch.lines_classes:
        lines_palette.extend(SoccerPitch.palette[line_class])

    # 윈도우 환경 안전 절대 경로 매핑 메커니즘
    base_resources_dir = Path(__file__).resolve().parent.parent / "resources"

    # [수정 사항 4] 학습 코드와 동적으로 일치하도록 클래스 개수 정의 연동
    calculated_num_classes = len(SoccerPitch.lines_classes) + 1

    calib_net = SegmentationNetwork(
        str((base_resources_dir / "soccer_pitch_segmentation.pth").resolve()),
        str((base_resources_dir / "mean.npy").resolve()),
        str((base_resources_dir / "std.npy").resolve()),
        num_classes=calculated_num_classes,  # 동적 대입
    )

    dataset_dir = os.path.join(args.soccernet, args.split)
    if not os.path.exists(dataset_dir):
        print("Invalid dataset path !")
        exit(-1)

    with open(os.path.join(dataset_dir, "per_match_info.json"), "r") as f:
        match_info = json.load(f)

    with tqdm(
        enumerate(match_info.keys()), total=len(match_info.keys()), ncols=160
    ) as t:
        for i, match in t:
            frame_list = match_info[match].keys()

            for frame in frame_list:

                output_prediction_folder = os.path.join(args.prediction, args.split)
                if not os.path.exists(output_prediction_folder):
                    os.makedirs(output_prediction_folder)
                prediction = dict()
                count = 0

                frame_path = os.path.join(dataset_dir, frame)

                frame_index = frame.split(".")[0]

                image = cv.imread(frame_path)

                if image is None:
                    print(f"\n❌ 에러: 이미지를 불러오지 못했습니다: {frame_path}")
                    continue

                semlines = calib_net.analyse_image(image)

                if args.masks:
                    mask = Image.fromarray(semlines.astype(np.uint8)).convert("P")
                    mask.putpalette(lines_palette)

                    mask_file = os.path.join(
                        output_prediction_folder, f"{frame_index}.png"
                    )
                    mask.save(mask_file)

                skeletons = generate_class_synthesis(semlines, 6)
                extremities = get_line_extremities(
                    skeletons, 40, args.resolution_width, args.resolution_height
                )

                prediction = extremities
                count += 1

                prediction_file = os.path.join(
                    output_prediction_folder, f"extremities_{frame_index}.json"
                )
                with open(prediction_file, "w") as f:
                    json.dump(prediction, f, indent=4)
