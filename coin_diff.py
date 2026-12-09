from dataclasses import dataclass
import math
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image


_MIN_ALIGNMENT_SCORE = 0.80
_DIFF_THRESHOLD = 30
_MIN_COMPONENT_AREA = 100


@dataclass(frozen=True)
class DiffRegion:
    x: int
    y: int
    width: int
    height: int

    def contains(self, point_x: int, point_y: int, padding: int = 8) -> bool:
        return (
            self.x - padding <= point_x < self.x + self.width + padding
            and self.y - padding <= point_y < self.y + self.height + padding
        )


@dataclass(frozen=True)
class DiffAnalysis:
    aligned_image_b: Image.Image
    regions: tuple[DiffRegion, ...]
    alignment_score: float


@dataclass(frozen=True)
class DiffClickResult:
    outcome: Literal["correct", "wrong", "duplicate"]
    found_regions: tuple[int, ...]


def _rgb_array(image: Image.Image) -> NDArray[np.uint8]:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def analyze_image_pair(image_a: Image.Image, image_b: Image.Image) -> DiffAnalysis:
    array_a = _rgb_array(image_a)
    array_b = _rgb_array(image_b)
    if array_a.shape != array_b.shape:
        raise ValueError("두 사진의 크기가 다릅니다. 같은 크기의 예제를 선택해 주세요.")

    image_height, image_width = array_a.shape[:2]
    gray_a = cv2.cvtColor(array_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(array_b, cv2.COLOR_RGB2GRAY)
    gray_a = cv2.GaussianBlur(gray_a, (9, 9), 0).astype(np.float32) / 255
    gray_b = cv2.GaussianBlur(gray_b, (9, 9), 0).astype(np.float32) / 255
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        300,
        1e-7,
    )
    try:
        alignment_score, warp_matrix = cv2.findTransformECC(
            gray_a,
            gray_b,
            warp_matrix,
            cv2.MOTION_AFFINE,
            criteria,
        )
    except cv2.error as exc:
        raise ValueError("두 사진을 정렬하지 못했습니다. 원본 예제를 확인해 주세요.") from exc

    if (
        not math.isfinite(float(alignment_score))
        or alignment_score < _MIN_ALIGNMENT_SCORE
    ):
        raise ValueError(
            f"사진 정렬 신뢰도가 낮습니다 ({alignment_score:.2f}). "
            "차이 위치를 안전하게 표시할 수 없습니다."
        )

    aligned_b = cv2.warpAffine(
        array_b,
        warp_matrix,
        (image_width, image_height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(128, 128, 128),
    )
    valid_pixels = cv2.warpAffine(
        np.full((image_height, image_width), 255, dtype=np.uint8),
        warp_matrix,
        (image_width, image_height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    channel_difference = np.max(
        cv2.absdiff(array_a, aligned_b),
        axis=2,
    ).astype(np.uint8)
    channel_difference = cv2.GaussianBlur(channel_difference, (3, 3), 0)
    difference_mask = cv2.threshold(
        channel_difference,
        _DIFF_THRESHOLD,
        255,
        cv2.THRESH_BINARY,
    )[1]
    difference_mask = cv2.bitwise_and(difference_mask, valid_pixels)
    difference_mask = cv2.morphologyEx(
        difference_mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
    )
    difference_mask = cv2.morphologyEx(
        difference_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=2,
    )

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        difference_mask,
        connectivity=8,
    )
    regions = tuple(
        sorted(
            (
                DiffRegion(
                    x=int(x),
                    y=int(y),
                    width=int(width),
                    height=int(height),
                )
                for x, y, width, height, area in stats[1:component_count]
                if area >= _MIN_COMPONENT_AREA
            ),
            key=lambda region: (region.y, region.x),
        )
    )
    if not regions:
        raise ValueError("사진에서 차이 영역을 찾지 못했습니다.")

    return DiffAnalysis(
        aligned_image_b=Image.fromarray(aligned_b),
        regions=regions,
        alignment_score=float(alignment_score),
    )


def find_region_at(
    point_x: int,
    point_y: int,
    regions: tuple[DiffRegion, ...],
    padding: int = 8,
) -> int | None:
    for index, region in enumerate(regions):
        if region.contains(point_x, point_y, padding):
            return index
    return None


def evaluate_click(
    point_x: int,
    point_y: int,
    regions: tuple[DiffRegion, ...],
    found_regions: tuple[int, ...],
    padding: int = 8,
) -> DiffClickResult:
    region_index = find_region_at(point_x, point_y, regions, padding)
    if region_index is None:
        return DiffClickResult("wrong", found_regions)
    if region_index in found_regions:
        return DiffClickResult("duplicate", found_regions)
    return DiffClickResult("correct", found_regions + (region_index,))
