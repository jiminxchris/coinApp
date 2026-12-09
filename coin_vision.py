from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class CoinCandidate:
    center_x: int
    center_y: int
    radius: int
    review_reasons: tuple[str, ...] = ()

    @property
    def needs_review(self) -> bool:
        return bool(self.review_reasons)


@dataclass(frozen=True)
class CoinDetection:
    candidates: tuple[CoinCandidate, ...]
    normalized_luminance: Image.Image
    annotated_image: Image.Image


def _mark_uncertain_candidates(
    candidates: tuple[CoinCandidate, ...],
    image_width: int,
    image_height: int,
) -> tuple[CoinCandidate, ...]:
    review_reasons: list[list[str]] = [[] for _ in candidates]

    for index, candidate in enumerate(candidates):
        if (
            candidate.center_x - candidate.radius < 0
            or candidate.center_y - candidate.radius < 0
            or candidate.center_x + candidate.radius >= image_width
            or candidate.center_y + candidate.radius >= image_height
        ):
            review_reasons[index].append(
                "원형 경계가 사진 가장자리에서 잘렸을 수 있습니다."
            )

    for first_index, first in enumerate(candidates):
        for second_index in range(first_index + 1, len(candidates)):
            second = candidates[second_index]
            edge_gap = (
                hypot(
                    first.center_x - second.center_x,
                    first.center_y - second.center_y,
                )
                - first.radius
                - second.radius
            )
            contact_tolerance = max(4, round((first.radius + second.radius) * 0.12))
            if edge_gap <= contact_tolerance:
                reason = "다른 후보와 가까이 맞닿거나 겹쳐 분리 여부를 확인해야 합니다."
                review_reasons[first_index].append(reason)
                review_reasons[second_index].append(reason)

    return tuple(
        CoinCandidate(
            center_x=candidate.center_x,
            center_y=candidate.center_y,
            radius=candidate.radius,
            review_reasons=tuple(dict.fromkeys(review_reasons[index])),
        )
        for index, candidate in enumerate(candidates)
    )


def detect_coin_candidates(image: Image.Image) -> CoinDetection:
    rgb_image = np.asarray(image.convert("RGB"), dtype=np.uint8)
    lab_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    luminance = lab_image[:, :, 0]
    normalized_luminance = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    ).apply(luminance)
    blurred_luminance = cv2.GaussianBlur(normalized_luminance, (9, 9), 2.0)

    image_height, image_width = normalized_luminance.shape
    min_dimension = min(image_height, image_width)
    min_radius = max(8, round(min_dimension * 0.07))
    max_radius = max(min_radius + 1, round(min_dimension * 0.18))

    circles = None
    if min_dimension >= 64:
        circles = cv2.HoughCircles(
            blurred_luminance,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=round(min_dimension * 0.12),
            param1=100,
            param2=38,
            minRadius=min_radius,
            maxRadius=max_radius,
        )

    candidates = ()
    if circles is not None:
        candidates = tuple(
            sorted(
                (
                    CoinCandidate(
                        center_x=round(float(x)),
                        center_y=round(float(y)),
                        radius=round(float(radius)),
                    )
                    for x, y, radius in circles[0]
                ),
                key=lambda candidate: (candidate.center_y, candidate.center_x),
            )
        )

    candidates = _mark_uncertain_candidates(candidates, image_width, image_height)
    annotated_image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated_image)
    line_width = max(2, round(min_dimension / 300))
    for index, candidate in enumerate(candidates, start=1):
        bounds = (
            candidate.center_x - candidate.radius,
            candidate.center_y - candidate.radius,
            candidate.center_x + candidate.radius,
            candidate.center_y + candidate.radius,
        )
        color = (220, 110, 0) if candidate.needs_review else (0, 128, 128)
        draw.ellipse(bounds, outline=color, width=line_width)
        label = f"?{index}" if candidate.needs_review else str(index)
        draw.text(
            (max(0, candidate.center_x - candidate.radius), max(0, candidate.center_y - candidate.radius - 20)),
            label,
            fill=color,
        )

    return CoinDetection(
        candidates=candidates,
        normalized_luminance=Image.fromarray(normalized_luminance),
        annotated_image=annotated_image,
    )
