from dataclasses import dataclass
import math

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from coin_calibration import KNOWN_COIN_DIAMETERS_MM
from coin_vision import CoinCandidate


_SUPPORTED_LABELS = {"10", "50", "100", "500"}
_DIGITS = ("0", "1", "5")
_GLYPH_SIZE = (56, 44)
_MIN_GLYPH_SCORE = 0.65
_MIN_GLYPH_MARGIN = 0.12
_MIN_CLASSIFICATION_CONFIDENCE = 0.68
_MAX_DIAMETER_ERROR = 0.25
_DENOMINATIONS = (10, 50, 100, 500)


@dataclass(frozen=True)
class CoinClassification:
    denomination: int | None
    recognized_text: str | None
    confidence: float
    review_reason: str | None = None


@dataclass(frozen=True)
class CoinSummary:
    denomination_counts: tuple[int, int, int, int]
    detected_count: int
    unclassified_count: int
    total_won: int

    @property
    def classified_count(self) -> int:
        return sum(self.denomination_counts)


@dataclass(frozen=True)
class _DigitTemplateBank:
    centered_templates: NDArray[np.float32]
    template_norms: NDArray[np.float32]


def _normalize_glyph(glyph: NDArray[np.uint8]) -> NDArray[np.uint8]:
    glyph_height, glyph_width = glyph.shape
    scale = min(36 / glyph_width, 48 / glyph_height)
    resized = cv2.resize(
        glyph,
        (
            max(1, round(glyph_width * scale)),
            max(1, round(glyph_height * scale)),
        ),
        interpolation=cv2.INTER_NEAREST,
    )
    canvas = np.zeros(_GLYPH_SIZE, dtype=np.uint8)
    top = (canvas.shape[0] - resized.shape[0]) // 2
    left = (canvas.shape[1] - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return canvas


def _build_digit_template_bank() -> dict[str, _DigitTemplateBank]:
    templates: dict[str, list[NDArray[np.float32]]] = {
        digit: [] for digit in _DIGITS
    }
    canvas_width = 100
    canvas_height = 100

    for digit in _DIGITS:
        for font_face in range(8):
            for font_scale in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3):
                for thickness in (1, 2, 3, 4):
                    canvas = np.zeros(
                        (canvas_height, canvas_width),
                        dtype=np.uint8,
                    )
                    glyph_size, baseline = cv2.getTextSize(
                        digit,
                        font_face,
                        font_scale,
                        thickness,
                    )
                    glyph_height = glyph_size[1]
                    glyph_width = glyph_size[0]
                    origin = (
                        (canvas_width - glyph_width) // 2,
                        (canvas_height + glyph_height - baseline) // 2
                        + glyph_height,
                    )
                    cv2.putText(
                        canvas,
                        digit,
                        origin,
                        font_face,
                        font_scale,
                        255,
                        thickness,
                        cv2.LINE_AA,
                    )
                    _, binary = cv2.threshold(
                        canvas,
                        100,
                        255,
                        cv2.THRESH_BINARY,
                    )
                    binary = np.asarray(binary, dtype=np.uint8)
                    foreground = cv2.findNonZero(binary)
                    if foreground is None:
                        continue
                    x, y, width, height = cv2.boundingRect(foreground)
                    normalized = _normalize_glyph(binary[y : y + height, x : x + width])
                    flattened = normalized.astype(np.float32).reshape(-1)
                    templates[digit].append(flattened - flattened.mean())

    banks: dict[str, _DigitTemplateBank] = {}
    for digit, digit_templates in templates.items():
        centered_templates = np.stack(digit_templates).astype(np.float32)
        banks[digit] = _DigitTemplateBank(
            centered_templates=centered_templates,
            template_norms=np.linalg.norm(centered_templates, axis=1),
        )
    return banks


_DIGIT_TEMPLATES = _build_digit_template_bank()


def _match_glyph(glyph: NDArray[np.uint8]) -> tuple[str, float, float]:
    normalized = _normalize_glyph(glyph).astype(np.float32).reshape(-1)
    centered_glyph = normalized - normalized.mean()
    glyph_norm = float(np.linalg.norm(centered_glyph))
    if glyph_norm == 0:
        return "", 0.0, 0.0

    similarities: dict[str, float] = {}
    for digit, bank in _DIGIT_TEMPLATES.items():
        scores = bank.centered_templates @ centered_glyph
        scores /= bank.template_norms * glyph_norm
        similarities[digit] = float(np.max(scores))

    ranked_digits = sorted(
        similarities,
        key=similarities.__getitem__,
        reverse=True,
    )
    best_digit = ranked_digits[0]
    best_score = similarities[best_digit]
    margin = best_score - similarities[ranked_digits[1]]
    if best_score < _MIN_GLYPH_SCORE or margin < _MIN_GLYPH_MARGIN:
        return "", best_score, margin
    return best_digit, best_score, margin


def _extract_glyphs(
    gray_region: NDArray[np.uint8],
    region_radius: int,
) -> list[NDArray[np.uint8]]:
    _, binary = cv2.threshold(
        gray_region,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )
    binary = np.asarray(binary, dtype=np.uint8)
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    minimum_height = max(4, round(region_radius * 0.30))
    minimum_area = max(20, round(binary.size * 0.001))
    glyphs: list[tuple[int, NDArray[np.uint8]]] = []

    for component_index in range(1, component_count):
        x, y, width, height, area = (
            int(value) for value in stats[component_index]
        )
        if (
            area >= minimum_area
            and height >= minimum_height
            and width >= 3
            and width <= round(gray_region.shape[1] * 0.55)
            and height <= round(gray_region.shape[0] * 0.90)
        ):
            glyphs.append((x, binary[y : y + height, x : x + width]))

    glyphs.sort(key=lambda item: item[0])
    return [glyph for _, glyph in glyphs]


def _read_numeral(
    gray_image: NDArray[np.uint8],
    candidate: CoinCandidate,
) -> tuple[str, float] | None:
    region_radius = round(candidate.radius * 0.62)
    if region_radius < 8:
        return None

    left = max(0, candidate.center_x - region_radius)
    right = min(gray_image.shape[1], candidate.center_x + region_radius)
    top = max(0, candidate.center_y - region_radius)
    bottom = min(gray_image.shape[0], candidate.center_y + region_radius)
    gray_region = gray_image[top:bottom, left:right]
    if gray_region.size == 0:
        return None

    best_match: tuple[str, float] | None = None
    for rotation in range(4):
        oriented_region = np.rot90(gray_region, k=rotation).copy()
        glyphs = _extract_glyphs(oriented_region, region_radius)
        if len(glyphs) not in (2, 3):
            continue

        recognized_digits: list[str] = []
        scores: list[float] = []
        for glyph in glyphs:
            digit, score, _ = _match_glyph(glyph)
            if not digit:
                recognized_digits = []
                break
            recognized_digits.append(digit)
            scores.append(score)
        if not recognized_digits:
            continue

        raw_text = "".join(recognized_digits)
        for label in (raw_text, raw_text[::-1]):
            if label in _SUPPORTED_LABELS:
                confidence = min(scores)
                if best_match is None or confidence > best_match[1]:
                    best_match = (label, confidence)

    return best_match


def _median_coin_saturation(
    hsv_image: NDArray[np.uint8],
    candidate: CoinCandidate,
) -> float | None:
    radius = max(1, round(candidate.radius * 0.50))
    left = max(0, candidate.center_x - radius)
    right = min(hsv_image.shape[1], candidate.center_x + radius)
    top = max(0, candidate.center_y - radius)
    bottom = min(hsv_image.shape[0], candidate.center_y + radius)
    region = hsv_image[top:bottom, left:right]
    if region.size == 0:
        return None

    y, x = np.ogrid[top:bottom, left:right]
    mask = (
        (x - candidate.center_x) ** 2 + (y - candidate.center_y) ** 2
        <= radius**2
    )
    saturation = region[:, :, 1][mask]
    if saturation.size == 0:
        return None
    return float(np.median(saturation))


def _expected_diameter_mm(label: str, measured_diameter_mm: float) -> float:
    if label == "10":
        current_diameter = KNOWN_COIN_DIAMETERS_MM["10원 (현재형)"]
        old_diameter = KNOWN_COIN_DIAMETERS_MM["10원 (구형)"]
        current_error = abs(measured_diameter_mm - current_diameter)
        old_error = abs(measured_diameter_mm - old_diameter)
        if abs(current_error - old_error) < 1.0:
            raise ValueError("10원 동전의 구형/현재형 지름을 구분하기 어렵습니다.")
        return current_diameter if current_error < old_error else old_diameter

    return KNOWN_COIN_DIAMETERS_MM[f"{label}원"]


def classify_coin_candidates(
    image: Image.Image,
    candidates: tuple[CoinCandidate, ...],
    pixels_per_mm: float,
) -> tuple[CoinClassification, ...]:
    if not math.isfinite(pixels_per_mm) or pixels_per_mm <= 0:
        raise ValueError("보정 배율은 양수여야 합니다.")

    rgb_image = np.asarray(image.convert("RGB"), dtype=np.uint8)
    gray_image = np.asarray(
        cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY),
        dtype=np.uint8,
    )
    hsv_image = np.asarray(
        cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV),
        dtype=np.uint8,
    )
    classifications: list[CoinClassification] = []

    for candidate in candidates:
        numeral = _read_numeral(gray_image, candidate)
        if numeral is None:
            classifications.append(
                CoinClassification(
                    denomination=None,
                    recognized_text=None,
                    confidence=0.0,
                    review_reason="동전 면 숫자를 분명하게 읽지 못했습니다.",
                )
            )
            continue

        label, text_score = numeral
        measured_diameter_mm = candidate.radius * 2 / pixels_per_mm
        try:
            expected_diameter_mm = _expected_diameter_mm(
                label,
                measured_diameter_mm,
            )
        except ValueError as exc:
            classifications.append(
                CoinClassification(
                    denomination=None,
                    recognized_text=label,
                    confidence=text_score,
                    review_reason=str(exc),
                )
            )
            continue

        relative_size_error = (
            abs(measured_diameter_mm - expected_diameter_mm)
            / expected_diameter_mm
        )
        if relative_size_error > _MAX_DIAMETER_ERROR:
            classifications.append(
                CoinClassification(
                    denomination=None,
                    recognized_text=label,
                    confidence=text_score,
                    review_reason="숫자 문양과 측정 지름이 일치하지 않습니다.",
                )
            )
            continue

        saturation = _median_coin_saturation(hsv_image, candidate)
        if saturation is None or 35 < saturation < 75:
            color_score = 0.5
        elif (label == "10" and saturation >= 75) or (
            label != "10" and saturation <= 35
        ):
            color_score = 1.0
        else:
            color_score = 0.0

        size_score = max(0.0, 1.0 - relative_size_error / 0.20)
        confidence = 0.65 * text_score + 0.20 * size_score + 0.15 * color_score
        if confidence < _MIN_CLASSIFICATION_CONFIDENCE:
            classifications.append(
                CoinClassification(
                    denomination=None,
                    recognized_text=label,
                    confidence=confidence,
                    review_reason="숫자·지름·색 특징이 충분히 일치하지 않습니다.",
                )
            )
            continue

        classifications.append(
            CoinClassification(
                denomination=int(label),
                recognized_text=label,
                confidence=confidence,
            )
        )

    return tuple(classifications)


def summarize_coin_classifications(
    classifications: tuple[CoinClassification, ...],
    detected_count: int | None = None,
) -> CoinSummary:
    if detected_count is None:
        detected_count = len(classifications)
    if detected_count < len(classifications):
        raise ValueError("검출 후보 수가 분류 결과 수보다 적습니다.")

    denomination_counts = (
        sum(
            classification.denomination == 10
            for classification in classifications
        ),
        sum(
            classification.denomination == 50
            for classification in classifications
        ),
        sum(
            classification.denomination == 100
            for classification in classifications
        ),
        sum(
            classification.denomination == 500
            for classification in classifications
        ),
    )
    unclassified_count = sum(
        classification.denomination is None
        for classification in classifications
    ) + detected_count - len(classifications)
    total_won = sum(
        classification.denomination or 0
        for classification in classifications
    )
    return CoinSummary(
        denomination_counts=denomination_counts,
        detected_count=detected_count,
        unclassified_count=unclassified_count,
        total_won=total_won,
    )


def annotate_coin_classifications(
    image: Image.Image,
    candidates: tuple[CoinCandidate, ...],
    classifications: tuple[CoinClassification, ...],
) -> Image.Image:
    if len(candidates) != len(classifications):
        raise ValueError("동전 후보와 분류 결과의 개수가 다릅니다.")

    annotated_image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated_image)
    line_width = max(2, round(min(image.size) / 300))
    for candidate, classification in zip(candidates, classifications):
        color = (0, 128, 0) if classification.denomination is not None else (220, 110, 0)
        draw.ellipse(
            (
                candidate.center_x - candidate.radius,
                candidate.center_y - candidate.radius,
                candidate.center_x + candidate.radius,
                candidate.center_y + candidate.radius,
            ),
            outline=color,
            width=line_width,
        )
        label = (
            str(classification.denomination)
            if classification.denomination is not None
            else "?"
        )
        draw.text(
            (
                max(0, candidate.center_x - candidate.radius),
                max(0, candidate.center_y - candidate.radius - 20),
            ),
            label,
            fill=color,
        )
    return annotated_image
