import math


EXAMPLE_PIXELS_PER_MM = 9.0
KNOWN_COIN_DIAMETERS_MM = {
    "10원 (현재형)": 18.00,
    "10원 (구형)": 22.86,
    "50원": 21.60,
    "100원": 24.00,
    "500원": 26.50,
}


def calculate_pixels_per_mm(
    pixel_diameter: float,
    physical_diameter_mm: float,
) -> float:
    if not math.isfinite(pixel_diameter) or pixel_diameter <= 0:
        raise ValueError("픽셀 지름은 양수여야 합니다.")
    if not math.isfinite(physical_diameter_mm) or physical_diameter_mm <= 0:
        raise ValueError("실물 지름은 양수여야 합니다.")

    return pixel_diameter / physical_diameter_mm
