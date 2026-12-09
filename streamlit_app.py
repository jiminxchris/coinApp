import base64
from io import BytesIO
import math
from pathlib import Path
import time

import streamlit as st
from PIL import Image, UnidentifiedImageError

from coin_calibration import (
    EXAMPLE_PIXELS_PER_MM,
    KNOWN_COIN_DIAMETERS_MM,
    calculate_pixels_per_mm,
)
from coin_classification import (
    annotate_coin_classifications,
    classify_coin_candidates,
    summarize_coin_classifications,
)
from coin_diff import DiffAnalysis, analyze_image_pair, evaluate_click
from coin_vision import detect_coin_candidates


SAMPLE_IMAGE_DIR = Path(__file__).resolve().parent / "sample_images" / "coins"
DIFF_IMAGE_DIR = Path(__file__).resolve().parent / "sample_images" / "diff"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DIFF_PAIRS = ("diff_01", "diff_02")
DIFF_GAME_DURATION_SECONDS = 60
REFERENCE_CANDIDATE_KEY = "selected_reference_candidate_index"
REFERENCE_COIN_TYPE_KEY = "reference_coin_type"
REFERENCE_PICKER_KEY = "reference_coin_picker"
DIFF_PAIR_KEY = "diff_game_pair"
DIFF_GAME_PICKER_KEY = "diff_game_picker"
DIFF_GAME_STARTED_AT_KEY = "diff_game_started_at"
DIFF_GAME_ACTIVE_KEY = "diff_game_active"
DIFF_GAME_FOUND_KEY = "diff_game_found_regions"
DIFF_GAME_FEEDBACK_KEY = "diff_game_feedback"
DIFF_GAME_FEEDBACK_KIND_KEY = "diff_game_feedback_kind"

_PICKER_HTML = """
<div class="coin-picker">
  <p>사진에서 원형 표시된 기준 동전 하나를 클릭하세요.</p>
  <div class="coin-picker-frame">
    <img id="reference-image" alt="기준 동전을 선택할 사진" />
    <svg id="candidate-overlay" role="group" aria-label="동전 후보 선택"></svg>
  </div>
  <p id="picker-status" role="status" aria-live="polite"></p>
</div>
"""

_PICKER_CSS = """
.coin-picker-frame {
  position: relative;
  width: 100%;
  overflow: hidden;
}
.coin-picker-frame img {
  display: block;
  width: 100%;
  height: auto;
}
.coin-picker-frame svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}
.coin-candidate {
  fill: rgba(0, 128, 128, 0.08);
  stroke: var(--st-primary-color);
  stroke-width: 3;
  vector-effect: non-scaling-stroke;
  cursor: pointer;
}
.coin-candidate:hover,
.coin-candidate:focus {
  fill: rgba(0, 128, 128, 0.28);
  outline: none;
}
.coin-candidate:focus {
  stroke-width: 5;
}
.coin-candidate.selected {
  stroke: #e87500;
  stroke-width: 5;
}
.coin-candidate-label {
  fill: var(--st-text-color);
  font-size: 24px;
  font-weight: bold;
  paint-order: stroke;
  stroke: var(--st-background-color);
  stroke-width: 4px;
  pointer-events: none;
}
"""

_PICKER_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const image = parentElement.querySelector("#reference-image")
  const overlay = parentElement.querySelector("#candidate-overlay")
  const status = parentElement.querySelector("#picker-status")
  if (!image || !overlay || !status) return

  image.src = data.image_data_url
  image.alt = "원형 후보가 표시된 기준 동전 선택 사진"
  image.draggable = false
  overlay.setAttribute("viewBox", `0 0 ${data.image_width} ${data.image_height}`)
  overlay.setAttribute("preserveAspectRatio", "none")
  while (overlay.firstChild) overlay.removeChild(overlay.firstChild)

  data.candidates.forEach((candidate, index) => {
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle")
    circle.setAttribute("cx", String(candidate.x))
    circle.setAttribute("cy", String(candidate.y))
    circle.setAttribute("r", String(candidate.radius))
    circle.setAttribute(
      "class",
      index === data.selected_candidate
        ? "coin-candidate selected"
        : "coin-candidate"
    )
    circle.setAttribute("data-candidate-index", String(index))
    circle.setAttribute("tabindex", "0")
    circle.setAttribute("role", "button")
    circle.setAttribute("aria-label", `후보 ${index + 1}번 선택`)
    circle.setAttribute(
      "aria-pressed",
      index === data.selected_candidate ? "true" : "false"
    )
    circle.onkeydown = event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault()
        setTriggerValue("selected_candidate", index)
      }
    }
    overlay.appendChild(circle)

    const label = document.createElementNS("http://www.w3.org/2000/svg", "text")
    label.setAttribute("x", String(candidate.x))
    label.setAttribute("y", String(candidate.y))
    label.setAttribute("class", "coin-candidate-label")
    label.setAttribute("text-anchor", "middle")
    label.setAttribute("dominant-baseline", "central")
    label.textContent = String(index + 1)
    overlay.appendChild(label)
  })

  overlay.onclick = event => {
    const target = event.target.closest("[data-candidate-index]")
    const candidateIndex = target
      ? Number(target.getAttribute("data-candidate-index"))
      : -1
    setTriggerValue("selected_candidate", candidateIndex)
  }

  status.textContent =
    data.selected_candidate === null
      ? "후보를 선택하면 기준 동전 종류를 지정할 수 있습니다."
      : `선택된 기준 후보: ${data.selected_candidate + 1}번`
}
"""

_DIFF_GAME_HTML = """
<div class="spot-game">
  <div class="spot-instructions" id="spot-instructions" role="status"></div>
  <div class="spot-pair">
    <section>
      <h3>기준 그림 A: 다른 곳을 클릭하세요</h3>
      <div class="spot-frame">
        <img id="spot-target" alt="다른 곳을 찾아 클릭할 기준 그림" />
        <svg id="spot-overlay" role="group" aria-label="차이 위치 선택"></svg>
      </div>
    </section>
    <section>
      <h3>비교 그림 B (정렬됨)</h3>
      <img id="spot-reference" alt="기준 그림과 비교할 정렬된 그림" />
    </section>
  </div>
</div>
"""

_DIFF_GAME_CSS = """
.spot-instructions {
  margin-bottom: 0.5rem;
  color: var(--st-text-color);
}
.spot-pair {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1rem;
}
.spot-pair h3 {
  font-size: 1rem;
  margin: 0 0 0.5rem;
}
.spot-frame {
  position: relative;
}
.spot-frame img,
.spot-pair section > img {
  display: block;
  width: 100%;
  height: auto;
}
#spot-overlay {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  overflow: visible;
  pointer-events: all;
}
.spot-hotspot {
  fill: transparent;
  stroke: transparent;
  stroke-width: 3;
  cursor: pointer;
  pointer-events: all;
}
.spot-hotspot:focus {
  stroke: var(--st-primary-color);
  outline: none;
}
.spot-hotspot.found {
  fill: rgba(0, 128, 0, 0.12);
  stroke: #008000;
}
@media (max-width: 700px) {
  .spot-pair {
    grid-template-columns: 1fr;
  }
}
"""

_DIFF_GAME_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const target = parentElement.querySelector("#spot-target")
  const reference = parentElement.querySelector("#spot-reference")
  const overlay = parentElement.querySelector("#spot-overlay")
  const instructions = parentElement.querySelector("#spot-instructions")
  if (!target || !reference || !overlay || !instructions) return

  target.src = data.image_a
  reference.src = data.image_b
  overlay.setAttribute("viewBox", `0 0 ${data.image_width} ${data.image_height}`)
  while (overlay.firstChild) overlay.removeChild(overlay.firstChild)

  data.regions.forEach((region, index) => {
    const hotspot = document.createElementNS("http://www.w3.org/2000/svg", "rect")
    hotspot.setAttribute("x", String(region.x))
    hotspot.setAttribute("y", String(region.y))
    hotspot.setAttribute("width", String(region.width))
    hotspot.setAttribute("height", String(region.height))
    hotspot.setAttribute(
      "class",
      data.found_regions.includes(index) ? "spot-hotspot found" : "spot-hotspot"
    )
    hotspot.setAttribute("data-region-index", String(index))
    hotspot.setAttribute("tabindex", data.active ? "0" : "-1")
    hotspot.setAttribute("role", "button")
    hotspot.setAttribute("aria-label", `차이 영역 후보 ${index + 1}번`)
    hotspot.setAttribute("aria-disabled", String(!data.active))
    overlay.appendChild(hotspot)
  })

  overlay.onclick = event => {
    if (!data.active) return
    const hotspot = event.target.closest("[data-region-index]")
    if (hotspot) {
      const index = Number(hotspot.getAttribute("data-region-index"))
      const region = data.regions[index]
      setTriggerValue("clicked", {
        x: Math.round(region.x + region.width / 2),
        y: Math.round(region.y + region.height / 2),
      })
    } else {
      const bounds = overlay.getBoundingClientRect()
      const x = Math.round((event.clientX - bounds.left) * data.image_width / bounds.width)
      const y = Math.round((event.clientY - bounds.top) * data.image_height / bounds.height)
      setTriggerValue("clicked", { x, y })
    }
  }

  overlay.onkeydown = event => {
    if (!data.active || (event.key !== "Enter" && event.key !== " ")) return
    const hotspot = event.target.closest("[data-region-index]")
    if (!hotspot) return
    event.preventDefault()
    const index = Number(hotspot.getAttribute("data-region-index"))
    const region = data.regions[index]
    setTriggerValue("clicked", {
      x: Math.round(region.x + region.width / 2),
      y: Math.round(region.y + region.height / 2),
    })
  }

  instructions.textContent = data.instructions
}
"""


def decode_image(image_bytes: bytes) -> Image.Image:
    with Image.open(BytesIO(image_bytes)) as image:
        image.load()
        return image.convert("RGB")


def image_to_data_url(image: Image.Image) -> str:
    image_buffer = BytesIO()
    image.save(image_buffer, format="PNG")
    encoded_image = base64.b64encode(image_buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded_image}"


def show_preview(image_bytes: bytes, caption: str) -> Image.Image | None:
    try:
        image = decode_image(image_bytes)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        st.error(f"이미지를 읽을 수 없습니다. PNG 또는 JPEG 파일을 확인해 주세요. ({exc})")
        return None

    st.image(
        image,
        caption=caption,
        alt="동전 사진 미리보기",
        width="stretch",
    )
    return image


def reset_reference_calibration() -> None:
    st.session_state[REFERENCE_CANDIDATE_KEY] = None
    st.session_state[REFERENCE_COIN_TYPE_KEY] = None


def reset_diff_game() -> None:
    st.session_state[DIFF_GAME_STARTED_AT_KEY] = None
    st.session_state[DIFF_GAME_ACTIVE_KEY] = False
    st.session_state[DIFF_GAME_FOUND_KEY] = []
    st.session_state[DIFF_GAME_FEEDBACK_KEY] = None
    st.session_state[DIFF_GAME_FEEDBACK_KIND_KEY] = None


def load_diff_image_pair(pair: str) -> tuple[Image.Image, Image.Image]:
    if pair not in DIFF_PAIRS:
        raise ValueError(f"지원하지 않는 예제 그림 쌍입니다: {pair}")
    image_a_path = DIFF_IMAGE_DIR / f"{pair}_a.png"
    image_b_path = DIFF_IMAGE_DIR / f"{pair}_b.png"
    return (
        decode_image(image_a_path.read_bytes()),
        decode_image(image_b_path.read_bytes()),
    )


@st.fragment(run_every="250ms")
def render_diff_game_fragment(
    analysis: DiffAnalysis,
    image_a_data_url: str,
    image_b_data_url: str,
    image_width: int,
    image_height: int,
) -> None:
    now = time.monotonic()
    started_at = st.session_state[DIFF_GAME_STARTED_AT_KEY]
    active = bool(st.session_state[DIFF_GAME_ACTIVE_KEY])
    remaining = DIFF_GAME_DURATION_SECONDS

    if active and started_at is not None:
        remaining = max(
            0.0,
            DIFF_GAME_DURATION_SECONDS - (now - started_at),
        )
        if remaining <= 0:
            active = False
            st.session_state[DIFF_GAME_ACTIVE_KEY] = False
            st.session_state[DIFF_GAME_FEEDBACK_KEY] = (
                f"시간 종료! {len(st.session_state[DIFF_GAME_FOUND_KEY])}/"
                f"{len(analysis.regions)}개를 찾았습니다."
            )
            st.session_state[DIFF_GAME_FEEDBACK_KIND_KEY] = "warning"

    found_regions = tuple(st.session_state[DIFF_GAME_FOUND_KEY])
    instructions = (
        "그림 A에서 차이가 있는 곳을 클릭하세요."
        if active
        else "게임 시작을 누르면 60초 동안 차이를 찾습니다."
    )
    click_result = _DIFF_GAME_PICKER(
        key=DIFF_GAME_PICKER_KEY,
        data={
            "image_a": image_a_data_url,
            "image_b": image_b_data_url,
            "image_width": image_width,
            "image_height": image_height,
            "regions": [
                {
                    "x": region.x,
                    "y": region.y,
                    "width": region.width,
                    "height": region.height,
                }
                for region in analysis.regions
            ],
            "found_regions": list(found_regions),
            "active": active,
            "instructions": instructions,
        },
        width="stretch",
        height="content",
        on_clicked_change=lambda: None,
    )
    clicked = click_result.clicked
    if clicked is not None:
        if (
            not isinstance(clicked, dict)
            or type(clicked.get("x")) is not int
            or type(clicked.get("y")) is not int
        ):
            st.session_state[DIFF_GAME_FEEDBACK_KEY] = (
                "클릭 위치를 확인할 수 없습니다. 그림을 다시 눌러 주세요."
            )
            st.session_state[DIFF_GAME_FEEDBACK_KIND_KEY] = "error"
        elif not active:
            st.session_state[DIFF_GAME_FEEDBACK_KEY] = "게임 시간이 끝났습니다."
            st.session_state[DIFF_GAME_FEEDBACK_KIND_KEY] = "warning"
        else:
            result = evaluate_click(
                clicked["x"],
                clicked["y"],
                analysis.regions,
                found_regions,
            )
            if result.outcome == "correct":
                st.session_state[DIFF_GAME_FOUND_KEY] = list(
                    result.found_regions
                )
                if len(result.found_regions) == len(analysis.regions):
                    st.session_state[DIFF_GAME_ACTIVE_KEY] = False
                    st.session_state[DIFF_GAME_FEEDBACK_KEY] = (
                        f"모두 찾았습니다! {len(analysis.regions)}개 정답입니다."
                    )
                else:
                    st.session_state[DIFF_GAME_FEEDBACK_KEY] = "정답입니다!"
                st.session_state[DIFF_GAME_FEEDBACK_KIND_KEY] = "success"
            elif result.outcome == "duplicate":
                st.session_state[DIFF_GAME_FEEDBACK_KEY] = (
                    "이미 찾은 차이입니다. 다른 곳을 찾아보세요."
                )
                st.session_state[DIFF_GAME_FEEDBACK_KIND_KEY] = "warning"
            else:
                st.session_state[DIFF_GAME_FEEDBACK_KEY] = (
                    "여기는 차이가 아닙니다. 다시 찾아보세요."
                )
                st.session_state[DIFF_GAME_FEEDBACK_KIND_KEY] = "error"

    if active and started_at is not None:
        remaining = max(
            0.0,
            DIFF_GAME_DURATION_SECONDS - (time.monotonic() - started_at),
        )
    else:
        remaining = 0.0 if started_at is not None else DIFF_GAME_DURATION_SECONDS
    st.metric("남은 시간", f"{math.ceil(remaining)}초")
    st.progress(
        remaining / DIFF_GAME_DURATION_SECONDS,
        text=(
            f"찾은 차이: {len(st.session_state[DIFF_GAME_FOUND_KEY])}/"
            f"{len(analysis.regions)}"
        ),
    )
    feedback = st.session_state[DIFF_GAME_FEEDBACK_KEY]
    feedback_kind = st.session_state[DIFF_GAME_FEEDBACK_KIND_KEY]
    if feedback is not None:
        if feedback_kind == "success":
            st.success(feedback)
        elif feedback_kind == "warning":
            st.warning(feedback)
        elif feedback_kind == "error":
            st.error(feedback)


st.set_page_config(page_title="한국 동전 합계 인식")
_REFERENCE_COIN_PICKER = st.components.v2.component(
    "reference_coin_picker",
    html=_PICKER_HTML,
    css=_PICKER_CSS,
    js=_PICKER_JS,
)
_DIFF_GAME_PICKER = st.components.v2.component(
    "difference_game_picker",
    html=_DIFF_GAME_HTML,
    css=_DIFF_GAME_CSS,
    js=_DIFF_GAME_JS,
)
st.session_state.setdefault(REFERENCE_CANDIDATE_KEY, None)
st.session_state.setdefault(REFERENCE_COIN_TYPE_KEY, None)
st.session_state.setdefault(DIFF_GAME_STARTED_AT_KEY, None)
st.session_state.setdefault(DIFF_GAME_ACTIVE_KEY, False)
st.session_state.setdefault(DIFF_GAME_FOUND_KEY, [])
st.session_state.setdefault(DIFF_GAME_FEEDBACK_KEY, None)
st.session_state.setdefault(DIFF_GAME_FEEDBACK_KIND_KEY, None)

st.title("한국 동전 합계 인식")
st.caption("동전 사진의 액면별 개수와 합계를 확인하거나 틀린 그림 찾기를 할 수 있습니다.")
st.info("현재 범위는 로컬 실행입니다. 사진은 앱 실행 중 메모리에서만 처리하며 저장하거나 외부로 보내지 않습니다.")

coin_tab, diff_tab = st.tabs(
    ["동전 인식", "틀린 그림 찾기"],
    on_change="rerun",
)

with coin_tab:
    source = st.segmented_control(
        "사진 가져오기",
        options=["예제 사진", "파일 업로드", "카메라 촬영"],
        default="예제 사진",
        key="image_source",
        selection_mode="single",
        required=True,
        width="stretch",
        wrap=True,
        on_change=reset_reference_calibration,
    )

    image: Image.Image | None = None
    if source == "예제 사진":
        if not SAMPLE_IMAGE_DIR.is_dir():
            st.error(f"예제 사진 폴더를 찾을 수 없습니다: {SAMPLE_IMAGE_DIR}")
            st.stop()

        sample_paths = sorted(
            path
            for path in SAMPLE_IMAGE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not sample_paths:
            st.error(f"예제 사진 폴더에 PNG 또는 JPEG 파일이 없습니다: {SAMPLE_IMAGE_DIR}")
            st.stop()

        sample_names = [path.name for path in sample_paths]
        selected_name = st.selectbox(
            "예제 사진 선택",
            sample_names,
            key="sample_image",
            on_change=reset_reference_calibration,
        )
        selected_path = SAMPLE_IMAGE_DIR / selected_name
        try:
            image_bytes = selected_path.read_bytes()
        except OSError as exc:
            st.error(f"예제 사진을 읽을 수 없습니다: {selected_name} ({exc})")
            st.stop()

        image = show_preview(image_bytes, f"예제: {selected_name}")
    elif source == "파일 업로드":
        uploaded_file = st.file_uploader(
            "동전 사진 파일",
            type=["png", "jpg", "jpeg"],
            key="uploaded_image",
            on_change=reset_reference_calibration,
        )
        if uploaded_file is None:
            st.info("PNG 또는 JPEG 사진을 선택해 주세요.")
        else:
            image = show_preview(uploaded_file.getvalue(), "업로드한 사진")
    elif source == "카메라 촬영":
        camera_photo = st.camera_input(
            "동전 사진 촬영",
            key="camera_image",
            on_change=reset_reference_calibration,
        )
        if camera_photo is None:
            st.info("카메라 권한을 허용한 뒤 사진을 촬영해 주세요.")
        else:
            image = show_preview(camera_photo.getvalue(), "카메라 촬영 사진")

    if image is not None:
        detection = detect_coin_candidates(image)
        pixels_per_mm: float | None = None
        st.subheader("조명 보정 및 동전 후보")
        st.caption(f"원형 후보 {len(detection.candidates)}개를 찾았습니다.")
        if not detection.candidates:
            st.warning("원형 후보를 찾지 못했습니다. 동전 전체가 선명하게 보이도록 사진을 다시 확인해 주세요.")
        for index, candidate in enumerate(detection.candidates, start=1):
            if candidate.needs_review:
                reasons = " ".join(candidate.review_reasons)
                st.warning(f"후보 {index}번 확인 필요: {reasons}")

        normalized_column, candidate_column = st.columns(2)
        with normalized_column:
            st.image(
                detection.normalized_luminance,
                caption="조명 편차를 보정한 명암 영상",
                alt="동전 후보 검출을 위해 명암을 보정한 회색조 사진",
                width="stretch",
            )
        with candidate_column:
            st.image(
                detection.annotated_image,
                caption="동전 후보 외곽선",
                alt=f"원형 후보 {len(detection.candidates)}개의 외곽을 표시한 동전 사진",
                width="stretch",
            )

        st.subheader("크기 보정")
        if source == "예제 사진":
            pixels_per_mm = EXAMPLE_PIXELS_PER_MM
            st.metric("예제 배율", f"{EXAMPLE_PIXELS_PER_MM:.2f} px/mm")
            st.caption("합성 예제의 생성 기준인 1mm = 9px를 사용합니다.")
        elif not detection.candidates:
            st.info("보정할 동전 후보가 없습니다. 사진을 바꾸거나 다시 촬영해 주세요.")
        else:
            picker_result = _REFERENCE_COIN_PICKER(
                key=REFERENCE_PICKER_KEY,
                data={
                    "image_data_url": image_to_data_url(image),
                    "image_width": image.width,
                    "image_height": image.height,
                    "candidates": [
                        {
                            "x": candidate.center_x,
                            "y": candidate.center_y,
                            "radius": candidate.radius,
                        }
                        for candidate in detection.candidates
                    ],
                    "selected_candidate": st.session_state[
                        REFERENCE_CANDIDATE_KEY
                    ],
                },
                width="stretch",
                height="content",
                on_selected_candidate_change=lambda: None,
            )
            clicked_candidate = picker_result.selected_candidate
            if clicked_candidate is not None:
                if (
                    isinstance(clicked_candidate, int)
                    and not isinstance(clicked_candidate, bool)
                    and -1 <= clicked_candidate < len(detection.candidates)
                ):
                    st.session_state[REFERENCE_CANDIDATE_KEY] = (
                        clicked_candidate if clicked_candidate >= 0 else None
                    )
                    if clicked_candidate == -1:
                        st.warning("표시된 동전 후보 안쪽을 클릭해 주세요.")
                else:
                    st.session_state[REFERENCE_CANDIDATE_KEY] = None
                    st.error("동전 후보 선택 결과가 올바르지 않습니다. 다시 선택해 주세요.")

            selected_candidate_index = st.session_state[REFERENCE_CANDIDATE_KEY]
            if selected_candidate_index is None:
                st.info("원형 후보 하나를 클릭해 기준 동전으로 지정해 주세요.")
            elif (
                not isinstance(selected_candidate_index, int)
                or isinstance(selected_candidate_index, bool)
                or not 0 <= selected_candidate_index < len(detection.candidates)
            ):
                st.error("선택된 동전 후보가 현재 사진과 일치하지 않습니다. 다시 선택해 주세요.")
                st.session_state[REFERENCE_CANDIDATE_KEY] = None
            else:
                selected_candidate = detection.candidates[selected_candidate_index]
                if selected_candidate.needs_review:
                    st.warning(
                        "이 후보는 가장자리 잘림 또는 다른 동전과의 접촉 가능성이 있어 "
                        "기준 지름으로 사용할 수 없습니다. 다른 동전을 선택해 주세요."
                    )
                else:
                    st.success(f"기준 후보 {selected_candidate_index + 1}번을 선택했습니다.")
                    selected_coin_type = st.selectbox(
                        "기준 동전 종류",
                        options=list(KNOWN_COIN_DIAMETERS_MM),
                        index=None,
                        placeholder="사진에서 선택한 동전의 종류를 고르세요.",
                        key=REFERENCE_COIN_TYPE_KEY,
                    )
                    if selected_coin_type is None:
                        st.info("기준 동전 종류를 선택해야 크기 보정이 완료됩니다.")
                    elif selected_coin_type not in KNOWN_COIN_DIAMETERS_MM:
                        st.error("지원하지 않는 기준 동전 종류입니다. 목록에서 다시 선택해 주세요.")
                    else:
                        try:
                            pixels_per_mm = calculate_pixels_per_mm(
                                pixel_diameter=selected_candidate.radius * 2.0,
                                physical_diameter_mm=KNOWN_COIN_DIAMETERS_MM[
                                    selected_coin_type
                                ],
                            )
                        except ValueError as exc:
                            st.error(f"크기 보정에 실패했습니다: {exc}")
                        else:
                            st.metric("보정 배율", f"{pixels_per_mm:.2f} px/mm")
                            st.caption(
                                f"후보 지름 {selected_candidate.radius * 2}px ÷ "
                                f"{selected_coin_type} 실물 지름 "
                                f"{KNOWN_COIN_DIAMETERS_MM[selected_coin_type]:.2f}mm"
                            )

        if pixels_per_mm is not None:
            classifications = classify_coin_candidates(
                image,
                detection.candidates,
                pixels_per_mm,
            )
            summary = summarize_coin_classifications(
                classifications,
                detected_count=len(detection.candidates),
            )
            st.subheader("액면 분류")
            for index, classification in enumerate(classifications, start=1):
                if classification.denomination is None:
                    reason = classification.review_reason or "분류 결과를 확인해 주세요."
                    st.warning(f"후보 {index}번 미분류: {reason}")
                else:
                    st.write(
                        f"후보 {index}번: {classification.denomination}원 "
                        f"(신뢰도 {classification.confidence:.0%})"
                    )
            denomination_columns = st.columns(4)
            for column, denomination, count in zip(
                denomination_columns,
                (10, 50, 100, 500),
                summary.denomination_counts,
            ):
                column.metric(f"{denomination}원", count)
            summary_columns = st.columns(3)
            summary_columns[0].metric(
                "검출 총 개수",
                summary.detected_count,
            )
            summary_columns[1].metric(
                "미분류",
                summary.unclassified_count,
            )
            summary_columns[2].metric(
                "합계",
                f"{summary.total_won:,}원",
            )
            if summary.unclassified_count:
                st.warning(
                    f"미분류 {summary.unclassified_count}개는 합계에서 제외했습니다. "
                    "실제 합계는 더 클 수 있습니다."
                )
            if detection.candidates:
                st.image(
                    annotate_coin_classifications(
                        image,
                        detection.candidates,
                        classifications,
                    ),
                    caption="액면 분류 결과: 초록색은 분류됨, 주황색 물음표는 미분류",
                    alt="동전 원형 후보 위에 분류 액면 또는 미분류 표시를 겹친 사진",
                    width="stretch",
                )

if diff_tab.open:
    with diff_tab:
        st.subheader("틀린 그림 찾기")
        selected_pair = st.selectbox(
            "예제 그림 쌍",
            options=DIFF_PAIRS,
            key=DIFF_PAIR_KEY,
            on_change=reset_diff_game,
        )
        try:
            image_a, image_b = load_diff_image_pair(selected_pair)
            analysis = analyze_image_pair(image_a, image_b)
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            st.error(f"틀린 그림 예제를 준비하지 못했습니다: {exc}")
        else:
            st.caption(
                f"영상 처리로 차이 {len(analysis.regions)}개를 찾았습니다. "
                f"사진 정렬 신뢰도 {analysis.alignment_score:.1%}."
            )
            if st.button(
                "게임 시작 / 다시 시작",
                key="start_diff_game",
                type="primary",
            ):
                reset_diff_game()
                st.session_state[DIFF_GAME_STARTED_AT_KEY] = time.monotonic()
                st.session_state[DIFF_GAME_ACTIVE_KEY] = True
                st.session_state[DIFF_GAME_FEEDBACK_KEY] = None

            render_diff_game_fragment(
                analysis,
                image_to_data_url(image_a),
                image_to_data_url(analysis.aligned_image_b),
                image_a.width,
                image_a.height,
            )
