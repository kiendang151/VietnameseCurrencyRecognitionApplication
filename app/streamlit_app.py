"""[B] Ứng dụng web Streamlit nhận dạng mệnh giá tiền Việt Nam.

Chạy ứng dụng:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Đảm bảo import được package `src` và `app` dù chạy từ thư mục nào
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.ui_helpers import (  # noqa: E402
    MockPredictor,
    format_quality_warnings,
    format_vnd,
    get_denomination_color,
    list_available_models,
)
from src.data.constants import CLASSES  # noqa: E402
from src.inference.predictor import Predictor  # noqa: E402
from src.preprocessing.quality_check import check_quality  # noqa: E402

st.set_page_config(
    page_title="Nhận dạng tiền Việt Nam",
    page_icon="💵",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.result-card {
    padding: 1.25rem 1.5rem;
    border-radius: 0.75rem;
    border-left: 6px solid var(--accent, #0288D1);
    background-color: rgba(128, 128, 128, 0.08);
    margin-bottom: 1rem;
}
.result-label {
    font-size: 0.9rem;
    opacity: 0.75;
    margin-bottom: 0.25rem;
}
.result-value {
    font-size: 2.1rem;
    font-weight: 700;
    line-height: 1.2;
}
.result-conf {
    font-size: 1rem;
    margin-top: 0.35rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Đang tải mô hình...")
def load_real_predictor(weights_path: str) -> Predictor:
    return Predictor(weights_path=weights_path, device="cpu")


def render_sidebar() -> dict:
    st.sidebar.header("⚙️ Cấu hình")

    models_dir = ROOT_DIR / "models"
    model_files = list_available_models(models_dir)

    if model_files:
        model_options = [p.name for p in model_files]
        selected_name = st.sidebar.selectbox("Chọn checkpoint mô hình", model_options)
        selected_path: Path | None = models_dir / selected_name
        use_mock = st.sidebar.checkbox("Chế độ mô phỏng (không dùng weights)", value=False)
    else:
        st.sidebar.info(
            "Chưa tìm thấy file `.pt` trong thư mục `models/`. "
            "Ứng dụng đang chạy ở **chế độ mô phỏng** để xem trước giao diện."
        )
        selected_path = None
        use_mock = True

    reject_threshold = st.sidebar.slider(
        "Ngưỡng độ tin cậy tối thiểu",
        min_value=0.30,
        max_value=0.95,
        value=0.60,
        step=0.05,
        help="Nếu xác suất cao nhất thấp hơn ngưỡng này, hệ thống sẽ cảnh báo không chắc chắn.",
    )
    use_tta = st.sidebar.checkbox(
        "Bật TTA (xoay 0° / 180°)",
        value=False,
        help="Trung bình xác suất trên ảnh gốc và ảnh xoay 180° (không lật gương).",
    )

    enable_quality = st.sidebar.checkbox("Kiểm tra chất lượng ảnh (mờ / sáng)", value=True)
    blur_thresh, dark_thresh, bright_thresh = 100.0, 40.0, 230.0
    if enable_quality:
        with st.sidebar.expander("Tùy chỉnh ngưỡng chất lượng"):
            blur_thresh = st.slider("Ngưỡng độ nét (Laplacian)", 20.0, 300.0, 100.0, 10.0)
            dark_thresh = st.slider("Ngưỡng tối tối thiểu", 10.0, 100.0, 40.0, 5.0)
            bright_thresh = st.slider("Ngưỡng lóa tối đa", 180.0, 250.0, 230.0, 5.0)

    st.sidebar.divider()
    st.sidebar.caption("**9 mệnh giá hỗ trợ:**")
    st.sidebar.caption(" · ".join(format_vnd(c).replace(" VNĐ", "") for c in CLASSES) + " VNĐ")

    return {
        "weights_path": selected_path,
        "use_mock": use_mock,
        "reject_threshold": reject_threshold,
        "use_tta": use_tta,
        "enable_quality": enable_quality,
        "blur_thresh": blur_thresh,
        "dark_thresh": dark_thresh,
        "bright_thresh": bright_thresh,
    }


def render_quality_section(image: np.ndarray, cfg: dict) -> dict | None:
    if not cfg["enable_quality"]:
        return None

    quality = check_quality(
        image,
        blur_thresh=cfg["blur_thresh"],
        dark_thresh=cfg["dark_thresh"],
        bright_thresh=cfg["bright_thresh"],
    )

    q1, q2 = st.columns(2)
    q1.metric("Độ nét (Laplacian)", f"{quality['blur_score']:.1f}")
    q2.metric("Độ sáng trung bình", f"{quality['brightness']:.1f} / 255")

    if quality["ok"]:
        st.success("Chất lượng ảnh đạt yêu cầu.")
    else:
        warnings = format_quality_warnings(quality["issues"])
        st.warning("**Cảnh báo chất lượng ảnh:**\n- " + "\n- ".join(warnings))
    return quality


def run_prediction(image: np.ndarray, cfg: dict) -> tuple[dict | None, str | None]:
    """Chạy suy luận bằng model thật hoặc mô phỏng. Trả về (result, notice_msg)."""
    if cfg["use_mock"] or cfg["weights_path"] is None:
        predictor = MockPredictor(reject_threshold=cfg["reject_threshold"])
        return predictor.predict(image), "Đang hiển thị kết quả **mô phỏng** (chưa nạp model thật)."

    try:
        predictor = load_real_predictor(str(cfg["weights_path"]))
        predictor.reject_threshold = cfg["reject_threshold"]
        return predictor.predict(image, use_tta=cfg["use_tta"]), None
    except NotImplementedError:
        predictor = MockPredictor(reject_threshold=cfg["reject_threshold"])
        return (
            predictor.predict(image),
            "`Predictor.predict()` chưa được hoàn thiện nên tạm dùng chế độ **mô phỏng**.",
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Không thể chạy mô hình `{cfg['weights_path'].name}`: {exc}")
        return None, None


def render_result_section(result: dict, notice: str | None) -> None:
    if notice:
        st.info(notice)

    label = str(result["label"])
    conf = float(result["confidence"])
    is_uncertain = bool(result.get("is_uncertain", False))
    accent = "#F57C00" if is_uncertain else get_denomination_color(label)
    display_value = "Không chắc chắn" if is_uncertain else format_vnd(label)

    st.markdown(
        f"""
        <div class="result-card" style="--accent: {accent};">
            <div class="result-label">Mệnh giá dự đoán</div>
            <div class="result-value">{display_value}</div>
            <div class="result-conf">Độ tin cậy: <strong>{conf * 100:.1f}%</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(conf, 0.0), 1.0))

    if is_uncertain:
        st.warning(
            f"Dự đoán cao nhất là **{format_vnd(label)}** ({conf * 100:.1f}%), "
            "nhưng thấp hơn ngưỡng tin cậy. Vui lòng chụp lại rõ hơn hoặc kiểm tra lại ảnh."
        )

    st.subheader("Top-3 mệnh giá khả dĩ")
    top3 = result.get("top3", [])
    if top3:
        df_top3 = pd.DataFrame(
            [
                {
                    "Mệnh giá": format_vnd(lbl),
                    "Xác suất (%)": round(float(prob) * 100, 2),
                }
                for lbl, prob in top3
            ]
        )
        st.bar_chart(df_top3.set_index("Mệnh giá"), horizontal=True)
        st.dataframe(df_top3, use_container_width=True, hide_index=True)

    cam_img = result.get("cam")
    with st.expander("Vùng mô hình tập trung (Grad-CAM)", expanded=cam_img is not None):
        if cam_img is not None:
            st.image(cam_img, caption="Bản đồ nhiệt Grad-CAM", use_container_width=True)
        else:
            st.caption("Grad-CAM sẽ được hiển thị tại đây sau khi tích hợp module đánh giá.")


def main() -> None:
    st.title("💵 Nhận dạng mệnh giá tiền Việt Nam")
    st.caption(
        "Tải ảnh lên hoặc chụp trực tiếp một tờ tiền Việt Nam để kiểm tra chất lượng ảnh "
        "và dự đoán mệnh giá."
    )

    cfg = render_sidebar()

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("1. Ảnh đầu vào")
        source = st.radio(
            "Chọn nguồn ảnh",
            ["Tải ảnh lên", "Chụp từ camera"],
            horizontal=True,
        )
        uploaded_file = (
            st.file_uploader(
                "Chọn ảnh tờ tiền (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if source == "Tải ảnh lên"
            else st.camera_input("Chụp ảnh tờ tiền")
        )

        image_rgb: np.ndarray | None = None
        if uploaded_file is not None:
            pil_img = Image.open(uploaded_file).convert("RGB")
            image_rgb = np.array(pil_img)
            st.image(
                image_rgb,
                caption=f"Ảnh đầu vào ({pil_img.width} × {pil_img.height} px)",
                use_container_width=True,
            )
            render_quality_section(image_rgb, cfg)
        else:
            st.info("Hãy tải lên một bức ảnh hoặc chụp từ camera để bắt đầu nhận dạng.")

    with col_right:
        st.subheader("2. Kết quả nhận dạng")
        if image_rgb is not None:
            with st.spinner("Đang phân tích ảnh..."):
                result, notice = run_prediction(image_rgb, cfg)
            if result is not None:
                render_result_section(result, notice)
        else:
            st.markdown(
                """
                **Hướng dẫn chụp ảnh cho độ chính xác cao:**
                - Đặt **1 tờ tiền** phẳng trên nền tương phản, đủ ánh sáng.
                - Tránh ánh đèn chiếu trực tiếp gây lóa trên bề mặt tiền polymer.
                - Giữ chắc điện thoại/camera để chữ số mệnh giá không bị nhòe.
                """
            )


if __name__ == "__main__":
    main()
