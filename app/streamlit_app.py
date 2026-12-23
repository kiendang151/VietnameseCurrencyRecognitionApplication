"""[B] Web app Streamlit (bắt đầu từ tuần 5).

Chạy: streamlit run app/streamlit_app.py
"""

import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Nhận dạng tiền Việt Nam", page_icon="💵")
st.title("💵 Nhận dạng mệnh giá tiền Việt Nam")

source = st.radio("Nguồn ảnh", ["Tải ảnh lên", "Chụp từ camera"], horizontal=True)
file = (
    st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png"])
    if source == "Tải ảnh lên"
    else st.camera_input("Chụp ảnh tờ tiền")
)

if file is not None:
    image = np.array(Image.open(file).convert("RGB"))
    st.image(image, caption="Ảnh đầu vào", use_container_width=True)
    st.info("TODO(B): gọi Predictor.predict(image) và hiển thị kết quả.")
