import streamlit as st
import numpy as np
from PIL import Image
import cv2
from face_processing import FaceProcessor

# 配置页面
st.set_page_config(page_title="人脸检测与识别系统", page_icon="👤")

# 缓存加载模型（避免重复加载）
@st.cache_resource
def get_processor():
    return FaceProcessor(known_faces_dir="./data/known_faces")

proc = get_processor()

# 页面标题
st.title("👤 人脸检测与识别系统")

# 上传图片组件
upload = st.file_uploader("上传图片", type=["jpg", "jpeg", "png"])

if upload is not None:
    # 读取并转换图片
    img = Image.open(upload).convert("RGB")
    img_np = np.array(img)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    with st.spinner("正在检测..."):
        # 检测人脸位置
        locs = proc.detect_faces(img_np)
        # 编码人脸
        encs = proc.encode_faces(img_np, locs)
        # 识别人脸
        names = proc.recognize(encs)
        # 绘制框和名字
        result = proc.draw_boxes(img_bgr, locs, names)
        # 转回 RGB 用于显示
        result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

    # 显示结果
    st.image(result_rgb, caption="检测结果", use_column_width=True)