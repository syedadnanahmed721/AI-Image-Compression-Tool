import streamlit as st
import numpy as np
from PIL import Image
from src.pipeline import CompressionPipeline

st.set_page_config(page_title="AI Image Compressor", layout="wide")

st.title("AI-Based Adaptive Image Compression Tool")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:

    # safe image loading
    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize((128, 128))
    image = np.array(image)

    pipeline = CompressionPipeline()

    result = pipeline.process(image)

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Original")

    with col2:
        st.image(result["compressed"], caption="Compressed")

    st.subheader("📊 Results")

    st.write(f"Complexity Score: {result['score']:.4f}")
    st.write(f"Compression Ratio: {result['ratio']}")
    st.write(f"Components Used: {result['components']}")

    st.write(f"MSE: {result['mse']:.2f}")
    st.write(f"PSNR: {result['psnr']:.2f}")
    st.write(f"SSIM: {result['ssim']:.4f}")