import streamlit as st
from PIL import Image
import numpy as np
import os
import time
import uuid
import glob

from src.pca_compressor import PCACompressor
from src.complexity import image_complexity
from src.metrics import evaluate
from src.quality import get_quality
from src.report import ReportGenerator

# ---------------- CONFIG ----------------
REPORT_DIR = "reports"
IMAGE_DIR = "temp_images"

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

st.set_page_config(page_title="AI Image Compression", layout="wide")
st.title("🚀 AI Image Compression Tool")

# ---------------- INIT ----------------
reporter = ReportGenerator(REPORT_DIR)

@st.cache_resource
def get_compressor(ratio):
    return PCACompressor(ratio)

# ---------------- CLEANUP ----------------
def cleanup_old_files():
    files = glob.glob(f"{IMAGE_DIR}/*.png")
    now = time.time()

    for f in files:
        if os.path.getmtime(f) < now - 3600:  # 1 hour old
            os.remove(f)

cleanup_old_files()

# ---------------- UPLOAD ----------------
uploaded_files = st.file_uploader(
    "Upload Images",
    accept_multiple_files=True,
    type=["png", "jpg", "jpeg"]
)

# ---------------- MAIN ----------------
if uploaded_files:

    for i, uploaded_file in enumerate(uploaded_files):

        st.subheader(f"🖼 Image {i+1}")

        
        # Load image safely
        try:
            image = Image.open(uploaded_file).convert("RGB")
            image = image.resize((128, 128))
            image = np.array(image)

        except Exception as e:
            st.error(f"Error loading image: {e}")
            continue

        with st.spinner("Compressing image..."):

            # Complexity
            score = image_complexity(image)

            if score < 0.02:
                ratio = 0.90
            elif score < 0.05:
                ratio = 0.95
            else:
                ratio = 0.98

            # Compressor
            compressor = get_compressor(ratio)

            compressed, shape = compressor.compress(image)
            result = compressor.reconstruct(compressed, shape)

            # Metrics
            mse, psnr, ssim = evaluate(image, result)
            quality = get_quality(mse, psnr, ssim)
            # Compression statistics
            original_size = image.nbytes / 1024
            compressed_size = compressed.nbytes / 1024

            compression_ratio = (
                (original_size - compressed_size) / original_size
            ) * 100
        # Save images (NOW FIXED: separate folder)
        ts = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"

        orig_path = os.path.join(IMAGE_DIR, f"original_{ts}.png")
        comp_path = os.path.join(IMAGE_DIR, f"compressed_{ts}.png")

        Image.fromarray(image).save(orig_path)
        Image.fromarray(result).save(comp_path)

        # ---------------- UI ----------------
        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Original")

        with col2:
            st.image(result, caption="Compressed")

        # Metrics
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("MSE", f"{mse:.2f}")
        c2.metric("PSNR", f"{psnr:.2f} dB")
        c3.metric("SSIM", f"{ssim:.4f}")
        c4.metric("Compression", f"{compression_ratio:.2f}%")

        # Quality
        if "Excellent" in quality["label"]:
            st.success(quality["label"])
        elif "Good" in quality["label"]:
            st.warning(quality["label"])
        else:
            st.error(quality["label"])

        # ❌ replaced st.divider()
        st.markdown("---")

        # ---------------- PDF ----------------
        if st.button(f"📄 Generate Report {i+1}", key=f"report_btn_{i}"):

            file_path = reporter.generate_pdf(
                mse,
                psnr,
                ssim,
                quality["label"],
                orig_path,
                comp_path,
                i
            )

            with open(file_path, "rb") as f:
                st.download_button(
                    "⬇ Download PDF",
                    f,
                    file_name=os.path.basename(file_path),
                    key=f"download_{i}"
                )

# ---------------- HISTORY ----------------
st.markdown("## 📂 Report History")

with st.expander("📂 View all previous results", expanded=True):

    reports = reporter.get_all_reports()

    if not reports:
        st.info("No reports found.")

    else:
        for r in reports:

            file_path = os.path.join(REPORT_DIR, r)

            col1, col2, col3 = st.columns([3, 1, 1])

            # Report name
            with col1:
                st.write(r)

            # Download button
            with col2:
                with open(file_path, "rb") as f:
                    st.download_button(
                        "⬇ Download",
                        f,
                        file_name=r,
                        key=f"download_{r}"
                    )

            # Delete button
            with col3:

                if st.button("🗑 Delete", key=f"delete_{r}"):

                    success = reporter.delete_report(r)

                    if success:
                        st.success(f"{r} deleted")
                        st.rerun()

                    else:
                        st.error("Delete failed")