import numpy as np
import streamlit as st
from skimage.feature import canny

@st.cache_data
def image_complexity(image: np.ndarray) -> float:
    """
    Fast + stable image complexity estimator.
    Cached for performance in Streamlit.
    """

    # Convert to grayscale (vectorized)
    if len(image.shape) == 3:
        gray = np.mean(image, axis=2)
    else:
        gray = image

    gray = gray.astype(np.float32) / 255.0

    # Edge detection (Canny)
    edges = canny(gray)

    edge_density = np.mean(edges)  # faster than sum/size
    variance = float(np.var(gray))

    # Normalize variance (important for stability)
    variance = variance / 0.1  # scaling factor for better balance

    # Weighted score
    complexity_score = (edge_density * 0.6) + (variance * 0.4)

    return float(complexity_score)