import numpy as np
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

def evaluate(original, reconstructed):

    original = original.astype(np.float32) / 255.0
    reconstructed = reconstructed.astype(np.float32) / 255.0

    mse = mean_squared_error(original, reconstructed)

    psnr = peak_signal_noise_ratio(original, reconstructed, data_range=1.0)

    ssim = structural_similarity(
        original,
        reconstructed,
        channel_axis=2,
        data_range=1.0
    )

    return mse, psnr, ssim