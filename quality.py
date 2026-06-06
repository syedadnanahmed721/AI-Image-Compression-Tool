def get_quality(mse, psnr, ssim):

    # More realistic for PCA compression
    if ssim >= 0.85 and psnr >= 30:
        label = "🟢 Excellent"
    elif ssim >= 0.70 and psnr >= 25:
        label = "🟡 Good"
    else:
        label = "🔴 Acceptable / Low Quality"

    return {
        "label": label,
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim
    }