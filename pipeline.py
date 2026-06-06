from src.complexity import image_complexity
from pca_compressor import PCACompressor
from src.metrics import evaluate

class CompressionPipeline:

    def __init__(self):
        self.compressor = None
        self.ratio = None

    def process(self, image):

        # 1. complexity
        score = image_complexity(image)

        # 2. adaptive decision
        if score < 0.3:
            ratio = 0.90
        elif score < 0.6:
            ratio = 0.95
        else:
            ratio = 0.98

        self.ratio = ratio

        # 3. PCA compression
        self.compressor = PCACompressor(ratio)

        compressed, shape = self.compressor.compress(image)
        reconstructed = self.compressor.reconstruct(compressed, shape)

        # 4. metrics
        mse, psnr, ssim = evaluate(image, reconstructed)

        return {
            "compressed": reconstructed,
            "score": score,
            "ratio": ratio,
            "mse": mse,
            "psnr": psnr,
            "ssim": ssim,
            "components": self.compressor.get_components_used()
        }