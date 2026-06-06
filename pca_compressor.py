from sklearn.decomposition import PCA
import numpy as np
import joblib

class PCACompressor:

    def __init__(self, variance_ratio=0.95):
        self.variance_ratio = variance_ratio
        self.pca = PCA(n_components=variance_ratio)
        self.is_fitted = False

    def fit(self, images):
        """
        Train PCA on dataset (NOT single image)
        images shape: (N, H, W, C)
        """

        n, h, w, c = images.shape
        data = images.reshape(n, h * w, c)

        # normalize
        data = data / 255.0

        self.pca.fit(data.reshape(-1, c))
        self.is_fitted = True

        return self

    def compress(self, image):

        if not self.is_fitted:
            self.fit(image[np.newaxis, ...])

        h, w, c = image.shape
        data = image.reshape(h * w, c) / 255.0

        compressed = self.pca.transform(data)

        return compressed, (h, w, c)

    def reconstruct(self, compressed, shape):

        reconstructed = self.pca.inverse_transform(compressed)

        h, w, c = shape
        reconstructed = reconstructed.reshape(h, w, c)

        reconstructed = np.clip(reconstructed * 255, 0, 255)

        return reconstructed.astype(np.uint8)

    def get_components_used(self):
        return self.pca.n_components_

    def explained_variance(self):
        return np.sum(self.pca.explained_variance_ratio_)

    def save_model(self, path="pca_model.pkl"):
        joblib.dump(self.pca, path)

    def load_model(self, path="pca_model.pkl"):
        self.pca = joblib.load(path)
        self.is_fitted = True