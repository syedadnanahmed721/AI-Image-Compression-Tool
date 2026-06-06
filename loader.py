from PIL import Image
import numpy as np

def load_image(path, size=(128, 128)):

    try:
        img = Image.open(path)
        img = img.convert("RGB")   # RGB SUPPORT
        img = img.resize(size)

        img_array = np.array(img)

        return img_array

    except Exception as e:
        print("Error loading image:", e)
        return None