import numpy as np
from PIL import Image


def normalize_to_uint8(img: np.ndarray, p_low=0.5, p_high=99.5) -> np.ndarray:
    """ 
    Contrast-stretch a single 2D image to uint8 for display.
    """
    img = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(img, [p_low, p_high])
    if hi <= lo:
        lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        return np.zeros(img.shape, dtype=np.uint8)
    img = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    return (img * 255).astype(np.uint8)


def to_pil(img2d: np.ndarray) -> Image.Image:
    """
    Convert a numpy array to a PIL Image object since gradio
    is optimized for the latter. L mode for greyscale images.
    """
    return Image.fromarray(normalize_to_uint8(img2d), mode="L")
