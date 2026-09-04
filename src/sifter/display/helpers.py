import os
import csv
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


def add_export(filepath: str, header: list, row: list):
    """
    Add an entry documenting which classes were exported to which 
    copick particle/user_id/session_id.
    
    Parameters
    ----------
    filepath: str, tab-separated CSV file documenting exports
    header: header describing column values
    row: next entry to add to filepath
    """
    file_exists = os.path.exists(filepath)
    with open(filepath, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)
