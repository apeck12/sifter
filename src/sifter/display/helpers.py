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


def plot_reliability_hist2d(picks, title: str = None, ctol: float = None, rtol: float = None):
    """
    2D histogram (log color scale) of per-particle coordinate discrepancy
    against orientation discrepancy, as computed across refinement runs.

    Parameters
    ----------
    picks: DataFrame with cerror (Angstrom) and rerror (degrees) columns
    title: optional figure title
    ctol, rtol: if given, dashed lines mark the selection thresholds

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, ax = plt.subplots(figsize=(4, 4))
    H, xedges, yedges = np.histogram2d(picks.rerror.values, picks.cerror.values, bins=100)
    ax.pcolormesh(yedges, xedges, H, cmap='coolwarm', norm=LogNorm())
    if ctol is not None:
        ax.axvline(ctol, color='black', linestyle='--', linewidth=1)
    if rtol is not None:
        ax.axhline(rtol, color='black', linestyle='--', linewidth=1)

    ax.set_xlabel("Coordinate discrepancy (Å)", fontsize=12)
    ax.set_ylabel(r"Orientation discrepancy ($^{\circ}$)", fontsize=12)
    ax.set_xlim(picks.cerror.values.min(), picks.cerror.values.max())
    ax.set_ylim(picks.rerror.values.min(), picks.rerror.values.max())
    if title is not None:
        ax.set_title(title)

    fig.tight_layout()
    plt.close(fig)
    return fig
