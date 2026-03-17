import numpy as np
import mrcfile


def load_mrc(filename: str) -> np.ndarray:
    """
    Load the data in an mrc file into a numpy array.

    Parameters
    ----------
    filename: str, path to mrc file

    Returns
    -------
    np.ndarray, image or volume
    """
    with mrcfile.open(filename, "r", permissive=True) as mrc:
        return mrc.data.copy()


def save_mrc(filename: str, data: np.ndarray, overwrite: bool = True, apix: float = None):
    """
    Save a numpy array to mrc format.

    Parameters
    ----------
    filename: str, save path 
    data: np.ndarray, image or volume
    overwrite: bool, overwrite filename if already exists
    apix: float, pixel size in Angstrom
    """
    if data.dtype != np.dtype("float32"):
        data = data.astype(np.float32)
    with mrcfile.new(filename, overwrite=overwrite) as mrc:
        mrc.set_data(data)
        if apix:
            mrc.voxel_size = apix


def get_voxel_size(filename: str, isotropic: bool = True) -> float:
    """
    Extract voxel size from mrc file.

    Parameters
    ----------
    filename: str, path to mrc file
    isotropic: bool, extract single value assuming isotropic pixel size

    Returns
    -------
    apix: float, pixel size in Angstrom
    """
    apix = mrcfile.mmap(filename).voxel_size.tolist()
    if isotropic:
        return apix[0]
    return apix


def get_dimensions(filename: str) -> tuple:
    """
    Extract image dimensions from mrc header.

    Parameters
    ----------
    filename: str, path to mrc file

    Returns
    -------
    image dimensions
    """
    return mrcfile.mmap(filename).data.shape
