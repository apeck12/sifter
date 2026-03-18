import numpy as np
import scipy.ndimage


def get_subvolume(
    coord: np.ndarray,
    volume: np.ndarray,
    shape: np.ndarray | tuple[int, int, int],
) -> np.ndarray:
    """
    Retrieve a subvolume centered on the specified coordinates
    of the given extraction shape. If the

    Parameters
    ----------
    coord: coordinates center of subvolume in pixels
    volume: volume to extract from
    shape: subvolume shape in pixels

    Returns
    -------
    extracted subvolume
    """
    c = coord.astype(int)
    xstart, xend = c[2] - int(shape[2] / 2), c[2] + int(shape[2] / 2)
    ystart, yend = c[1] - int(shape[1] / 2), c[1] + int(shape[1] / 2)
    zstart, zend = c[0] - int(shape[0] / 2), c[0] + int(shape[0] / 2)

    xstart = max(0, xstart)
    ystart = max(0, ystart)
    zstart = max(0, zstart)

    xend = min(xend, volume.shape[0])
    yend = min(yend, volume.shape[1])
    zend = min(zend, volume.shape[2])

    subvolume = volume[xstart:xend, ystart:yend, zstart:zend]

    delta = shape[::-1] - np.array(subvolume.shape)
    if np.sum(np.abs(delta)) == 0:
        return subvolume

    else:
        fill_volume = np.random.normal(
            loc=np.abs(subvolume.mean()),
            scale=10 * subvolume.std(),
            size=shape[::-1],
        )

        xs, ys, zs = 0, 0, 0
        ze, ye, xe = shape

        if delta[0] != 0:
            if xstart == 0:
                xs = delta[0]
            else:
                xe -= delta[0]

        if delta[1] != 0:
            if ystart == 0:
                ys = delta[1]
            else:
                ye -= delta[1]

        if delta[2] != 0:
            if zstart == 0:
                zs = delta[2]
            else:
                ze -= delta[2]

        fill_volume[xs:xe, ys:ye, zs:ze] = subvolume
        fill_volume = scipy.ndimage.gaussian_filter(
            fill_volume,
            sigma=2,
        )
        fill_volume[xs:xe, ys:ye, zs:ze] = subvolume

        return fill_volume


def tilt_subvolume(
    subvolume: np.ndarray,
    angle: float,
    extract_shape: np.ndarray | tuple[int, int, int],
) -> np.ndarray:
    """
    Tilt a subvolume along the tilt axis by the specified
    angle. Crop the tilted subvolume along the x-axis to
    the target shape. Vaccuum regions that enter the field
    of view are set to zero.

    Parameters
    ----------
    subvolume: subvolume to tilt
    angle: tilt angle in degrees
    extract_shape: target subvolume shape

    Returns
    -------
    tilted_subvolume of correct xy dimensions
    """
    subvolume_rot = scipy.ndimage.rotate(
        subvolume,
        angle,
        axes=(0, 2),
        reshape=True,
        order=1,
        mode="constant",
        cval=0,
    )

    mdpt = int(subvolume_rot.shape[2] / 2)
    hdim = int(extract_shape[0] / 2)

    return subvolume_rot[:, :, mdpt - hdim : mdpt + hdim]


def render_even(shape: np.ndarray) -> np.ndarray:
    """
    Force all even dimensions for a volume's shape
    array by reducing any odd dimensions by 1 pixel.

    Parameters
    ----------
    shape: volume shape in pixels

    Returns
    -------
    shape: shape of all even dimensions
    """
    odd_dims = np.where(shape.astype(int) % 2)[0]
    if len(odd_dims) > 0:
        shape[odd_dims] -= 1
    return shape
