import numpy as np
from scipy.spatial.transform import Rotation


def rodrigues_rotation(axis: np.ndarray, theta: float) -> np.ndarray:
    """
    Rodrigues' rotation formula to generate a rotation
    matrix based on a rotation of theta about axis.

    Parameters
    ----------
    axis : rotation axis
    theta : rotation angle in radians.

    Returns
    -------
    R : rotation matrix in SO(3).
    """
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    rotvec = axis / norm * theta
    return Rotation.from_rotvec(rotvec).as_matrix()


def geodesic_distance_SO3_matrix(R1: np.ndarray, R2: np.ndarray, in_degrees: bool=True) -> np.ndarray:
    """
    Geodesic distance on SO(3) between two rotation matrices.
    
    Parameters
    ----------
    R1: first rotation matrix
    R2: second rotation matrix
    in_degrees: if True, return theta in degrees
    
    Returns
    -------
    theta: geodesic distance between two matrices
    """
    R_rel = np.matmul(R2, R1.T)
    cos_theta = (np.trace(R_rel) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if in_degrees:
        return np.rad2deg(theta)
    return theta


def geodesic_distance_SO3_euler(e1: np.ndarray, e2: np.ndarray, in_degrees: bool=True):
    """
    Geodesic distance on SO(3) between two Euler angles provided
    in intrinsic ZYZ convention and degrees. 
    
    Parameters
    ----------
    e1: first Euler angle
    e2: second Euler angle
    in_degrees: if True, return theta in degrees
    
    Returns
    -------
    geodesic distance between two Euler angles
    """
    order = "xyz"
    MATRIX_TRANSFORM = {"xyz": lambda x: x, "zyx": np.flip}
    matrix_transform = MATRIX_TRANSFORM[order]
    
    R1 = matrix_transform(Rotation.from_euler(angles=e1, seq="ZYZ", degrees=True).inv().as_matrix())
    R2 = matrix_transform(Rotation.from_euler(angles=e2, seq="ZYZ", degrees=True).inv().as_matrix())
    return geodesic_distance_SO3_matrix(R1, R2, in_degrees=in_degrees)


def euler_to_matrix_batch(eulers: np.ndarray) -> np.ndarray:
    """
    Convert a set of Euler angles in intrinsic ZYZ convention
    and degrees to rotation matrices. 
    
    Parameters
    ----------
    eulers: Euler angles in degrees and intrinsic ZYZ, shape (N, 3, 3) 
    
    Returns
    -------
    rotation matrices of shape (N, 3, 3)
    """
    order = "xyz"
    MATRIX_TRANSFORM = {
        "xyz": lambda x: x,
        # flip rows and columns (last two dims only)
        "zyx": lambda x: np.flip(x, axis=(-2, -1)),
    }
    matrix_transform = MATRIX_TRANSFORM[order]
    return matrix_transform(Rotation.from_euler('ZYZ', eulers, degrees=True).inv().as_matrix())


def geodesic_distance_so3_matrix_batch(R1, R2, eps=1e-7, in_degrees: bool=True):
    """
    Parallel geodesic distance between rotation matrices on SO(3).

    Parameters
    ----------
    R1: (..., 3, 3) array of rotation matrices
    R2: (..., 3, 3) array of rotation matrices (broadcastable to R1)
    eps: numerical safety margin for arccos domain
    in_degrees: if True, return theta in degrees

    Returns
    -------
    d: (...) array of geodesic distances (radians)
    """
    # Relative rotation: R = R1^T R2
    R0 = np.einsum("...ji,...jk->...ik", R1, R2)

    # trace of relative rotation
    tr = np.einsum("...ii->...", R0)

    # cos(theta) = (tr - 1) / 2
    cos_theta = (tr - 1.0) * 0.5

    # clip for numerical stability (slightly inside [-1, 1])
    #cos_theta = np.clip(cos_theta, -1.0 + eps, 1.0 - eps)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    
    if in_degrees:
        return np.rad2deg(theta)
    return theta


def geodesic_distance_SO3_euler_batch(e1: np.ndarray, e2: np.ndarray, in_degrees: bool=True):
    """
    Geodesic distance on SO(3) between two Euler angles provided
    in intrinsic ZYZ convention and degrees. 
    
    Parameters
    ----------
    e1: (N, 3) array of Euler angles
    e2: (N, 3) array of Euler angles
    in_degrees: if True, return theta in degrees
    
    Returns
    -------
    geodesic distance between two Euler angles
    """
    R1 = euler_to_matrix_batch(e1)
    R2 = euler_to_matrix_batch(e2)
    return geodesic_distance_so3_matrix_batch(R1, R2, in_degrees=in_degrees)


def geodesic_midpoint_pairs(R1, R2):
    """
    Geodesic (shortest-path) midpoint for paired rotations.

    Parameters
    ----------
    R1: rotation matrices of shape (N,3,3)
    R2: rotation matrices of shape (N,3,3) 
    
    Returns
    -------
    midpoint rotation matrices of shape (N,3,3)
    """
    # Relative rotation taking R1 -> R2
    rel = Rotation.from_matrix(np.swapaxes(R1, 1, 2) @ R2)

    # Halfway along the geodesic (principal / shortest path)
    half = Rotation.from_rotvec(0.5 * rel.as_rotvec())

    # Midpoint in global frame
    return (Rotation.from_matrix(R1) * half).as_matrix()
