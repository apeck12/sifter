import pytest
import numpy as np
from scipy.spatial.transform import Rotation as R
from sifter.particle.rotation import (
    geodesic_distance_SO3_matrix,
    geodesic_distance_SO3_euler,
    rodrigues_rotation,
    geodesic_distance_SO3_euler_batch,
    geodesic_distance_SO3_matrix_batch,
    geodesic_midpoint_pairs,
)

def test_geodesic_distance_SO3_matrix_symmetry():
    """ Verfiy that d(R1,R2)=d(R2,R1). """
    R1 = R.random().as_matrix()
    R2 = R.random().as_matrix()
    assert geodesic_distance_SO3_matrix(R1, R2) == geodesic_distance_SO3_matrix(R2, R1)

@pytest.mark.parametrize("theta", [0.0, 90.0, 180.0, np.random.uniform()*180.])
def test_geodesic_distance_SO3_matrix_angle(theta):
    R1 = np.eye(3)
    R2 = rodrigues_rotation([1,0,0], np.deg2rad(theta))
    assert np.isclose(geodesic_distance_SO3_matrix(R1, R2), theta)

def test_geodesic_distance_SO3_euler_symmetry():
    """ Verfiy that d(R1,R2)=d(R2,R1). """
    e1 = R.random().as_euler("ZYZ", degrees=True)
    e2 = R.random().as_euler("ZYZ", degrees=True)
    assert geodesic_distance_SO3_euler(e1, e2) == geodesic_distance_SO3_euler(e2, e1)
    assert 0.0 <= geodesic_distance_SO3_euler(e1, e2) <= 180 + 1e-3
    
@pytest.mark.parametrize(
    "e1,e2,expected",
    [([0.0, 0.0, 0.0], [90.0, 0.0, 0.0], 90.0), # identity vs 90° about z
     ([0.0, 0.0, 0.0], [180.0, 0.0, 0.0], 180.0), # identity vs 180° about z
     ([0.0, 0.0, 0.0], [0.0, 90.0, 0.0], 90.0), # pure y rotation represented with a=0,c=0,b=angle
    ],
)
def test_geodesic_distance_SO3_euler_known(e1, e2, expected):
    theta = geodesic_distance_SO3_euler(e1, e2)
    assert np.isclose(theta, expected)

def test_geodesic_distance_SO3_euler_randomy():
    theta = np.random.uniform()*180.
    e1 = [0.0, 0.0, 0.0]
    e2 = [0.0, theta, 0.0]
    assert np.isclose(theta, geodesic_distance_SO3_euler(e1, e2))

def test_geodesic_distance_SO3_matrix_batch():
    """
    Test the batched version of geodesic distance calculation from matrices.
    """
    R1 = R.random(3).as_matrix()
    R2 = R.random(3).as_matrix()
    ref = np.array([geodesic_distance_SO3_matrix(R1[i], R2[i]) for i in range(3)])
    test = geodesic_distance_SO3_matrix_batch(R1, R2)
    assert np.allclose(test, ref)

def test_geodesic_distance_so3_euler_batch():
    """
    Test the batched version of geodesic distance calculation from matrices.
    """
    e1 = R.random(3).as_euler("ZYZ", degrees=True)
    e2 = R.random(3).as_euler("ZYZ", degrees=True)
    ref = np.array([geodesic_distance_SO3_euler(e1[i], e2[i]) for i in range(3)])
    test = geodesic_distance_SO3_euler_batch(e1, e2)
    assert np.allclose(test, ref)

def test_geodesic_midpoint_pairs():
    """
    Test calculation of mean rotation matrix.
    """
    R1 = R.random(3).as_matrix()
    R2 = R.random(3).as_matrix()
    
    ref = [R.from_matrix(np.array((R1[i], R2[i]))).mean() for i in range(3)]
    test = geodesic_midpoint_pairs(R1, R2)
    assert [np.allclose(ref[i].as_matrix(), test[i]) for i in range(3)]

def test_geodesic_distance_SO3_euler_batch_single_orientation():
    """A single (3,) Euler angle is accepted and treated as a batch of one,
    rather than raising an opaque einsum error from the (3,3) matrix."""
    e1 = R.random(random_state=30).inv().as_euler("ZYZ", degrees=True)
    e2 = R.random(random_state=31).inv().as_euler("ZYZ", degrees=True)

    d = geodesic_distance_SO3_euler_batch(e1, e2)
    assert d.shape == (1,)
    np.testing.assert_allclose(d, geodesic_distance_SO3_euler_batch(e1[None], e2[None]))
    np.testing.assert_allclose(d[0], geodesic_distance_SO3_euler(e1, e2), atol=1e-8)

    d, avg = geodesic_distance_SO3_euler_batch(e1, e2, return_average=True)
    assert avg.shape == (1, 3)
    np.testing.assert_allclose(
        geodesic_distance_SO3_euler_batch(avg, e1), d / 2.0, atol=1e-6
    )
