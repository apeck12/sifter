import numpy as np
import pandas as pd
from sifter.particle.select import (
    omit_edge_particles,
    select_reliable_particles,
)

def test_omit_edge_particles_interior():
    """
    Check that particles within the bounds are retained.
    """
    rng = np.random.default_rng()
    df = pd.DataFrame({
        "x": rng.integers(15,85, size=(10)),
        "y": rng.integers(15,85, size=(10)),
        "z": rng.integers(15,85, size=(10)),
    })

    out = omit_edge_particles(
        df=df,
        diameter=10.0,
        x=100, y=100, z=100,
        pixel_size=1.0,
    )

    assert len(out) == len(df)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), df)
    
def test_omit_edge_particles_border():
    """
    Check that particles too close to the border or out of bounds
    are excluded.
    """
    df = pd.DataFrame({
        "x": [-2, 5, 95, 60, 50, 110],
        "y": [50, 5, 50, 2, 50, 30],
        "z": [50, 95, 50, 98, 92, 30],
    })
    out = omit_edge_particles(
            df=df,
            diameter=10.0,
            x=100, y=100, z=100,
            pixel_size=1.0,
        )
    assert out.empty
    
def test_omit_edge_particles_pixelsize():
    """
    Check that pixel size scales volume dimensions.
    """
    df = pd.DataFrame({
            "x": [5.0, 25.0, 50.0, 60.0],
            "y": [25.0, 25.0, 50.0, 96.0],
            "z": [25.0, 25.0, 20.0, 40.0],
    })
    expected = df.iloc[1:3].reset_index(drop=True)
    out = omit_edge_particles(
                df=df,
                diameter=10.0,
                x=10, y=10, z=10,
                pixel_size=10.0,
    )
    pd.testing.assert_frame_equal(expected, out.reset_index(drop=True))

def test_select_reliable_particles():
    """
    Check that selected particles have errors within thresholds.
    """
    ctol = 20
    rtol = 20
    df = pd.DataFrame({
        "x": np.random.uniform(low=0.0, high=100.0, size=(50)),
        "y": np.random.uniform(low=0.0, high=100.0, size=(50)),
        "z": np.random.uniform(low=0.0, high=100.0, size=(50)),
        "cerror": np.random.uniform(low=0.0, high=100.0, size=(50)),
        "rerror": np.random.uniform(low=0.0, high=180.0, size=(50)),
    })
    df_sel = select_reliable_particles(df, ctol=ctol, rtol=rtol)

    np.testing.assert_array_less(df_sel.cerror.values, ctol)
    condition = (df_sel.rerror.values < rtol) | (180 - df_sel.rerror.values < rtol) 
    assert np.all(condition)
    
    # check symmetry flag
    df = pd.DataFrame({
        "x": np.random.uniform(low=0.0, high=100.0, size=(50)),
        "y": np.random.uniform(low=0.0, high=100.0, size=(50)),
        "z": np.random.uniform(low=0.0, high=100.0, size=(50)),
        "cerror": np.random.uniform(low=0.0, high=100.0, size=(50)),
        "rerror": np.random.uniform(low=0.0, high=180.0, size=(50)),
    })
    df_sel = select_reliable_particles(df, ctol=ctol, rtol=rtol, symmetry=90)

    np.testing.assert_array_less(df_sel.cerror.values, ctol)
    condition = (df_sel.rerror.values < rtol) | (180 - df_sel.rerror.values < rtol) |  (np.abs(df_sel.rerror.values - 90) < rtol)
    assert np.all(condition)
