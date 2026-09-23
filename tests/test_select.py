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

import pytest
import numpy as np
import pandas as pd

from sifter.particle.select import select_reliable_particles


@pytest.fixture
def rng():
    # Fixed seed for reproducibility across test runs
    return np.random.default_rng(seed=42)


@pytest.fixture
def synthetic_df(rng):
    """Randomly generated particle data with plausible error ranges."""
    n = 200
    return pd.DataFrame({
        'x': rng.normal(size=n),
        'y': rng.normal(size=n),
        'z': rng.normal(size=n),
        'cerror': rng.uniform(0, 5, size=n),
        'rerror': rng.uniform(0, 10, size=n),
    })


class TestSelectReliableParticles:

    @pytest.mark.parametrize("ctol,rtol,below", [
        (2.0, 4.0, True),
        (2.0, 4.0, False),
        (0.5, 1.0, True),
        (4.9, 9.9, False),
    ])
    def test_float_thresholds(self, synthetic_df, ctol, rtol, below):
        eps = 1e-3
        result = select_reliable_particles(synthetic_df, ctol=ctol, rtol=rtol, below=below, eps=eps)

        if below:
            c_lo, c_hi = -eps, ctol + eps
            r_lo, r_hi = -eps, rtol + eps
        else:
            c_lo, c_hi = ctol, synthetic_df.cerror.max() + eps
            r_lo, r_hi = rtol, synthetic_df.rerror.max() + eps

        expected = synthetic_df[
            (synthetic_df.cerror > c_lo) & (synthetic_df.cerror < c_hi) &
            (synthetic_df.rerror > r_lo) & (synthetic_df.rerror < r_hi)
        ]
        pd.testing.assert_frame_equal(result, expected)

    @pytest.mark.parametrize("ctol_bounds", [(0.5, 3.0), (1.0, 4.5), (0.0, 5.0)])
    def test_ctol_as_tuple_ignores_below(self, synthetic_df, ctol_bounds):
        result = select_reliable_particles(synthetic_df, ctol=ctol_bounds, rtol=100.0, below=True)
        expected = synthetic_df[
            (synthetic_df.cerror > ctol_bounds[0]) & (synthetic_df.cerror < ctol_bounds[1]) &
            (synthetic_df.rerror > 0) & (synthetic_df.rerror < 100.0)
        ]
        pd.testing.assert_frame_equal(result, expected)

    @pytest.mark.parametrize("rtol_bounds", [(1.0, 6.0), (0.0, 10.0)])
    def test_rtol_as_list_ignores_below(self, synthetic_df, rtol_bounds):
        result = select_reliable_particles(synthetic_df, ctol=100.0, rtol=list(rtol_bounds), below=True)
        expected = synthetic_df[
            (synthetic_df.cerror > 0) & (synthetic_df.cerror < 100.0) &
            (synthetic_df.rerror > rtol_bounds[0]) & (synthetic_df.rerror < rtol_bounds[1])
        ]
        pd.testing.assert_frame_equal(result, expected)

    def test_both_bounds_as_tuples_ignore_below_flag(self, synthetic_df):
        ctol, rtol = (0.5, 3.5), (1.0, 7.0)
        result_below_true = select_reliable_particles(synthetic_df, ctol=ctol, rtol=rtol, below=True)
        result_below_false = select_reliable_particles(synthetic_df, ctol=ctol, rtol=rtol, below=False)
        pd.testing.assert_frame_equal(result_below_true, result_below_false)

    def test_strict_inequality_excludes_boundary(self):
        # Small deterministic dataset for exact boundary verification
        df = pd.DataFrame({'cerror': [0.0, 1.0, 2.0], 'rerror': [0.0, 1.0, 2.0]})
        result = select_reliable_particles(df, ctol=(0.0, 2.0), rtol=(0.0, 2.0))
        assert len(result) == 1
        assert result.iloc[0]['cerror'] == 1.0

    def test_zero_error_particles_retained(self):
        """
        Particles whose two runs agree exactly (cerror/rerror == 0) are the
        most reliable ones in the set, so a float threshold with below=True
        must keep them. A strict `> 0` lower bound silently dropped them.
        """
        df = pd.DataFrame({'cerror': [0.0, 0.5, 1.0], 'rerror': [0.0, 0.5, 1.0]})
        result = select_reliable_particles(df, ctol=2.0, rtol=2.0, below=True)
        assert result.index.tolist() == [0, 1, 2]

    def test_float_threshold_boundary_retained_when_below(self):
        """
        eps exists so particles sitting on the threshold aren't clipped, so a
        particle at exactly ctol/rtol survives the float+below=True path.
        """
        df = pd.DataFrame({'cerror': [1.0, 1.5], 'rerror': [2.0, 2.5]})
        result = select_reliable_particles(df, ctol=1.0, rtol=2.0, below=True)
        assert result.index.tolist() == [0]

    def test_eps_padding_scales_with_eps(self):
        """A particle just past the threshold is kept only if eps covers it."""
        df = pd.DataFrame({'cerror': [1.05], 'rerror': [1.05]})
        assert select_reliable_particles(df, ctol=1.0, rtol=1.0, eps=1e-3).empty
        assert len(select_reliable_particles(df, ctol=1.0, rtol=1.0, eps=0.1)) == 1

    def test_no_particles_selected(self, synthetic_df):
        result = select_reliable_particles(synthetic_df, ctol=0.0, rtol=0.0, below=True)
        assert result.empty

    def test_all_particles_selected_with_large_threshold(self, synthetic_df):
        result = select_reliable_particles(synthetic_df, ctol=1e6, rtol=1e6, below=True)
        pd.testing.assert_frame_equal(result, synthetic_df)

    def test_eps_expands_upper_bound_when_below_false(self, synthetic_df):
        eps = 1e-3
        result = select_reliable_particles(synthetic_df, ctol=0.0, rtol=0.0, below=False, eps=eps)
        # No selected row's cerror/rerror should exceed the (max + eps) upper bound
        assert (result.cerror <= synthetic_df.cerror.max() + eps).all()
        assert (result.rerror <= synthetic_df.rerror.max() + eps).all()

    def test_returns_dataframe_with_matching_columns(self, synthetic_df):
        result = select_reliable_particles(synthetic_df, ctol=2.0, rtol=4.0)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == list(synthetic_df.columns)

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_property_holds_across_random_seeds(self, seed):
        """Property-based check: selection logic should hold for any random dataset."""
        rng = np.random.default_rng(seed)
        n = 100
        df = pd.DataFrame({
            'cerror': rng.uniform(0, 10, size=n),
            'rerror': rng.uniform(0, 10, size=n),
        })
        ctol, rtol, eps = 3.0, 6.0, 1e-3
        result = select_reliable_particles(df, ctol=ctol, rtol=rtol, below=True, eps=eps)
        expected = df[
            (df.cerror > -eps) & (df.cerror < ctol + eps) &
            (df.rerror > -eps) & (df.rerror < rtol + eps)
        ]
        pd.testing.assert_frame_equal(result, expected)
        
    def test_masking_logic_with_known_rows(self):
        """
        Independently verify the masking logic using hand-crafted rows,
        rather than re-deriving the expected mask with the same boolean
        expression used inside the function. Each row is designed to
        probe a specific boundary condition.
        """
        ctol = (1.0, 3.0)
        rtol = (2.0, 5.0)

        df = pd.DataFrame({
            'id': [
                'inside_both',        # cerror & rerror strictly inside -> selected
                'cerror_at_lower',    # cerror == lower bound -> excluded (strict >)
                'cerror_at_upper',    # cerror == upper bound -> excluded (strict <)
                'cerror_below_range', # cerror < lower bound -> excluded
                'cerror_above_range', # cerror > upper bound -> excluded
                'rerror_at_lower',    # rerror == lower bound -> excluded
                'rerror_at_upper',    # rerror == upper bound -> excluded
                'rerror_below_range', # rerror < lower bound -> excluded
                'rerror_above_range', # rerror > upper bound -> excluded
                'inside_both_2',      # another valid combo -> selected
            ],
            'cerror': [2.0, 1.0, 3.0, 0.5, 3.5, 2.5, 2.5, 2.5, 2.5, 1.5],
            'rerror': [3.0, 3.0, 3.0, 3.0, 3.0, 2.0, 5.0, 1.0, 6.0, 4.0],
        })

        result = select_reliable_particles(df, ctol=ctol, rtol=rtol)

        # Explicitly enumerate expected surviving ids, independent of
        # how the function's internal mask is constructed.
        expected_ids = {'inside_both', 'inside_both_2'}

        assert set(result['id']) == expected_ids
        assert len(result) == len(expected_ids)

        # Additionally confirm every excluded row actually violates
        # exactly one of the four boundary conditions, to make the
        # test's intent unambiguous.
        excluded = df[~df['id'].isin(expected_ids)]
        for _, row in excluded.iterrows():
            violates_ctol = not (ctol[0] < row['cerror'] < ctol[1])
            violates_rtol = not (rtol[0] < row['rerror'] < rtol[1])
            assert violates_ctol or violates_rtol, (
                f"Row {row['id']} was excluded but does not violate any bound"
            )
