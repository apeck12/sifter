"""
Tests for the template-vs-class-average scoring functions in
sifter.approach.score: the SSIM score and the masked NCC shift search
that every scoring function in that module aligns with.
"""
import torch
import pytest
from skimage.metrics import structural_similarity as skimage_ssim

from sifter.approach.score import (
    _align_images_to_pairs,
    masked_ncc_max_shift,
    structural_similarity,
)


def centered_grid(box, dtype=torch.float64):
    """Broadcastable (yy, xx) coordinates with the origin at box // 2."""
    coords = torch.arange(box, dtype=dtype) - box // 2
    return coords.view(-1, 1), coords.view(1, -1)


def soft_circular_mask(box, radius=16.0, edge_width=4.0, dtype=torch.float64):
    """Circular mask of `radius` px, ramping linearly to zero over `edge_width`."""
    yy, xx = centered_grid(box, dtype)
    r = torch.sqrt(yy ** 2 + xx ** 2)
    return torch.clamp((radius - r) / edge_width, 0.0, 1.0)


def gaussian_blob(box, dtype=torch.float64):
    """Two-lobed asymmetric test object, well inside a centered circular mask."""
    yy, xx = centered_grid(box, dtype)
    return (torch.exp(-((yy + 2) ** 2 + (xx - 3) ** 2) / 20.0)
            + 0.5 * torch.exp(-((yy - 4) ** 2 + xx ** 2) / 8.0))


def zscore(x):
    """Population z-score, matching score.py's internal normalization."""
    return (x - x.mean()) / x.std(correction=0)


def zero_shifts(n, m):
    """A (best_dy, best_dx) pair of all-zero shifts, for `precomputed_shifts`."""
    return torch.zeros(n, m, dtype=torch.long), torch.zeros(n, m, dtype=torch.long)


class TestStructuralSimilarity:
    """SSIM scoring of image-template pairs."""

    @pytest.fixture
    def matching_pair(self):
        """A noise-free object scored against itself, plus its mask."""
        box = 48
        blob = gaussian_blob(box)
        return blob[None], blob[None], soft_circular_mask(box)

    @pytest.mark.parametrize(
        "win_size, gaussian_sigma", [(7, None), (5, None), (11, None), (11, 1.5)]
    )
    def test_matches_skimage(self, win_size, gaussian_sigma):
        """
        With a full-frame mask and no shift, the score must reproduce
        skimage's reference SSIM for both uniform and Gaussian windows.

        The inputs are pre-normalized with the same population z-score the
        function applies internally, so its normalization is an exact no-op
        and the only remaining difference is float round-off; data_range=6.0
        is what the "zscore" mode uses to build C1/C2.
        """
        torch.manual_seed(0)
        box = 48
        image = zscore(torch.randn(box, box, dtype=torch.float64))
        template = zscore(0.6 * image + 0.8 * torch.randn(box, box, dtype=torch.float64))

        # A full-frame mask leaves no margin for a translational search, so
        # the clipping warning is expected here; the precomputed zero shift
        # means no search actually runs.
        mine = structural_similarity(
            image[None], template[None], torch.ones(box, box, dtype=torch.float64), 0,
            win_size=win_size, gaussian_sigma=gaussian_sigma,
            precomputed_shifts=zero_shifts(1, 1),
        )
        reference = skimage_ssim(
            image.numpy(), template.numpy(),
            win_size=win_size, data_range=6.0,
            gaussian_weights=gaussian_sigma is not None,
            sigma=gaussian_sigma if gaussian_sigma is not None else 1.5,
            use_sample_covariance=gaussian_sigma is None,
        )

        assert mine.shape == (1, 1)
        assert mine.item() == pytest.approx(reference, abs=1e-9)

    def test_ranks_templates_by_similarity(self):
        """
        A matching template, the same template on a different intensity
        scale, a shifted copy and an unrelated image must rank in that
        order, and the auxiliary returns must be self-consistent.
        """
        torch.manual_seed(0)
        box = 48
        mask = soft_circular_mask(box)
        blob = gaussian_blob(box)
        image = blob + 0.05 * torch.randn(box, box, dtype=torch.float64)
        templates = torch.stack([
            blob,                                             # exact match
            100.0 * blob + 7.0,                               # match, other dynamic range
            torch.roll(blob, shifts=(-2, 3), dims=(0, 1)),    # match at (dy, dx) = (2, -3)
            torch.randn(box, box, dtype=torch.float64),       # unrelated
        ])

        mssim, sim_maps, best_idx, shifts = structural_similarity(
            image[None], templates, mask, 5, win_size=7,
            return_shifts_and_local_maps=True,
        )

        assert mssim.shape == (1, 4)
        assert sim_maps.shape == (1, 4, box, box)
        assert best_idx.shape == (1,)
        assert shifts.shape == (1, 2)

        exact, rescaled, shifted, unrelated = mssim[0].tolist()
        assert exact > 0.8
        assert unrelated < 0.1
        assert shifted > 0.6                       # recovered by the shift search
        assert min(exact, rescaled, shifted) > unrelated
        assert best_idx.item() in (0, 1)           # the first two score identically
        assert shifts.tolist() == [[0, 0]]         # the winner needs no shift

        # local maps carry no signal outside the scored region
        assert torch.all(sim_maps[:, :, mask <= 0.5] == 0)

    def test_invariant_to_affine_rescaling(self):
        """
        Rescaling or offsetting either input must leave the score
        unchanged: class averages and reference projections are on
        unrelated intensity scales.
        """
        torch.manual_seed(0)
        box = 48
        mask = soft_circular_mask(box)
        blob = gaussian_blob(box)
        image = blob + 0.05 * torch.randn(box, box, dtype=torch.float64)

        baseline = structural_similarity(image[None], blob[None], mask, 3).item()
        rescaled_template = structural_similarity(
            image[None], (100.0 * blob + 7.0)[None], mask, 3).item()
        rescaled_image = structural_similarity(
            (0.01 * image - 4.0)[None], blob[None], mask, 3).item()

        assert rescaled_template == pytest.approx(baseline, abs=1e-10)
        assert rescaled_image == pytest.approx(baseline, abs=1e-10)

    @pytest.mark.parametrize("normalization", ["zscore", "minmax"])
    @pytest.mark.parametrize("gaussian_sigma", [None, 1.5])
    def test_noise_free_self_similarity_is_one(
        self, matching_pair, normalization, gaussian_sigma
    ):
        """An image scored against itself must give exactly 1."""
        images, templates, mask = matching_pair
        score = structural_similarity(
            images, templates, mask, 3, win_size=11,
            gaussian_sigma=gaussian_sigma, normalization=normalization,
        )
        assert score.item() == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.parametrize("template_chunk", [1, 2, 3, 5])
    def test_template_chunking_matches_unchunked(self, template_chunk):
        """`template_chunk` bounds memory only; it must not change results."""
        torch.manual_seed(0)
        box = 48
        mask = soft_circular_mask(box)
        images = torch.randn(2, box, box, dtype=torch.float64)
        templates = torch.randn(5, box, box, dtype=torch.float64)

        full = structural_similarity(images, templates, mask, 3, win_size=9)
        chunked = structural_similarity(
            images, templates, mask, 3, win_size=9, template_chunk=template_chunk)

        assert torch.allclose(full, chunked, atol=1e-12)

    def test_rejects_even_window(self, matching_pair):
        images, templates, mask = matching_pair
        with pytest.raises(ValueError, match="odd integer"):
            structural_similarity(images, templates, mask, 3, win_size=8)

    def test_rejects_window_larger_than_mask(self, matching_pair):
        images, templates, mask = matching_pair
        with pytest.raises(ValueError, match="entirely inside the mask"):
            structural_similarity(images, templates, mask, 3, win_size=41)

    def test_rejects_unknown_normalization(self, matching_pair):
        images, templates, mask = matching_pair
        with pytest.raises(ValueError, match="normalization must be"):
            structural_similarity(images, templates, mask, 3, normalization="nope")


class TestMaskedNCCAlignment:
    """
    Integer shift recovery by `masked_ncc_max_shift` -- the alignment every
    scoring function in score.py is evaluated at. Convention under test:
    template(y, x) == image(y + dy, x + dx).
    """

    BOX = 64
    MAX_SHIFT = 6

    @pytest.fixture
    def mask(self):
        """Mask with a 12 px margin, comfortably wider than MAX_SHIFT."""
        return soft_circular_mask(self.BOX, radius=20.0, edge_width=4.0)

    @staticmethod
    def shifted_template(image, dy, dx):
        """Build a template satisfying template(y, x) == image(y + dy, x + dx)."""
        return torch.roll(image, shifts=(-dy, -dx), dims=(0, 1))

    @pytest.mark.parametrize(
        "dy, dx",
        [(0, 0), (2, -3), (-4, 1), (5, 5), (-6, -6), (0, 4), (3, 0)],
    )
    def test_recovers_known_shift(self, mask, dy, dx):
        """A noise-free shifted copy must be registered at exactly its shift."""
        image = gaussian_blob(self.BOX)
        template = self.shifted_template(image, dy, dx)

        score, best_idx, best_dy, best_dx = masked_ncc_max_shift(
            image[None], template[None], mask, self.MAX_SHIFT, return_shifts=True)

        assert (best_dy.item(), best_dx.item()) == (dy, dx)
        assert score.item() == pytest.approx(1.0, abs=1e-9)   # exact match correlates perfectly
        assert best_idx.item() == 0

    def test_shift_matrix_is_per_image_template_pair(self, mask):
        """
        best_dy/best_dx are indexed (image, template), and best_idx picks
        out each image's own template.
        """
        image_a = gaussian_blob(self.BOX)
        image_b = torch.roll(image_a, shifts=(7, -9), dims=(0, 1))   # same object, elsewhere
        images = torch.stack([image_a, image_b])
        expected = [(2, -3), (-4, 1)]
        templates = torch.stack([
            self.shifted_template(image_a, *expected[0]),
            self.shifted_template(image_b, *expected[1]),
        ])

        score, best_idx, best_dy, best_dx = masked_ncc_max_shift(
            images, templates, mask, self.MAX_SHIFT, return_shifts=True)

        assert best_dy.shape == (2, 2)
        assert best_dx.shape == (2, 2)
        for i, (dy, dx) in enumerate(expected):
            assert (best_dy[i, i].item(), best_dx[i, i].item()) == (dy, dx)
            assert score[i, i].item() == pytest.approx(1.0, abs=1e-9)
        assert best_idx.tolist() == [0, 1]

    def test_recovered_shift_reproduces_template(self, mask):
        """
        The reported shift must be the one `_align_images_to_pairs` needs to
        bring the image into the template's frame -- the contract the
        FRC/DPR/SSIM scorers depend on.
        """
        dy, dx = 3, -5
        image = gaussian_blob(self.BOX)
        template = self.shifted_template(image, dy, dx)

        _, _, best_dy, best_dx = masked_ncc_max_shift(
            image[None], template[None], mask, self.MAX_SHIFT, return_shifts=True)
        aligned = _align_images_to_pairs(image[None], best_dy, best_dx, mask)

        assert aligned.shape == (1, 1, self.BOX, self.BOX)
        assert torch.allclose(aligned[0, 0], template * mask, atol=1e-12)
