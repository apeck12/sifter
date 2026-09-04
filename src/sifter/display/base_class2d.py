import re
import os
import glob
import numpy as np
import pandas as pd
import starfile
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from dataclasses import dataclass, field
from PIL import Image, ImageOps
from sifter.display.helpers import to_pil, add_export
from copick_torch.filters.downsample import FourierRescale3D
from sifter.dataio.copicker import coords_to_copick
from sifter.dataio.mrc import load_mrc, get_voxel_size
from copick.impl.filesystem import CopickRootFSSpec
from sifter.particle.rotation import (
    batch_rotate_grid_sample_chunked,
    per_rotation_projection,
)
from typing import Optional, Dict, List, Sequence, Union, Tuple, Set


def natural_sort_key(string):
    """
    Splits a string into a list of text strings and integers.
    This serves as a custom key for sorting.
    """
    import re
    parts = re.split(r'(\d+)', string)
    return [int(text) if text.isdigit() else text.lower() for text in parts]


def pairwise_cross_correlation(A, B, max_shift=1, normalize=True, eps=1e-8):
    """
    Compute pairwise zero-normalized cross-correlation (ZNCC) between two
    batches of images, invariant to small relative translations.

    Parameters
    ----------
    A: torch.Tensor of shape (M, H, W)
    B: torch.Tensor of shape (N, H, W)

    Returns
    -------
    corr: torch.Tensor, (M, N) matrix of Pearson correlation coefficients
        over relative shifts [-max_shift, max_shift] in both dimensions.
    """
    M, H, W = A.shape
    N = B.shape[0]

    def flatten_normalized(x):
        x = x.flatten(1)
        if normalize:
            x = x - x.mean(dim=1, keepdim=True)
            x = x / (x.norm(dim=1, keepdim=True) + eps)
        return x

    A_flat = flatten_normalized(A)
    B_pad = F.pad(B, (max_shift,) * 4)

    best = None
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            y0, x0 = max_shift + dy, max_shift + dx
            B_shifted = B_pad[:, y0:y0 + H, x0:x0 + W]
            B_flat = flatten_normalized(B_shifted)
            corr = A_flat @ B_flat.T
            best = corr if best is None else torch.maximum(best, corr)

    return best


@dataclass
class TemplateMatch:
    """Best-matching projection (and its score) from a single reference volume."""
    ref_label: str
    template_image: Image.Image
    cc_value: float
    raw_array: np.ndarray = field(default=None, repr=False) # native, un-padded projection


@dataclass
class ClassData:
    """
    One row of a 2D classification job.

    `templates` accumulates one entry per reference volume that has been
    compared against this class (keyed by ref_label), each holding just
    the single best-matching projection image and its CC score.
    """
    class_id: int
    average_image: Image.Image
    num_particles: int
    templates: Dict[str, TemplateMatch] = field(default_factory=dict)


class Classification2D:
    """
    Container for a 2D classification result for interactive
    visualization, template-based selection, and export purposes.

    Attributes
    ----------
    device            : cuda if available or cpu
    class_dir         : path to 2D classification results directory
    class_averages    : (n_classes, H, W) ndarray of class average images
    angpix            : voxel size of class averages
    particles         : (n_particles, h, w) ndarray of individual particle images
    class_assignments : (n_particles,) int ndarray, value = class index per particle
    metadata          : dict[name -> (n_particles,) numerical ndarray] used to reorder
    picks             : coordinates of particles
    root              : root to copick project
    classes           : List[ClassData], one entry per class; each accumulates a
                        TemplateMatch per reference volume compared via
                        compare_to_template() (no volume/projection data persists)
    reference_labels  : List[str], labels of reference volumes compared so far
    selected_classes  : List[int] of class_ids currently selected for export
    excluded_particles: Set[int] of global particle indices excluded from export
    template_size_policy : str, "largest" or "smallest"
                        Controls how templates from different-sized reference volumes 
                        are standardized for display -- padded or cropped
    """

    def __init__(self, class_dir: str, particle_stack: str, picks: str = None,
                 config: str = None, template_size_policy: str = "largest"):
        """
        Parameters
        ----------
        class_dir: str
            path to Relion 2D classification results directory
        particle_stack: str
            path to input particle stack for classification
        picks: str, Optional
            path to CSV file of coordinates corresponding to particle stack
        config: str, Optional
            copick configuration file for exporting particles from selected classes
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_dir = class_dir
        self._load_classification_results()

        self.particles = load_mrc(particle_stack)
        assert len(self.particles) == len(self.class_assignments), \
            "particles vs class_assignments length mismatch"

        self.picks = pd.read_csv(picks) if picks is not None else None
        self.root = CopickRootFSSpec.from_file(config) if config is not None else None

        self.reference_labels: List[str] = []
        self.selected_classes: List[int] = []
        self.classes: List[ClassData] = []
        self.excluded_particles: Set[int] = set()
        self._populate_classes()

        assert template_size_policy in ("largest", "smallest")
        self.template_size_policy = template_size_policy
        self.template_shape: Optional[Tuple[int, int]] = None

    def _load_classification_results(self):
        """
        Load the class averages and assignments from the final iteration.
        """
        iterations = glob.glob(os.path.join(self.class_dir, "run_it*mrcs"))
        iterations.sort(key=natural_sort_key)
        class_file = iterations[-1]
        self.class_averages = load_mrc(class_file)
        self.angpix = get_voxel_size(class_file)
        class_data = starfile.read(class_file.replace("classes.mrcs", "data.star"))['particles']
        self.metadata = {c: class_data[c].to_numpy()
                          for c, t in zip(class_data.columns, class_data.dtypes) if t != 'str'}

        # Relion is 1-indexed, but image array slicing will be 0-indexed
        self.class_assignments = class_data["rlnClassNumber"].to_numpy().astype(int) - 1
        indexing = np.array([int(f.split("@")[0]) for f in class_data.rlnImageName.values]).astype(int) - 1
        assert np.sum(np.abs(indexing.astype(int) - np.arange(len(class_data)).astype(int))) == 0, \
            "Unexpected starfile indexing"

    # -- basic info ----------------------------------------------------
    @property
    def n_classes(self) -> int:
        return self.class_averages.shape[0]

    @property
    def n_particles(self) -> int:
        return len(self.class_assignments)

    @property
    def metadata_keys(self) -> List[str]:
        return list(self.metadata.keys())

    def class_population(self, class_idx: int) -> int:
        return int(np.sum(self.class_assignments == class_idx))

    # -- classes list management ----------------------------------------
    def _populate_classes(self):
        """Build self.classes from class_averages (called once, at init)."""
        self.classes = [
            ClassData(
                class_id=c,
                average_image=to_pil(self.class_averages[c]),
                num_particles=self.class_population(c),
            )
            for c in range(self.n_classes)
        ]

    def get_class(self, index: int) -> ClassData:
        return self.classes[index]

    def best_match(self, class_id: int) -> Optional[TemplateMatch]:
        """Best-scoring TemplateMatch across all reference volumes compared so far."""
        c = self.classes[class_id]
        if not c.templates:
            return None
        return max(c.templates.values(), key=lambda t: t.cc_value)

    def _best_cc(self, c: ClassData) -> Optional[float]:
        if not c.templates:
            return None
        return max(t.cc_value for t in c.templates.values())

    # -- display helpers ----------------------------------------------
    def _display_order(self) -> List[int]:
        """Sort by descending best-CC (across all refs) if available, else by class_id."""
        if any(self._best_cc(c) is not None for c in self.classes):
            return sorted(
                range(len(self.classes)),
                key=lambda i: (self._best_cc(self.classes[i]) is None,
                               -(self._best_cc(self.classes[i]) or 0.0)),
            )
        return list(range(len(self.classes)))
    
    def display_order(self, ref_label: Optional[str] = None) -> List[int]:
        """
        Return the class display order (position -> class_id).

        Parameters
        ----------
        ref_label: str, Optional
            If None (default), classes are ordered by ascending class_id.
            If given, classes are ordered by descending CC value for that
            specific reference volume (classes with no match for that
            reference are sorted to the end).
        """
        if ref_label is None:
            return list(range(self.n_classes))

        def _cc(c: ClassData) -> Optional[float]:
            t = c.templates.get(ref_label)
            return t.cc_value if t is not None else None

        return sorted(
            range(len(self.classes)),
            key=lambda i: (_cc(self.classes[i]) is None, -(_cc(self.classes[i]) or 0.0)),
        )

    def class_average_gallery(self, ref_label: Optional[str] = None) -> list:
        """
        Returns [(PIL, caption), ...] for a Gradio Gallery.

        Parameters
        ----------
        ref_label: str, Optional
            If None (default), classes are shown in ascending class_id order,
            captioned with the best CC across all references compared so far
            (if any). If given, classes are sorted by descending CC for that
            specific reference, and captions show that reference's CC value.
        """
        order = self.display_order(ref_label)
        items = []
        for i in order:
            c = self.classes[i]
            cap = f"n={c.num_particles}"
            if ref_label is None:
                best_cc = self._best_cc(c)
                if best_cc is not None:
                    cap += f" | {best_cc:.3f}"
            else:
                match = c.templates.get(ref_label)
                if match is not None:
                    cap += f" |{match.cc_value:.3f}"
            items.append((c.average_image, cap))
        return items

    def class_template_gallery(self, ref_label: str) -> list:
        """Returns [(PIL, caption), ...] of the best-matching projections for a
        single reference volume (by ref_label), ordered by descending CC for
        that same reference."""
        order = self.display_order(ref_label)
        items = []
        for i in order:
            c = self.classes[i]
            match = c.templates.get(ref_label)
            if match is not None:
                items.append((match.template_image, f"Class {c.class_id}  CC={match.cc_value:.3f}"))
        return items

    def particle_indices_for_class(
        self,
        class_idx: int,
        sort_by: Optional[str] = None,
        descending: bool = False,
    ) -> np.ndarray:
        """Global particle indices for a class, optionally sorted by metadata."""
        idx = np.flatnonzero(self.class_assignments == class_idx)
        if sort_by and sort_by in self.metadata:
            order = np.argsort(self.metadata[sort_by][idx], kind="stable")
            if descending:
                order = order[::-1]
            idx = idx[order]
        return idx

    def particle_gallery_for_class(
        self,
        class_idx: int,
        sort_by: Optional[str] = None,
        descending: bool = False,
        max_display: int = 500,
    ) -> list:
        """Returns [(PIL, caption), ...] of particles belonging to a class."""
        idx = self.particle_indices_for_class(class_idx, sort_by, descending)
        idx = idx[:max_display]
        items = []
        for i in idx:
            cap = f"#{int(i)}"
            if sort_by and sort_by in self.metadata:
                cap += f"  {sort_by}={self.metadata[sort_by][i]:.3g}"
            items.append((to_pil(self.particles[int(i)]), cap))
        return items

    # -- template-based comparison (called per reference volume) --------
    def _prepare_volume(self, ref_volume: str):
        """
        Downsample the reference volume to match class-average pixel size,
        and pad/crop a *copy* of the class averages to match the volume's
        projected shape. Returns local tensors only -- nothing is stored on
        self, so reference volumes of different box sizes can each be
        compared independently without persisting extra state.
        """
        angpix_volume = get_voxel_size(ref_volume)
        volume_np = load_mrc(ref_volume)
        volume = torch.from_numpy(volume_np)
        fr3d = FourierRescale3D(angpix_volume, self.angpix)
        volume = fr3d.run(volume).to(self.device)

        class_averages_t = torch.from_numpy(self.class_averages).to(self.device)
        if volume_np.shape[1] > class_averages_t.shape[1]:
            print("Class averages will be padded by zeros to match reference volume shape")
            pad_length = volume.shape[1] - class_averages_t.shape[1]
            pad_left = pad_length // 2
            pad_right = pad_length - pad_left
            class_averages_t = F.pad(
                class_averages_t, (pad_left, pad_right, pad_left, pad_right),
                mode='constant', value=0,
            )
        else:
            print("Class average edges will be truncated to match reference volume shape")
            excess = np.around(
                (np.array(class_averages_t.shape[1:]) - np.array(volume.shape[1:])) / 2
            ).astype(int)
            class_averages_t = class_averages_t[:, excess[0]:-excess[0], excess[1]:-excess[1]]

        return volume, class_averages_t

    @staticmethod
    def _pad_or_crop_2d(array: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        """Center-pad (with zeros) and/or center-crop a 2D array to target_shape."""
        th, tw = target_shape
        h, w = array.shape

        if h > th:
            start = (h - th) // 2
            array = array[start:start + th, :]
            h = th
        if w > tw:
            start = (w - tw) // 2
            array = array[:, start:start + tw]
            w = tw

        pad_h, pad_w = th - h, tw - w
        if pad_h > 0 or pad_w > 0:
            pad_top, pad_bottom = pad_h // 2, pad_h - pad_h // 2
            pad_left, pad_right = pad_w // 2, pad_w - pad_w // 2
            array = np.pad(array, ((pad_top, pad_bottom), (pad_left, pad_right)),
                            mode="constant", constant_values=0)
        return array

    def _update_template_shape(self, new_shape: Tuple[int, int]) -> bool:
        """Update the canonical template display shape given a newly-seen
        reference's native projection shape. Returns True if it changed."""
        if self.template_shape is None:
            self.template_shape = new_shape
            return True

        old_shape = self.template_shape
        if self.template_size_policy == "largest":
            target = (max(old_shape[0], new_shape[0]), max(old_shape[1], new_shape[1]))
        else:  # "smallest"
            target = (min(old_shape[0], new_shape[0]), min(old_shape[1], new_shape[1]))

        changed = target != old_shape
        self.template_shape = target
        return changed

    def _refresh_all_template_images(self):
        """Re-derive every stored template's display image from its raw array,
        standardized to the current canonical template_shape."""
        for c in self.classes:
            for match in c.templates.values():
                padded = self._pad_or_crop_2d(match.raw_array, self.template_shape)
                match.template_image = to_pil(padded)

    def compare_to_template(
        self,
        ref_volume: str,
        nrot: int = 1000,
        max_shift: int = 1,
        ref_label: Optional[str] = None,
    ):
        """
        Compare the class averages against projections generated from a
        reference volume. For every class, only the single best-matching
        projection (by cross-correlation) is kept, stored on that class's
        `templates` dict under `ref_label`. The reference volume and the
        full projection stack are not persisted -- call this again with a
        different volume to accumulate additional per-class comparisons.

        Parameters
        ----------
        ref_volume: str
            path to reference volume
        nrot: int
            number of random rotations to sample for projections
        max_shift: int
            max pixel shift searched during cross-correlation matching
        ref_label: str, Optional
            label to store this comparison under (defaults to the reference
            volume's filename, without extension)
        """
        ref_label = ref_label or os.path.splitext(os.path.basename(ref_volume))[0]

        volume, class_averages_padded = self._prepare_volume(ref_volume)

        matrices = torch.from_numpy(Rotation.random(nrot).as_matrix()).to(self.device)
        rotated_projs = batch_rotate_grid_sample_chunked(
            volume, matrices, mode='bilinear', padding_mode='zeros',
            align_corners=True, reduce_fn=per_rotation_projection,
        )
        ccs = pairwise_cross_correlation(rotated_projs, class_averages_padded, max_shift=max_shift)

        best = torch.max(ccs, axis=0)
        match_projs = rotated_projs[best.indices]

        match_projs_np = match_projs.cpu().numpy()
        cc_values_np = best.values.cpu().numpy()

        # Reference volumes with different native box sizes yield differently
        # sized projections even at matched angpix; standardize display size
        # across ALL templates (old and new) to a common canvas.
        native_shape = match_projs_np.shape[1:]  # (h, w)
        self._update_template_shape(native_shape)
        
        for c in range(self.n_classes):
            raw = match_projs_np[c]
            self.classes[c].templates[ref_label] = TemplateMatch(
                ref_label=ref_label,
                template_image=to_pil(raw),  # placeholder; standardized below
                cc_value=float(cc_values_np[c]),
                raw_array=raw,
            )
        
        # Re-derive every template's display image (this reference's new ones,
        # plus any previously-stored ones) at the current canonical shape.
        self._refresh_all_template_images()

        if ref_label not in self.reference_labels:
            self.reference_labels.append(ref_label)

        # only the best-matching image per class is retained above;
        # free the (potentially large) intermediate tensors promptly
        del volume, class_averages_padded, rotated_projs, ccs, match_projs
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    # -- selection management -----------------------------------------
    def add_selection(self, class_id: int):
        if class_id not in self.selected_classes:
            self.selected_classes.append(class_id)

    def remove_selection(self, class_id: int):
        if class_id in self.selected_classes:
            self.selected_classes.remove(class_id)

    def selected_table(self):
        rows = []
        for cid in self.selected_classes:
            c = next(c for c in self.classes if c.class_id == cid)
            cc_summary = ", ".join(f"{ref}: {t.cc_value:.3f}" for ref, t in c.templates.items())
            rows.append([c.class_id, c.num_particles, cc_summary])
        return rows

    # -- particle exclusion management ----------------------------------
    def toggle_particle_exclusion(self, particle_idx: int) -> bool:
        """Toggle exclusion state of a (global) particle index.
        Returns True if the particle is now excluded, False if it was
        un-excluded."""
        if particle_idx in self.excluded_particles:
            self.excluded_particles.remove(particle_idx)
            return False
        self.excluded_particles.add(particle_idx)
        return True

    def is_particle_excluded(self, particle_idx: int) -> bool:
        return particle_idx in self.excluded_particles

    def excluded_mask(self) -> np.ndarray:
        """Boolean mask, shape (n_particles,), True where a particle is
        marked for exclusion from export."""
        mask = np.zeros(self.n_particles, dtype=bool)
        if self.excluded_particles:
            idxs = np.fromiter(self.excluded_particles, dtype=int)
            idxs = idxs[(idxs >= 0) & (idxs < self.n_particles)]
            mask[idxs] = True
        return mask
    
    # -- export ----------------------------------------------------------
    def export_selection(self, export_payload: dict):
        """Export particles assigned from the selected classes to a copick project."""
        if self.picks is None or self.root is None:
            raise ValueError("Missing input needed for export functionality")

        selected_classes = export_payload.get('selected_classes', self.selected_classes)
        mask_selected = np.isin(self.class_assignments, selected_classes)
        mask_excluded = self.excluded_mask()
        indices = mask_selected & ~mask_excluded
        n_excluded = int(np.sum(mask_selected & mask_excluded))
        
        selection = self.picks[indices]
        coords_to_copick(
            self.root, selection, export_payload['particle_name'],
            export_payload['user_id'], export_payload['session_id'],
        )
        exclusion_note = f" ({n_excluded} excluded particles skipped)" if n_excluded else ""
        print(f"Exported {len(selection)} picks to:\n",
              f"particle: {export_payload['particle_name']}\n",
              f"user_id: {export_payload['user_id']}\n",
              f"session_id: {export_payload['session_id']}")

        classes_str = ','.join(str(c + 1) for c in selected_classes)
        header = ['particle', 'userID', 'sessionID', 'classIDs (1-indexed)']
        entry = [export_payload['particle_name'], export_payload['user_id'],
                 export_payload['session_id'], classes_str]
        add_export(os.path.join(self.class_dir, "export.csv"), header, entry)
