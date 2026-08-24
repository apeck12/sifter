import os
import csv
import glob
import starfile
import numpy as np
import pandas as pd
from PIL import Image
from sifter.display.helpers import to_pil
from sifter.dataio.mrc import load_mrc
from sifter.dataio.copicker import coords_to_copick
from copick.impl.filesystem import CopickRootFSSpec
from typing import Optional, Dict, List, Sequence, Union


def natural_sort_key(string):
    """
    Splits a string into a list of text strings and integers.
    This serves as a custom key for sorting.
    """
    import re
    
    # Use regular expression to split by integer digits
    # The parenthesis keeps the matched digits in the resulting list
    parts = re.split(r'(\d+)', string)
    
    # Map alphanumeric digits to actual integers, leave other text strings as lowercase
    return [int(text) if text.isdigit() else text.lower() for text in parts]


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
        

class Classification2D:
    """
    Container for a 2D classification result for interactive
    visualization, selection, and export purposes.

    Attributes
    ----------
    class_dir      : path to 2D classification results directory
    class_averages : (n_classes, H, W) ndarray
    particles      : ndarray of shape (n_particles, h, w) 
    class_assignments : (n_particles,) int ndarray, value = class index per particle
    metadata       : dict[name -> (n_particles,) numerical ndarray] used to reorder
    picks          : coordinates of particles
    root           : root to copick project
    """

    def __init__(self, class_dir: str, particle_stack: str, picks: str=None, config: str=None):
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
        self.class_dir = class_dir
        self._load_classification_results()
        self.particles = load_mrc(particle_stack)
        assert len(self.particles) == len(self.class_assignments), "particles vs class_assignments length mismatch"
        
        if picks is not None:
            self.picks = pd.read_csv(picks)
        if config is not None:
            self.root = CopickRootFSSpec.from_file(config)
            
    def _load_classification_results(self):
        """
        Load the class averages and assignments from the final iteration.
        """
        iterations = glob.glob(os.path.join(self.class_dir, "run_it*mrcs"))
        iterations.sort(key=natural_sort_key)
        class_file = iterations[-1]
        self.class_averages = load_mrc(class_file)
        class_data = starfile.read(class_file.replace("classes.mrcs", "data.star"))['particles']
        self.metadata = {c: class_data[c].to_numpy() for c,t in zip(class_data.columns, class_data.dtypes) if t!='str'}

        # Relion is 1-indexed, but image array slicing will be 0-indexed
        self.class_assignments = class_data["rlnClassNumber"].to_numpy().astype(int) - 1
        indexing = np.array([int(f.split("@")[0]) for f in class_data.rlnImageName.values]).astype(int) - 1
        assert np.sum(np.abs(indexing.astype(int) - np.arange(len(class_data)).astype(int))) == 0, "Unexpected starfile indexing"
        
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

    # -- display helpers ----------------------------------------------
    def class_average_thumbnails(self) -> List[Image.Image]:
        """One PIL image per class, captioned with index + population."""
        out = []
        for c in range(self.n_classes):
            out.append(to_pil(self.class_averages[c]))
        return out

    def class_average_gallery(self) -> list:
        """Returns [(PIL, caption), ...] for a Gradio Gallery."""
        return [
            (to_pil(self.class_averages[c]),
             f"Class {c}  (n={self.class_population(c)})")
            for c in range(self.n_classes)
        ]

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
        print(f"New order: {idx}")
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
    
    def export_selection(self, export_payload: dict):
        """ Export particles assigned from the selected classes to a copick project. """
        if self.picks is None or self.root is None:
            raise ValueError("Missing input needed for export functionality")
        
        indices = np.isin(self.class_assignments, export_payload['selected_classes'])
        selection = self.picks[indices]
        coords_to_copick(
            self.root, selection, export_payload['particle_name'], 
            export_payload['user_id'], export_payload['session_id'],
        )
        print(f"Exported {len(selection)} picks to:\n",
              f"particle: {export_payload['particle_name']}\n", 
              f"user_id: {export_payload['user_id']}\n", 
              f"session_id: {export_payload['session_id']}")

        classes_str = ','.join(str(c+1) for c in export_payload['selected_classes'])
        header = ['particle', 'userID', 'sessionID', 'classIDs (1-indexed)']
        entry = [export_payload['particle_name'], export_payload['user_id'], 
                 export_payload['session_id'], classes_str]
        add_export(os.path.join(self.class_dir, "export.csv"), header, entry)
