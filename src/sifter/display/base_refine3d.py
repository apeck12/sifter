import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sifter.minislab.stack as stack
import sifter.approach.refine3d as refine3d
from sifter.display.helpers import to_pil
from sifter.dataio.copicker import coords_to_copick, map_runs_to_copick
from copick.impl.filesystem import CopickRootFSSpec
from typing import Optional, Dict, List, Sequence, Union


class IterativeRefine3D:
    """
    Container for the results of replicate template-based refinement
    runs for visualization, selection, and export purposes.

    Attributes
    ----------
    picks      : picks' coordinates and disprepancy metrics (n_particles, h, w) 
    root       : copick configuration file, Optional 
    projs      : minislabs / per-particle projections of picks
    thumbnails : PIL objects of self.projs
    """
    def __init__(
        self, refine_stars: List[str], 
        xdim: int, ydim: int, zdim: int, 
        pixel_size: float, diameter: float, 
        config: str, extract_shape: np.ndarray,
        tomo_type: str, angpix_tomo: float, n_workers: int=4,
        strip_prefix: Optional[str] = None,
    ):
        """
        Parameters
        ----------
        refine_stars: list
            list of final data starfiles from replicate refinement runs
        xdim: int
            x dimensions of the tilt-series
        ydim: int
            y dimensions of the tilt-series
        zdim: int
            number of depth pixels tomograms were reconstructed with
        pixel_size: float
            pixel size of tilt-series in Angstrom
        diameter: float
            particles within this distance to the tomogram edge will be removed 
        config: str
            copick configuration file
        extract_shape: np.ndarray
            extraction shape in Angstrom along (x,y,z) dimensions
        tomo_type: str
            tomogram type in copick project for minislab generation
        angpix_tomo: float
            voxel spacing in copick project for minislab generation
        n_workers: int
            parallelize minislab generation across this many workers
        strip_prefix: str, optional
            prefix to remove from the starfile run names so they match the
            copick run names (e.g. a session name). If None and the names do
            not match, a common prefix is inferred. Particles in runs absent
            from the copick project are dropped, since their minislabs
            cannot be extracted.
        """
        self.picks = refine3d.process_replicates(refine_stars, xdim, ydim, zdim, pixel_size, diameter)
        self.root = CopickRootFSSpec.from_file(config)
        
        copick_names = [run.name for run in self.root.runs]
        self.picks, info = map_runs_to_copick(self.picks, copick_names, strip_prefix=strip_prefix)
        if info["prefix"] is not None and strip_prefix is None:
            print(f"Run names did not match the copick project; removed inferred prefix '{info['prefix']}'")
        if info["n_dropped"]:
            print(f"Dropped {info['n_dropped']} particles in {len(info['unmatched'])} runs not in the "
                  f"copick project: {', '.join(info['unmatched'])}")
        
        self.projs = stack.generate(self.picks, config, extract_shape, tomo_type, angpix_tomo, n_workers=n_workers)
        self.thumbnails = [to_pil(self.projs[i]) for i in range(len(self.projs))]
       
    # -- display helpers ----------------------------------------------
    def plot_scatter(self, cmin=None, cmax=None, rmin=None, rmax=None):
        """
        Build the matplotlib figure: all points, with an optional selection rectangle
        and the selected points highlighted. Coordinate and orientation error (cerror
        and rerror, respectively) are plotted on the x and y axes.

        Parameters
        ----------
        cmin : float, optional
            Lower cerror (x) bound of the selection rectangle. If any of `cmin`/`cmax`/`rmin`/
            `rmax` is None, no rectangle or highlighted selection is drawn.
        cmax : float, optional
            Upper cerror (x) bound of the selection rectangle.
        rmin : float, optional
            Lower rerror (y) bound of the selection rectangle.
        rmax : float, optional
            Upper rerror (y) bound of the selection rectangle.

        Returns
        -------
        matplotlib.figure.Figure
            The scatter plot figure, ready to hand to a `gr.Plot` component.
        """
        from matplotlib.colors import LogNorm
        import matplotlib.patches as patches
        
        fig, ax = plt.subplots(figsize=(4,4))

        H, xedges, yedges = np.histogram2d(self.picks.rerror.values, self.picks.cerror.values, bins=100)
        im = ax.pcolormesh(yedges, xedges, H, cmap='coolwarm', norm=LogNorm())

        if None not in (cmin, cmax, rmin, rmax):
            rect = patches.Rectangle(
                (cmin, rmin),
                cmax - cmin,
                rmax - rmin,
                linewidth=2,
                edgecolor="black",
                facecolor="goldenrod",
                alpha=0.2,
            )
            ax.add_patch(rect)

        ax.set_xlabel("Coordinate discrepancy (Å)", fontsize=12)
        ax.set_ylabel(r"Orientation discrepancy ($^{\circ}$)", fontsize=12)
        ax.set_xlim( self.picks.cerror.values.min(), self.picks.cerror.values.max())
        ax.set_ylim(self.picks.rerror.values.min(), self.picks.rerror.values.max())

        fig.tight_layout()
        plt.close(fig)
        return fig
    
    def build_gallery(self, idx, sort_by):
        """
        Sort the given indices by the chosen axis and build gallery items for them.
        Pure formatting/sorting step -- does not touch the plot.

        Parameters
        ----------
        xs : numpy.ndarray
            1D array of x-coordinates for every datapoint.
        ys : numpy.ndarray
            1D array of y-coordinates for every datapoint, same length as `xs`.
        thumbnails : list
            Thumbnail images (or file paths), one per datapoint, aligned by index
            to `xs`/`ys`.
        idx : array-like of int
            Indices (into `xs`/`ys`/`thumbnails`) of the currently selected points.
        sort_by : {"x", "y"}
            Which coordinate to sort the selected points by, ascending.

        Returns
        -------
        list of tuple
            `(thumbnail, caption)` pairs in sorted order, ready to hand to a
            `gr.Gallery` component.
        """
        idx = np.asarray(idx, dtype=int)
        if idx.size:
            sort_values = self.picks.cerror.values.copy() if sort_by == "x" else self.picks.rerror.values.copy()
            idx = idx[np.argsort(sort_values[idx])]
        return [
            (self.thumbnails[i], 
             f"point {i} (x={self.picks.cerror.values[i]:.1f}, y={self.picks.rerror.values[i]:.1f})") 
            for i in idx
        ]

    def curate(self, xmin, xmax, ymin, ymax, sort_by):
        """
        Callback for the Curate button. Validates input, redraws the plot with the
        selection rectangle, and returns the gallery of thumbnails for selected points.
        Also stashes the raw selected indices in state so the sort-order radio can
        later re-order the gallery without recomputing the plot or selection.

        Parameters
        ----------
        xmin : float or None
            Lower x bound entered by the user. None if the field is empty.
        xmax : float or None
            Upper x bound entered by the user. None if the field is empty.
        ymin : float or None
            Lower y bound entered by the user. None if the field is empty.
        ymax : float or None
            Upper y bound entered by the user. None if the field is empty.
        sort_by : {"x", "y"}
            Which coordinate to sort the initial gallery by, ascending.

        Returns
        -------
        matplotlib.figure.Figure
            The updated scatter plot, with the selection rectangle drawn (or without
            one, if the bounds were invalid/incomplete).
        list of tuple
            `(thumbnail, caption)` pairs for the selected points, in sorted order.
            Empty if the bounds were invalid/incomplete.
        str
            Status message describing the selection (or an error message).
        list of int
            The raw selected indices, to be written into the `selected_idx` state
            for later use by `reorder_gallery`. Empty if the bounds were
            invalid/incomplete.
        """
        if any(v is None for v in (xmin, xmax, ymin, ymax)):
            return self.plot_scatter(), [], "Please fill in all four of xmin, xmax, ymin, ymax.", []
        if xmin > xmax or ymin > ymax:
            return self.plot_scatter(), [], "xmin must be <= xmax and ymin must be <= ymax.", []

        fig = self.plot_scatter(xmin, xmax, ymin, ymax)

        mask = ((self.picks.cerror.values >= xmin) & (self.picks.cerror.values <= xmax) &
                (self.picks.rerror.values >= ymin) & (self.picks.rerror.values <= ymax))
        idx = np.where(mask)[0]

        gallery_items = self.build_gallery(idx, sort_by)
        status = f"Selected {len(idx)} point(s), sorted by {sort_by}."
        return fig, gallery_items, status, idx.tolist()

    def reorder_gallery(self, idx, sort_by):
        """
        Callback for the sort-by radio. Only re-sorts the thumbnails already
        selected by the last Curate click -- the plot is left untouched.

        Parameters
        ----------
        idx : list of int
            Selected indices from the last Curate click, read from the
            `selected_idx` state. Empty if Curate hasn't been clicked yet.
        sort_by : {"x", "y"}
            Which coordinate to sort the selected points by, ascending.

        Returns
        -------
        list of tuple
            `(thumbnail, caption)` pairs for the selected points, re-sorted.
            Empty if there is no current selection.
        str
            Status message describing the (re-)sorted selection, or a prompt to
            run Curate first if there is no current selection.
        """
        if not idx:
            return [], "No selection yet -- click Curate first."
        gallery_items = self.build_gallery(idx, sort_by)
        status = f"Selected {len(idx)} point(s), sorted by {sort_by}."
        return gallery_items, status

    def export_selection(self, export_payload: dict, indices: list):
        """ Export particles based on the selected thresholds to a copick project. """        
        
        selection = self.picks.iloc[indices]
        coords_to_copick(
            self.root, selection, export_payload['particle_name'], 
            export_payload['user_id'], export_payload['session_id'],
        )
        print(f"Exported {len(selection)} picks to:\n",
                f"particle: {export_payload['particle_name']}\n", 
                f"user_id: {export_payload['user_id']}\n", 
                f"session_id: {export_payload['session_id']}")

    
