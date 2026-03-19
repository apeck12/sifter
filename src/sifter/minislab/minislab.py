import os
import numpy as np
import pandas as pd
import sifter.dataio
from sifter.minislab.subvolume import (
    render_even,
    get_subvolume,
    tilt_subvolume,
)


def generate_minislabs(
    coords: np.ndarray,
    volume: np.ndarray,
    extract_shape: np.ndarray | tuple,
    angles: list = None,
    buffered_shape: np.ndarray | tuple = None,
) -> dict:
    """
    Generate minislabs by extracting subvolumes around the specified
    coordinates, optionally tilting, and projecting along the z-axis.
    If applying tilts, the extraction subvolume is increased along the
    x-axis by default to avoid projecting vacuum along the edges.

    Parameters
    ----------
    coords: (X,Y,Z) coordinates of particle centers in pixels
    volume: particle-containing tomogram
    extract_shape: target (X,Y,Z) dimensions of extraction subvolumes
    angles: tilt angles to apply to each subvolume
    buffered_shape: actual (X,Y,Z) dimensions of subvolumes to extract

    Returns
    -------
    projs: dict of per-particle minislabs
    """
    if angles is None:
        angles = [0]
    counter = 0
    projs = {}

    if angles == [0]:
        buffered_shape = extract_shape
    else:
        if buffered_shape is None:
            buffered_shape = np.array([1.5, 1, 1]) * np.array(extract_shape)
            buffered_shape = render_even(buffered_shape.astype(int))

    for i, c in enumerate(coords):
        subvolume = get_subvolume(c, volume, buffered_shape)
        if subvolume.shape != tuple(buffered_shape)[::-1]:
            raise ValueError("Shapes do not match")

        if angles == [0]:
            projs[counter] = np.sum(subvolume, axis=0)
            counter += 1

        else:
            for angle in angles:
                tilted_subvolume = tilt_subvolume(subvolume, angle, extract_shape)
                projs[counter] = np.sum(tilted_subvolume, axis=0)
                counter += 1

    return projs


class Minislab:
    """
    Generate minislabs, or per-particle subvolume projections. For
    downstream processing either pile them up into particle stacks
    or tile them into 2d gallery views.
    """

    def __init__(
        self,
        extract_shape: tuple[int, int, int],
        angles: list = None,
    ):
        """
        Parameters
        ----------
        extract_shape: subvolume shape in pixels along (X,Y,Z)
        angles: tilt angles if generating tilted minislabs
        """
        if angles is None:
            angles = [0]
        self.minislabs = {}
        self.angles = angles
        self.shape = extract_shape
        buffered_shape = np.array([1.5, 1, 1]) * np.array(extract_shape)
        self.buffered_shape = render_even(buffered_shape.astype(int))

        # for bookkeeping purposes
        self.num_particles = 0
        self.num_galleries = 0
        self.particle_index = []
        self.particle_tilt = []
        self.tomogram_id = []
        self.session_id = []
        self.row_idx, self.col_idx, self.gallery_idx = [], [], []

    def make_minislabs(
        self,
        coords: np.ndarray,
        volume: np.ndarray,
        tomo_id: str,
        session_id: str="",
    ) -> None:
        """
        Generate minislabs from the specified volume and coordinates.

        Parameters
        ----------
        coords: (X,Y,Z) coordinates of particle centers in pixels
        volume: particle-containing tomogram
        tomo_id: tomogram name
        session_id: session name
        """
        projs = generate_minislabs(
            coords,
            volume,
            self.shape,
            self.angles,
            self.buffered_shape,
        )

        for i in range(len(projs)):
            self.minislabs[self.num_particles] = projs[i]
            self.num_particles += 1
        self.particle_tilt.extend(coords.shape[0] * list(self.angles))
        self.particle_index.extend(
            list(np.repeat(np.arange(coords.shape[0]), len(self.angles))),
        )
        self.tomogram_id.extend(len(projs) * [tomo_id])
        self.session_id.extend(len(projs) * [session_id])

    def make_one_gallery(
        self,
        gshape: tuple[int, int],
        key_list: list,
        contrast: float=1.0,
        border_factor: float=1.1,
        border_width: int=2,
    ) -> np.ndarray:
        """
        Generate one gallery by tiling the minislabs specified in key_list.

        Parameters
        ----------
        gshape: gallery shape in (nrows, ncols)
        key_list: keys to pull from self.minislabs dict
        contrast: -1 to invert contrast, else 1
        border_factor: multiplicative factor times mean for border value
        border_width: number of border pixels for around each tile

        Returns
        -------
        gallery: gallery of tiled minislabs
        """
        if len(key_list) > np.prod(gshape):
            raise IndexError("Number of minislabs exceeds number of gallery tiles.")

        pshape = self.minislabs[key_list[0]].shape  # particle shape
        gallery = np.zeros((gshape[0] * pshape[0], gshape[1] * pshape[1])).astype(np.float32)
        stacked = np.array([contrast * self.minislabs[i] for i in key_list])

        counter = 0
        for i in range(gshape[0]):
            for j in range(gshape[1]):
                if counter > len(key_list) - 1:
                    fill_volume = np.random.choice(stacked.flatten(), size=pshape)
                    gallery[i*pshape[0]: i*pshape[0]+pshape[0], j*pshape[1]: j*pshape[1]+pshape[1]] = fill_volume
                else:
                    gallery[i*pshape[0]: i*pshape[0]+pshape[0], j*pshape[1]: j*pshape[1]+pshape[1]] = stacked[counter]
                    self.row_idx.append(i)
                    self.col_idx.append(j)
                    self.gallery_idx.append(self.num_galleries)
                counter += 1
        self.num_galleries += 1

        if border_width != 0:
            border_value = border_factor * np.mean(stacked)
            for i in range(gshape[0]):
                gallery[i*pshape[0]-border_width:i*pshape[0]+border_width] = border_value
            for j in range(gshape[1]):
                gallery[:,j*pshape[1]-border_width:j*pshape[1]+border_width] = border_value

        return gallery

    def make_galleries(
        self,
        gshape: tuple[int, int],
        out_dir: str,
        apix: float,
    ) -> None:
        """
        Generate galleries from all stored minislabs.

        Parameters
        ----------
        gshape: gallery shape in (nrows, ncols)
        out_dir: output directory
        apix: pixel size in Angstrom
        """
        # generate galleries
        key_list_all = list(self.minislabs.keys())
        n_mgraphs = len(key_list_all) // np.prod(gshape) + 1
        if len(key_list_all) % np.prod(gshape) == 0:
            n_mgraphs -= 1

        os.makedirs(out_dir, exist_ok=True)
        for nm in range(self.num_galleries, n_mgraphs):
            print(f"Generating gallery {nm}")
            end_key = np.min([np.prod(gshape) * (nm + 1), max(key_list_all) + 1])
            key_list = list(np.arange(nm * np.prod(gshape), end_key).astype(int))
            gallery = self.make_one_gallery(gshape, key_list)
            sifter.dataio.mrc.save_mrc(os.path.join(out_dir, f"particles_{nm:03d}.mrc"), gallery, apix=apix)

        self.make_gallery_bookkeeper(out_dir)

    def make_gallery_bookkeeper(
        self,
        out_dir: str,
    ) -> pd.DataFrame:
        """
        Generate a gallery bookkeeping file in csv format that
        tracks the provenance of each minislab (gallery tile).

        Parameters
        ----------
        gshape: gallery shape in (nrows, ncols)
        out_dir: output directory
        apix: pixel size in Angstrom

        Returns
        -------
        df: mapping between gallery tiles and particle origins
        """
        df = pd.DataFrame(
            {
                "session": self.session_id,
                "tomogram": self.tomogram_id,
                "particle": self.particle_index,
                "tilt": self.particle_tilt,
                "gallery": self.gallery_idx,
                "row": self.row_idx,
                "col": self.col_idx,
            },
        )
        df.to_csv(os.path.join(out_dir, "particle_map.csv"), index=False)
        return df

    def make_stack(
        self,
        out_dir: str,
        apix: float,
        contrast: float=1.0,
    ) -> np.ndarray:
        """
        Generate a particle stack from all stored minislabs.

        Parameters
        ----------
        out_dir: output directory
        apix: pixel size in Angstrom
        contrast: -1 to invert contrast, else 1

        Returns
        -------
        stack: particle stack
        """
        # generate particle stack
        os.makedirs(out_dir, exist_ok=True)
        stack = np.array([self.minislabs[i] for i in self.minislabs])
        stack *= contrast
        sifter.dataio.mrc.save_mrc(os.path.join(out_dir, "particles.mrcs"), stack, apix=apix)

        # generate bookkeeping file
        df = pd.DataFrame(
            {
                "session": self.session_id,
                "tomogram": self.tomogram_id,
                "particle": self.particle_index,
                "tilt": self.particle_tilt,
            },
        )
        df.to_csv(os.path.join(out_dir, "particle_map.csv"), index=False)

        return stack
