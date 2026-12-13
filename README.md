# sifter 
This repository provides various tools for particle curation for cryo-electron tomography data.

## Installation

Instructions for installing this package follow:
```
conda create --prefix /path/to/env -c conda-forge python=3.13
conda activate /path/to/env
git clone git@github.com:apeck12/sifter.git
cd sifter
pip install .
```

## 2D classification of minislabs

This curation strategy involves 2D classification of per-particle projections, or ‘minislabs,’ an approach we previously used to curate the ground truth labels for CZII’s phantom dataset [1]. The `sifter minislabs generate` command generates particle stacks that can be used by Relion’s 2D classification routine, with a wrapper (`py2rely slab class2d`) for running classification also available through py2rely [2]. Inspired by py2rely’s use of gradio for class selection, we have implemented an interactive gradio display as well that allows for inspection of the classes, their constituent particles, and associated class metadata. Selected picks are exported to a copick project. This feature is accessible through `sifter minislabs display`.

## Refinement consistency filtering

This curation strategy selects picks that consistently refine to similar poses and positions against a low-resolution template across replicate refinement runs. We found that such self-consistency tends to be diagnostic of pick quality, as described in [2]. The `sifter select reliable` command selects the high-consistency subsets from the input refinement runs (e.g. from Relion-5) and exports the selected picks to a copick project. The picks can then be exported using py2rely [3] for STA. In the past, we’ve run the refinement replicates at the most binned pixel size used during subsequent STA.

## Additional functions

For registering volumes (and optionally their particles) to the same reference frame, see `sifter register`.

## References
[1] Peck, Yu, and Schwartz et al. (2025) A realistic phantom dataset for benchmarking cryo-ET data annotation. Nature Methods 22, 1819-1823. <br />
[2] [py2rely documentation](https://github.com/chanzuckerberg/py2rely/) <br />
[3] Peck et al. (2026) Particle curation based on self-consistency across stochastic refinement runs. bioRxiv.

