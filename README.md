# AGN SED Modeling

This code computes spectral energy distributions (SEDs) for accreting supermassive black holes, with an emphasis on quasars and active galactic nuclei (AGNs). The main goal is to connect the physics of black hole accretion disks to the ionizing continua that illuminate and regulate line-emitting gas in the broad-line region (BLR).

The baseline SED framework follows the AGN disk models of Kubota & Done (2018, 2019) and Hagen & Done (2023), which include emission from the outer disk, warm Comptonizing region, and hot X-ray corona. In this implementation, we modify the underlying effective temperature profile by solving for the slim-disk structure, allowing the SED to capture changes associated with high accretion rates and geometrically thick inner disks.

This model was used in Wu et al. (2026), "Understanding the Broad-Line Region of Active Galactic Nuclei with Photoionization. II. Slim disks, Self-shadowing, and BLR sizes", which studies how slim-disk structure, anisotropic illumination, and self-shadowing affect the BLR size-luminosity relation, especially for high-accretion-rate AGNs.

## Citations

If you use this code, please cite:
- [This code](https://zenodo.org/records/24948244)
- [Wu et al. (2026)](https://arxiv.org/abs/2606.00992)
- [Hagen & Done (2023)](https://scixplorer.org/abs/2023MNRAS.525.3455H/abstract?fromADS=true&ads_compat=1)
- Kubota & Done ([2018](https://scixplorer.org/abs/2018MNRAS.480.1247K/abstract?fromADS=true&ads_compat=1), [2019](https://scixplorer.org/abs/2019MNRAS.489..524K/abstract?fromADS=true&ads_compat=1))

## Dependencies

Python >= 3.10 with:

| package      | tested version                                                       |
| ------------ | -------------------------------------------------------------------- |
| numpy        | 2.2.6                                                                |
| scipy        | 1.15.3                                                               |
| astropy      | 6.1.7                                                                |
| pandas       | 2.2.2                                                                |
| numba        | 0.62.1                                                               |
| matplotlib   | 3.10.9                                                               |
| multiprocess | 0.70.18 (optional: parallel grid generation in the example notebook) |

## Usage

`pyagnsed.py` is a single module; put it on your Python path and import the model.

`example.ipynb` shows a single model with user-set corona parameters, how to generate SED grids, and plots of the
SED, effective temperature and slim-disk scale height for a $10^8\,M_\odot$ black hole.
