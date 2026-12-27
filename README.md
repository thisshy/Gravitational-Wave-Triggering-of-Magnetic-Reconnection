# Gravitational Waves, Magnetic Reconnection and Solar Flares

Reproduction scripts for *Limits on Gravitational-Wave Triggering of Magnetic Reconnection*.

The calculations project a gravitational wave onto tearing modes of a forming current sheet, evolve paired realizations with and without the wave, and bound the change in reconnection probability. The solar application couples the reconnected flux to a model soft X-ray light curve.

## Quick start

Use Linux or WSL with Python 3.11 and Bash. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh source
```

The first run generates the reference IMRPhenomT waveform and its strain rate at a luminosity distance of 100 Mpc. The waveform is generated at a lower mass and rescaled to a detector-frame total mass of 1 billion solar masses. The strain rate at fixed distance is invariant under this rescaling.

## Reproduction order

Run the stages in the order below, or use `bash reproduce.sh all` for the full sequence. The detector calculation is separate. The nonlinear stages are computationally intensive and intended for a multicore machine. Set `WORKERS` for the configurable process pools, for example `WORKERS=4 bash reproduce.sh reconnection`. Some stages also parallelize over distances or modes.

| Stage | Main calculations |
| --- | --- |
| `bounds` | Waveform, tearing modes of both parities, formation windows, input and seed probability bounds, Fig. 2 |
| `sensitivity` | Spatial and quadrature convergence, sheet and noise parameter scans, Table S8 |
| `reconnection` | Linear response, paired nonlinear MHD, reference flare and magnetic islands, Fig. 1 and Figs. S1–S5 |
| `flares` | B1 timing, phase and distance ensembles, random arrivals, probability by deadline, Fig. 4 and Figs. S7–S9 |
| `catalogs` | Conditional source rates, Fig. S14 and the optional population sensitivity check |
| `observations` | GOES timing recovery, magnetic flux linkage and tracking in NOAA 11158, Figs. S6 and S10–S13 |
| `figures` | Distance statistics, final plots for Figs. 3 and S7, and channel plots |

The scripts generate local files under `results/`, `figures/`, `cache/` and `data/`. Use separate working copies for different model parameters because several stages reuse intermediate files. The rate calculation assumes a fixed near-critical active region. The bound on a probability change and the shift of a single paired crossing are distinct quantities.

## External inputs

The repository contains code only. Network access is needed on first use of the [radiative loss table](https://github.com/amrvac/amrvac/blob/1319820af1afb0bdeed1b1280d03d30697592409/src/physics/mod_radiative_cooling.t) and the following public archives.

- The `catalogs` stage fetches three [black hole merger catalogs](https://people.sissa.it/~barausse/catalogs/models_LISA_after_PTAs/).
- The `observations` stage fetches [GOES-16 XRS one-minute science files](https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/xrsf-l2-avg1m_science/) for 2020 and 2024 and the hourly vertical magnetic fields from [Lumme's NOAA 11158 archive](https://doi.org/10.5281/zenodo.1034404). To use locally extracted HMI files, put the 49 hourly `*_TAI_Bz.fits` files from 20110213_011200 through 20110215_011200 in `data/active_region_11158/magnetic/` and run `HMI_LOCAL=1 bash reproduce.sh observations`.
- For Table S2, obtain the [original PDF of Perego et al., version 2](https://arxiv.org/pdf/2510.18695v2) and run `bash reproduce.sh detectors /path/to/2510.18695v2.pdf`. The script reads the vector paths for the residual foregrounds in Figs. 3 and 4. The low-frequency LISA estimates extrapolate below its nominal band.

## License

GNU General Public License v3.0. External data and dependencies retain their own licenses.
