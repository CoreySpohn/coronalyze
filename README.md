<p align="center">
  <a href="https://pypi.org/project/coronalyze/"><img src="https://img.shields.io/pypi/v/coronalyze.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://coronalyze.readthedocs.io"><img src="https://readthedocs.org/projects/coronalyze/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/coronalyze/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/coronalyze/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/coronalyze/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/coronalyze/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

---

> **Archived.** coronalyze is no longer maintained and will not receive further releases.
> Its post-processing and detection tools (matched filters, SNR estimation, KLIP, calibration
> and the `FrameSet` / `DetectionStats` types) now live in
> [`photomancy.postproc`](https://github.com/CoreySpohn/photomancy). New code should import
> from there.

# coronalyze

**coronalyze** is a JAX-based Python library for post-processing coronagraphic direct imaging data. It is designed as a companion to **[coronagraphoto](https://github.com/CoreySpohn/coronagraphoto)**, providing analysis tools for simulated and (maybe) real coronagraphic observations.

## Key Features

*   **SNR Estimation**: Mawet et al. (2014) aperture photometry SNR with small-sample corrections
*   **PSF Subtraction**: KLIP/PCA and reference differential imaging
*   **Planet Injection**: Forward modeling for yield simulations
*   **JAX-Native**: Fully JIT-compilable, differentiable, and GPU-accelerated

## Installation

```bash
pip install coronalyze
```

*(Note: You may need to install JAX separately to match your specific hardware acceleration requirements.)*

## Quick Start

Requires a residual image and planet positions from your observation.

```python notest
import coronalyze as cz

estimator = cz.DetectionEstimator.mawet(fwhm=4.5)
stats = estimator(residual_image, planet_positions)
snr_values = stats.statistic
detection_map = estimator.map(residual_image)
```

## Pairing with coronagraphoto

Requires a system, optical path, bands, frame plan, and sky offsets.

```python notest
import coronagraphoto as cg
from hwoutils.grids import SkyOrientation
from coronalyze.interfaces import analyze_observation, sky_offset_to_position

science_image = cg.observe(
    key,
    system,
    optical_path,
    bands,
    plan,
    time_d=0.0,
    pointing=SkyOrientation(pa_y_deg=30.0),
)
# The caller declares the primary diameter convention used for lambda/D.
wavelength_nm = 550.0
frame = optical_path.primary.frame(wavelength_nm, convention="circumscribed")
position_yx = sky_offset_to_position(science_image, east_arcsec=0.2, north_arcsec=0.1)
snr_value = analyze_observation(science_image, position_yx, wavelength_nm, frame)
```

The adapter uses the first band plane. Pixel `(row j, column i)` has center
`(x, y) = (i, j)`; the image grid supplies the star center, scale, and sky
orientation. Core functions still take arrays and pixel coordinates; pass
`science_image.data[0]` when composing those functions directly.

`FrameSet` takes `grid=science_image.grid` instead of separate scale and
center values. Pass the wavelength interval as `band=Band(lo_nm, hi_nm)` and
the host reference epoch as `epoch=Epoch(...)`; `time_d=epoch.days(dates)`
contains frame start offsets in days. `noise_variance` remains per-pixel
variance in electrons squared.
`PPConfig` is removed. Analytic residual fractions belong to
`jaxedith.PostProcessing`, whose explicit `speckle_residual_fraction` is the
remaining speckle amplitude divided by its unsubtracted amplitude.

## Design Philosophy

Like its companion `coronagraphoto`, `coronalyze` provides **primitives** rather than black-box functions. You compose the analysis pipeline that fits your science case.

## Documentation

Full documentation is available at [coronalyze.readthedocs.io](https://coronalyze.readthedocs.io).
