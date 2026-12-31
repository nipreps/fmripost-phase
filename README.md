# fMRIPost-Phase

[![PyPI - Version](https://img.shields.io/pypi/v/fmripost-phase.svg)](https://pypi.org/project/fmripost-phase/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/fmripost-phase.svg)](https://pypi.org/project/fmripost-phase/)
[![Docker Image](https://img.shields.io/badge/docker-nipreps/fmripost--phase-brightgreen.svg?logo=docker&style=flat)](https://hub.docker.com/r/nipreps/fmripost-phase/tags)
[![Documentation](https://readthedocs.org/projects/fmripost-phase/badge/?version=latest)](https://fmripost-phase.readthedocs.io/en/latest/)
[![Test Status](https://github.com/nipreps/fmripost-phase/actions/workflows/test.yml/badge.svg)](https://github.com/nipreps/fmripost-phase/actions/workflows/test.yml)
[![Codecov](https://codecov.io/gh/nipreps/fmripost-phase/branch/main/graph/badge.svg)](https://app.codecov.io/gh/nipreps/fmripost-phase)
[![License](https://img.shields.io/github/license/nipreps/fmripost-phase)](https://github.com/nipreps/fmripost-phase/blob/main/LICENSE)

fMRIPost-Phase is a BIDS App that postprocesses the phase data of fMRI runs whose
magnitude data were preprocessed with [fMRIPrep](https://fmriprep.org).

## What it does

For each BOLD run with magnitude and phase data, fMRIPost-Phase processes the raw phase
series with the head-motion and distortion corrections fMRIPrep estimated from the
magnitude series, then derives confounds and other outputs from it:

- confounds from the phase data, including HighCor components;
- with `--regression-method`, a magnitude series without the signal related to the
  phase, which is attributed to large veins, and the signal that was removed;
- with `--fqsm`, `--epi-qsm` and `--vein-mask`, susceptibility maps and a vein mask;
- with `--jump`, `--jolt` and `--laplacian`, LayNII's temporal derivatives and
  Laplacian of the phase series;
- with `--thermal-denoise-method`, magnitude and phase data with thermal noise removed.

Outputs are written in each space requested with `--output-spaces`
(by default, the BOLD reference space).

## Inputs

fMRIPost-Phase needs both the raw data and the fMRIPrep derivatives:
give the raw BIDS dataset as the BIDS directory and the fMRIPrep derivatives with
`--derivatives fmriprep=<path>`, which is required.

- The raw dataset must include both magnitude (`part-mag`) and phase (`part-phase`)
  data for the BOLD runs.
  The phase of all echoes of a multi-echo run is unwrapped together, across echoes and
  over time; most other steps process each echo on its own.
- The derivatives must include fMRIPrep's head-motion transforms (`desc-hmc_xfm`),
  its BOLD reference (`desc-coreg_boldref`) and brain mask, its confounds,
  its BOLD reference-to-anatomical transform (`desc-coreg_xfm`) and, if fMRIPrep
  corrected the run's distortions with a fieldmap, its transform to the fieldmap and the
  fieldmap's B-spline coefficients.

## Installation

The Docker image includes every external tool fMRIPost-Phase needs:

```console
docker pull nipreps/fmripost-phase:main
```

The Python package is on PyPI, but the external tools it runs
(such as ANTs, AFNI, ROMEO and LayNII) must be installed separately:

```console
pip install fmripost-phase
```

See the [installation guide](https://fmripost-phase.readthedocs.io/en/latest/installation.html)
for details.

## Usage

fMRIPost-Phase follows the [BIDS Apps](https://bids-apps.neuroimaging.io) command line:

```console
fmripost-phase /data/bids /data/derivatives/fmripost-phase participant \
    --derivatives fmriprep=/data/derivatives/fmriprep
```

With Docker, mount the data folders into the container and pass the same arguments
after the image name.
See the [usage notes](https://fmripost-phase.readthedocs.io/en/latest/usage.html)
for every option.

## Documentation

The documentation is at <https://fmripost-phase.readthedocs.io>.

## Support

Report bugs and ask for features on the
[issue tracker](https://github.com/nipreps/fmripost-phase/issues).
Ask questions about using fMRIPost-Phase on [NeuroStars](https://neurostars.org).

## License

Copyright the NiPreps Developers.
fMRIPost-Phase is distributed under the terms of the
[Apache License 2.0](https://github.com/nipreps/fmripost-phase/blob/main/LICENSE).
