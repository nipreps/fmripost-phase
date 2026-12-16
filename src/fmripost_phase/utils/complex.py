# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2021 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Utilities for working with complex-valued nifti images."""

import nibabel as nb
import numpy as np
from nilearn.image import load_img


def split_complex(comp_img):
    """Split a complex-valued nifti image into magnitude and phase images."""
    comp_img = load_img(comp_img)
    comp_data = comp_img.get_fdata(dtype=comp_img.get_data_dtype())
    real = comp_data.real
    imag = comp_data.imag
    mag = abs(comp_data)
    phase = to_phase(real, imag)
    mag = nb.Nifti1Image(mag, comp_img.affine)
    phase = nb.Nifti1Image(phase, comp_img.affine)
    return mag, phase


def to_complex(mag, phase):
    """Convert magnitude and phase data into complex real+imaginary data.

    Should be equivalent to cmath.rect.
    """
    comp = mag * np.exp(1j * phase)
    return comp


def delta_phase(phase, skip_vols=0):
    """Compute the temporal phase change of each volume relative to the middle volume.

    The phase change is extracted by complex division, as in Chen & Calhoun (2016)
    (Eq. 10) and Chen, Robinson & Calhoun (2018) (Eq. 11):
    ``delta_phase[t] = Arg(exp(i * phase[t]) / exp(i * phase[ref]))``,
    in radians, wrapped to [-pi, pi]. The static phase of each voxel cancels, and nothing
    is unwrapped, so phase changes larger than pi wrap. As in Chen, Fu & Calhoun (2019),
    the reference is the middle volume, of the steady-state volumes.

    Parameters
    ----------
    phase : :obj:`numpy.ndarray`
        Phase series, in radians (wrapped or not), with time on the last axis.
    skip_vols : :obj:`int`
        Number of initial non-steady-state volumes, left out when choosing the middle
        volume. Their phase changes are still computed.
        If every volume is non-steady-state, the middle of all volumes is used.

    Returns
    -------
    :obj:`numpy.ndarray`
        The phase change of each volume, in radians, with the shape of ``phase``.

    Examples
    --------
    >>> phase = np.array([[0.1, 0.2, 0.3, 3.0]])
    >>> (np.round(delta_phase(phase), 3) + 0.0).tolist()
    [[-0.2, -0.1, 0.0, 2.7]]
    >>> (np.round(delta_phase(phase, skip_vols=2), 3) + 0.0).tolist()
    [[-2.9, -2.8, -2.7, 0.0]]

    References
    ----------
    * Chen, Z., & Calhoun, V. (2016). T2* phase imaging and processing for brain
      functional magnetic susceptibility (chi) mapping. Biomedical Physics & Engineering
      Express, 2(2), 025015. https://doi.org/10.1088/2057-1976/2/2/025015
    * Chen, Z., Robinson, J., & Calhoun, V. (2018). Brain functional BOLD perturbation
      modelling for forward fMRI and inverse mapping. PLoS ONE, 13(1), e0191266.
      https://doi.org/10.1371/journal.pone.0191266
    * Chen, Z., Fu, Z., & Calhoun, V. (2019). Phase fMRI reveals more sparseness and
      balance of rest brain functional connectivity than magnitude fMRI. Frontiers in
      Neuroscience, 13, 204. https://doi.org/10.3389/fnins.2019.00204
    """
    n_vols = phase.shape[-1]
    first = skip_vols if skip_vols < n_vols else 0
    reference = phase[..., first + (n_vols - first) // 2]
    return np.angle(np.exp(1j * phase) * np.exp(-1j * reference)[..., np.newaxis])


def wrap_fraction(delta, skip_vols=0, threshold=np.pi / 2):
    """Compute the fraction of volumes whose phase change is near wrapping.

    The phase change from :func:`delta_phase` is only a linear (real-valued) signal
    where it stays well below pi in magnitude: beyond pi, it wraps by 2 pi, and where
    the phase is dominated by noise, it is spread around the whole circle. This is the
    fraction of the steady-state volumes of each voxel with ``|delta| > threshold``,
    to flag the voxels where the phase change cannot be analyzed as a linear signal.

    Parameters
    ----------
    delta : :obj:`numpy.ndarray`
        Phase change, in radians, with time on the last axis.
    skip_vols : :obj:`int`
        Number of initial non-steady-state volumes, left out of the fraction.
        If every volume is non-steady-state, all volumes are used.
    threshold : :obj:`float`
        Phase change above which a volume is counted as near wrapping, in radians.

    Returns
    -------
    :obj:`numpy.ndarray`
        The fraction of volumes near wrapping, between 0 and 1, with the shape of
        ``delta`` without its last axis.

    Examples
    --------
    >>> delta = np.array([[3.0, 0.1, -2.0, 0.0, 0.2]])
    >>> wrap_fraction(delta).tolist()
    [0.4]
    >>> wrap_fraction(delta, skip_vols=1).tolist()
    [0.25]
    """
    n_vols = delta.shape[-1]
    first = skip_vols if skip_vols < n_vols else 0
    return np.mean(np.abs(delta[..., first:]) > threshold, axis=-1)


def to_mag(real, imag):
    """Convert real and imaginary data to magnitude data.

    https://www.eeweb.com/quizzes/convert-between-real-imaginary-and-magnitude-phase
    """
    mag = np.sqrt((real**2) + (imag**2))
    return mag


def to_phase(real, imag):
    """Convert real and imaginary data to phase data.

    Equivalent to cmath.phase.

    https://www.eeweb.com/quizzes/convert-between-real-imaginary-and-magnitude-phase
    """
    phase = np.arctan2(imag, real)
    return phase


def to_real(mag, phase):
    """Convert magnitude and phase data to real data."""
    comp = to_complex(mag, phase)
    real = comp.real
    return real


def to_imag(mag, phase):
    """Convert magnitude and phase data to imaginary data."""
    comp = to_complex(mag, phase)
    imag = comp.imag
    return imag
