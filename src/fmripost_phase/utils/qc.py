# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2026 The NiPreps Developers <nipreps@gmail.com>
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
"""Quality metrics of phase series."""

import numpy as np

#: A voxel is of low confidence if its unwrapping is doubtful in more than this fraction
#: of the volumes
LOW_CONFIDENCE_FRACTION = 0.1


def steady_state(n_volumes, skip_vols=0):
    """Index of the first steady-state volume; 0 if every volume is non-steady-state.

    >>> steady_state(10, 2), steady_state(10, 10)
    (2, 0)
    """
    return skip_vols if skip_vols < n_volumes else 0


def neighbor_jumps(volume, mask):
    """Find the voxels that differ by more than pi from a face neighbor.

    In a wrapped phase image, these voxels lie on either side of a wrap (a fringe line).
    In an unwrapped image, no wrap should be left, so these voxels are next to an
    unwrapping error, or the phase changes too steeply there to be unwrapped reliably.

    Parameters
    ----------
    volume : :obj:`numpy.ndarray`
        Phase in radians, 3D.
    mask : :obj:`numpy.ndarray`
        Boolean mask; only pairs of neighbors that are both inside it are compared.

    Returns
    -------
    :obj:`numpy.ndarray`
        Boolean array with the shape of ``volume``.

    Examples
    --------
    >>> volume = np.array([3.0, -3.0, -2.5, -2.0]).reshape(4, 1, 1)
    >>> neighbor_jumps(volume, np.ones((4, 1, 1), dtype=bool)).ravel().tolist()
    [True, True, False, False]
    """
    jumps = np.zeros(volume.shape, dtype=bool)
    for axis in range(volume.ndim):
        lower = [slice(None)] * volume.ndim
        upper = [slice(None)] * volume.ndim
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        lower, upper = tuple(lower), tuple(upper)
        pairs = (np.abs(volume[upper] - volume[lower]) > np.pi) & mask[upper] & mask[lower]
        jumps[lower] |= pairs
        jumps[upper] |= pairs

    return jumps


def phase_derivative_variance(volume):
    """Compute the phase derivative variance of each slice of a phase image.

    This is the phase quality map of Rodriguez et al. (2011): the variance of the
    in-plane phase differences (wrapped, so wraps do not count) in the 3 x 3 voxels
    around each voxel, summed over the two in-plane axes. It is low where the phase is
    smooth, and high where it is dominated by noise; the paper considers the phase to be
    of good quality below 0.2.

    Parameters
    ----------
    volume : :obj:`numpy.ndarray`
        Phase in radians, wrapped or not, 3D, with the slices along the last axis.

    Returns
    -------
    :obj:`numpy.ndarray`
        The phase derivative variance, in squared radians, with the shape of ``volume``.

    Examples
    --------
    A linear phase has no variance, even if it wraps:

    >>> ramp = np.angle(np.exp(1j * np.arange(20.0))).reshape(20, 1, 1)
    >>> pdv = phase_derivative_variance(np.tile(ramp, (1, 5, 2)))
    >>> bool(np.allclose(pdv, 0, atol=1e-6))
    True

    References
    ----------
    * Rodriguez, P. A., Correa, N. M., Eichele, T., Calhoun, V. D., & Adali, T. (2011).
      Quality map thresholding for de-noising of complex-valued fMRI data and its
      application to ICA of fMRI. Journal of Signal Processing Systems, 65(3), 497-508.
      https://doi.org/10.1007/s11265-010-0536-z
    """
    from scipy.ndimage import uniform_filter

    window = (3, 3, 1)
    pdv = np.zeros(volume.shape, dtype=np.float64)
    for axis in (0, 1):
        if volume.shape[axis] < 2:
            continue

        diff = np.diff(volume.astype(np.float64), axis=axis)
        diff -= 2 * np.pi * np.round(diff / (2 * np.pi))
        # The last voxel along the axis has no next neighbor: repeat its last difference
        pad = [(0, 0)] * volume.ndim
        pad[axis] = (0, 1)
        diff = np.pad(diff, pad, mode='edge')
        mean = uniform_filter(diff, size=window, mode='nearest')
        pdv += uniform_filter(diff**2, size=window, mode='nearest') - mean**2

    return np.clip(pdv, 0, None)


def detrend(series):
    """Remove the mean and the linear trend of each voxel.

    Parameters
    ----------
    series : :obj:`numpy.ndarray`
        Voxels by volumes.

    Returns
    -------
    residuals, mean, slope : :obj:`numpy.ndarray`
        The detrended series, and the mean and slope (per volume) of each voxel.

    Examples
    --------
    >>> residuals, mean, slope = detrend(np.array([[1.0, 3.0, 5.0]]))
    >>> mean.tolist(), slope.tolist(), bool(np.allclose(residuals, 0))
    ([3.0], [2.0], True)
    """
    time = np.arange(series.shape[1], dtype=np.float64)
    time -= time.mean()
    mean = series.mean(axis=1, dtype=np.float64)
    slope = (series @ time) / max(np.sum(time**2), 1)
    residuals = series - mean[:, np.newaxis] - slope[:, np.newaxis] * time
    return residuals, mean, slope


def outlier_fraction(residuals):
    """Compute the fraction of voxels that are outliers in each volume.

    A voxel is an outlier in a volume if it is further from its median over time than a
    multiple of its median absolute deviation (MAD). The multiple is that of AFNI's
    ``3dToutcount``, ``sqrt(pi / 2)`` times the normal quantile of ``0.001 / n_volumes``,
    so outliers are rare in Gaussian noise, whatever the length of the series.

    Parameters
    ----------
    residuals : :obj:`numpy.ndarray`
        Detrended series, voxels by volumes.

    Returns
    -------
    :obj:`numpy.ndarray`
        The fraction of outliers of each volume, between 0 and 1.

    Examples
    --------
    >>> noise = np.random.default_rng(0).normal(size=(100, 50))
    >>> noise[:30, 7] += 20
    >>> outlier_fraction(noise)[7].round(1).item()
    0.3
    """
    from scipy.stats import norm

    n_voxels, n_volumes = residuals.shape
    if not n_voxels:
        return np.zeros(n_volumes)

    distance = np.abs(residuals - np.median(residuals, axis=1, keepdims=True))
    mad = np.median(distance, axis=1, keepdims=True)
    limit = norm.isf(0.001 / n_volumes) * np.sqrt(np.pi / 2) * mad
    # Voxels without any variation have no outliers
    return np.mean((distance > limit) & (mad > 0), axis=0)


def temporal_metrics(series, skip_vols=0):
    """Compute the temporal metrics of the voxels of one series.

    Parameters
    ----------
    series : :obj:`numpy.ndarray`
        Voxels by volumes.
    skip_vols : :obj:`int`
        Number of initial non-steady-state volumes, which are left out.

    Returns
    -------
    :obj:`dict`
        For each voxel: ``mean``, ``std`` (after linear detrending) and ``slope`` (per
        volume). For each volume: ``outliers``, the fraction of voxels that are outliers,
        NaN in the non-steady-state volumes.
    """
    n_volumes = series.shape[1]
    first = steady_state(n_volumes, skip_vols)
    residuals, mean, slope = detrend(series[:, first:])
    outliers = np.full(n_volumes, np.nan)
    outliers[first:] = outlier_fraction(residuals)
    # Two degrees of freedom went into the mean and the trend
    dof = max(residuals.shape[1] - 2, 1)
    return {
        'mean': mean,
        'std': np.sqrt(np.sum(residuals**2, axis=1) / dof),
        'slope': slope,
        'outliers': outliers,
    }


def safe_ratio(numerator, denominator):
    """Divide, giving 0 where the denominator is (nearly) 0.

    >>> safe_ratio(np.array([1.0, 1.0]), np.array([0.5, 0.0])).tolist()
    [2.0, 0.0]
    """
    denominator = np.asarray(denominator, dtype=np.float64)
    valid = denominator > 1e-6
    return np.divide(
        numerator,
        denominator,
        out=np.zeros(denominator.shape),
        where=valid,
    )
