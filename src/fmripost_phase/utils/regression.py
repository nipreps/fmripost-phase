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
"""Phase regression: remove the phase-related signal from the magnitude.

The changes in the phase of a voxel come mostly from larger, oriented veins, while the
randomly oriented capillaries change the magnitude only. The part of the magnitude that
is linearly related to the phase is thus attributed to large veins (and to other
sources that affect both, such as motion and breathing) and removed (Menon, 2002,
doi:10.1002/mrm.10041).
"""

import numpy as np

#: Lowest frequency (Hz) searched for the respiration peak of the phase
RESPIRATION_FLOOR = 0.25
#: Factor applied to the respiration peak, to include the smaller peaks around it
RESPIRATION_MARGIN = 1.1
#: Noise cutoff (Hz) when respiration cannot be resolved, as in *phaseprep*
DEFAULT_CUTOFF = 0.15
#: Highest automatic cutoff, as a fraction of the Nyquist frequency, so that some
#: frequencies are left to estimate the noise from
MAX_NYQUIST_FRACTION = 0.9


def detrend_order(n_vols, t_r):
    """Order of the Legendre polynomials to detrend a series with: 1 + round(duration / 150 s).

    Parameters
    ----------
    n_vols : :obj:`int`
        Number of volumes.
    t_r : :obj:`float`
        Repetition time, in seconds.

    Returns
    -------
    :obj:`int`

    Examples
    --------
    >>> detrend_order(100, 2.0)
    2
    >>> detrend_order(20, 2.0)
    1

    """
    return 1 + round(n_vols * t_r / 150)


def detrend(data, order):
    """Remove Legendre polynomials up to ``order``, and so the mean, from the last axis.

    Examples
    --------
    >>> trend = 3 + 2 * np.arange(10.0)
    >>> bool(np.allclose(detrend(trend[None], 1), 0))
    True
    >>> bool(np.allclose(detrend(trend[None] ** 2, 1), 0))
    False

    """
    n_vols = data.shape[-1]
    if n_vols < order + 3:
        raise ValueError(
            f'{n_vols} volumes are too few to detrend with polynomials of order {order} '
            'and fit the phase to the magnitude.'
        )

    basis = np.polynomial.legendre.legvander(np.linspace(-1, 1, n_vols), order)
    basis, _ = np.linalg.qr(basis)
    return data - (data @ basis) @ basis.T


def estimate_noise_cutoff(phase, t_r):
    """Frequency above which the series are considered noise, from the respiration peak.

    Each voxel's strongest frequency from :data:`RESPIRATION_FLOOR` up is found, and the
    most common one over voxels is taken as the respiration peak. The cutoff is 1.1 times
    that frequency, and at most 0.9 times the Nyquist frequency. In short series, it is
    also at most the second highest frequency of the series, so that one is left above it.
    If the repetition time is too long to resolve respiration, the cutoff is
    :data:`DEFAULT_CUTOFF`, with the same maximum.

    Parameters
    ----------
    phase : :obj:`numpy.ndarray`
        Detrended phase, voxels by volumes.
    t_r : :obj:`float`
        Repetition time, in seconds.

    Returns
    -------
    :obj:`float`
        The cutoff, in Hz.

    Examples
    --------
    >>> phase = np.sin(2 * np.pi * 0.3 * 0.8 * np.arange(500))[None]
    >>> round(estimate_noise_cutoff(phase, 0.8), 3)
    0.33
    >>> estimate_noise_cutoff(phase, 2.0)
    0.15

    """
    freqs = np.fft.rfftfreq(phase.shape[-1], t_r)
    highest = float(min(MAX_NYQUIST_FRACTION / (2 * t_r), freqs[-2]))
    if highest <= RESPIRATION_FLOOR:
        return min(DEFAULT_CUTOFF, highest)

    searched = np.flatnonzero(freqs >= RESPIRATION_FLOOR)
    votes = np.zeros(searched.size, dtype=int)
    for chunk in _chunks(phase.shape[0]):
        power = np.abs(np.fft.rfft(phase[chunk], axis=-1)[:, searched]) ** 2
        # Voxels without signal have no peak
        peaks = np.argmax(power, axis=-1)[power.any(axis=-1)]
        votes += np.bincount(peaks, minlength=searched.size)

    if not votes.any():
        return min(DEFAULT_CUTOFF, highest)

    return float(min(RESPIRATION_MARGIN * freqs[searched[np.argmax(votes)]], highest))


def noise_std(data, t_r, cutoff):
    """Standard deviation of each series (last axis) above the ``cutoff`` frequency (Hz).

    Examples
    --------
    >>> times = 0.5 * np.arange(200)
    >>> slow, fast = np.sin(2 * np.pi * 0.1 * times), np.sin(2 * np.pi * 0.5 * times)
    >>> noise_std((3 * slow + fast)[None], 0.5, 0.3).round(3).tolist()
    [0.707]

    """
    n_vols = data.shape[-1]
    noise = np.fft.rfftfreq(n_vols, t_r) > cutoff
    if not noise.any():
        raise ValueError(
            f'The noise filter cutoff ({cutoff:.3g} Hz) leaves no frequencies to estimate '
            f'the noise from: with a repetition time of {t_r:g} s, it must be below '
            f'{1 / (2 * t_r):.3g} Hz.'
        )

    spectrum = np.fft.rfft(data, axis=-1) * noise
    return np.std(np.fft.irfft(spectrum, n=n_vols, axis=-1), axis=-1)


def fit_odr(phase, magnitude, phase_std, magnitude_std):
    """Fit magnitude = slope * phase in each voxel, with orthogonal distance regression.

    Both series have noise, with one standard deviation each per voxel. With a straight
    line and constant noise, the solution of the orthogonal distance regression is
    known: the line is the first principal axis of the two series, each divided by the
    standard deviation of its noise, and the fitted points are the projections on it.
    This matches ``scipy.odr`` (deprecated), without its iterations.

    Parameters
    ----------
    phase, magnitude : :obj:`numpy.ndarray`
        Series with zero mean, voxels by volumes.
    phase_std, magnitude_std : :obj:`numpy.ndarray`
        Standard deviation of the noise of each voxel.

    Returns
    -------
    fitted : :obj:`numpy.ndarray`
        Magnitude at the fitted points, voxels by volumes. It is 0 in the voxels with a
        noise standard deviation of 0, or with values that are not finite.

    Examples
    --------
    >>> phase = np.array([[-1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    >>> magnitude = np.array([[-20.0, 0.0, 20.0], [-1.0, 0.0, 1.0]])
    >>> fit_odr(phase, magnitude, np.array([0.1, 0.0]), np.array([3.0, 1.0])).round(6).tolist()
    [[-20.0, 0.0, 20.0], [0.0, 0.0, 0.0]]

    """
    valid = (phase_std > 0) & (magnitude_std > 0)
    valid &= np.isfinite(phase).all(axis=-1) & np.isfinite(magnitude).all(axis=-1)
    fitted = np.zeros_like(magnitude)
    if not valid.any():
        return fitted

    scale = magnitude_std[valid, None]
    x = phase[valid] / phase_std[valid, None]
    y = magnitude[valid] / scale
    angle = 0.5 * np.arctan2(
        2 * np.sum(x * y, axis=-1),
        np.sum(x**2, axis=-1) - np.sum(y**2, axis=-1),
    )
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    fitted[valid] = scale * sin * (x * cos + y * sin)
    return fitted


def fit_ols(phase, magnitude):
    """Fit magnitude = slope * phase in each voxel, with ordinary least squares.

    The fitted signal is the phase, scaled, so no magnitude signal unrelated to the phase
    is in it. Noise in the phase that is unrelated to the magnitude makes the slope
    smaller, by its share of the variance of the phase, so part of the related signal is
    not fitted.

    Parameters
    ----------
    phase, magnitude : :obj:`numpy.ndarray`
        Series with zero mean, voxels by volumes.

    Returns
    -------
    fitted : :obj:`numpy.ndarray`
        Fitted magnitude, voxels by volumes. It is 0 in the voxels with a phase of 0, or
        with values that are not finite.

    Examples
    --------
    >>> phase = np.array([[-1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    >>> magnitude = np.array([[-20.0, 10.0, 10.0], [-1.0, 0.0, 1.0]])
    >>> fit_ols(phase, magnitude).tolist()
    [[-15.0, 0.0, 15.0], [0.0, 0.0, 0.0]]

    """
    valid = np.isfinite(phase).all(axis=-1) & np.isfinite(magnitude).all(axis=-1)
    valid &= phase.any(axis=-1)
    fitted = np.zeros_like(magnitude)
    x, y = phase[valid], magnitude[valid]
    slope = np.sum(x * y, axis=-1) / np.sum(x**2, axis=-1)
    fitted[valid] = slope[:, None] * x
    return fitted


def phase_regression(magnitude, phase, t_r, method='ols', cutoff=None):
    """Estimate the phase-related signal of the magnitude.

    Both series are detrended (:func:`detrend_order`), and the phase is fitted to the
    magnitude with ordinary least squares (:func:`fit_ols`) or orthogonal distance
    regression (:func:`fit_odr`). The latter weights the errors of both series with the
    standard deviation of their noise, measured above ``cutoff``.
    Voxels where either series has values that are not finite, or does not vary around its
    trend, are left out, also of the estimation of the cutoff.

    Parameters
    ----------
    magnitude, phase : :obj:`numpy.ndarray`
        Magnitude and unwrapped phase, voxels by volumes, without
        non-steady-state volumes.
    t_r : :obj:`float`
        Repetition time, in seconds.
    method : {'ols', 'odr'}
        Ordinary least squares, or orthogonal distance regression.
    cutoff : :obj:`float`, optional
        Frequency (Hz) above which the series are considered noise, only used by ``'odr'``.
        By default, it is estimated with :func:`estimate_noise_cutoff`.

    Returns
    -------
    noise : :obj:`numpy.ndarray`
        Phase-related signal of the magnitude, without a mean or slow trends, as float32.
    cutoff : :obj:`float` or None
        The cutoff used, in Hz, or ``None`` with ``'ols'``.

    """
    if method not in ('ols', 'odr'):
        raise ValueError(f'Unknown phase regression method: {method!r}.')

    order = detrend_order(magnitude.shape[-1], t_r)
    detrended_phase = detrend(phase, order)
    valid = _varies(phase, detrended_phase)
    for chunk in _chunks(magnitude.shape[0]):
        chunk_mag = magnitude[chunk].astype(np.float64)
        valid[chunk] &= _varies(chunk_mag, detrend(chunk_mag, order))

    voxels = np.flatnonzero(valid)
    if voxels.size < valid.size:
        detrended_phase = detrended_phase[voxels]

    if method == 'ols':
        cutoff = None
    elif cutoff is None:
        cutoff = estimate_noise_cutoff(detrended_phase, t_r)

    noise = np.zeros(magnitude.shape, dtype=np.float32)
    for chunk in _chunks(voxels.size):
        chunk_mag = detrend(magnitude[voxels[chunk]].astype(np.float64), order)
        chunk_phase = detrended_phase[chunk]
        if method == 'ols':
            noise[voxels[chunk]] = fit_ols(chunk_phase, chunk_mag)
        else:
            noise[voxels[chunk]] = fit_odr(
                chunk_phase,
                chunk_mag,
                noise_std(chunk_phase, t_r, cutoff),
                noise_std(chunk_mag, t_r, cutoff),
            )

    return noise, cutoff


def _varies(data, detrended):
    """Find the series that vary around their trend by more than float32 rounding errors.

    Detrending a constant leaves rounding errors, which are not exactly 0.

    >>> data = np.array([[1.2345] * 6, [1.0, 1.1, 0.9, 1.0, 1.2, 0.8], [np.nan] * 6])
    >>> _varies(data, detrend(data, 1)).tolist()
    [False, True, False]

    """
    # Comparisons with NaN are False, so series that are not finite are left out
    tolerance = np.finfo(np.float32).eps * np.abs(data).max(axis=-1)
    return np.isfinite(data).all(axis=-1) & (detrended.std(axis=-1) > tolerance)


def _chunks(n_voxels, size=20000):
    """Slices over the voxels, to limit the memory of the float64 computations."""
    return [slice(start, start + size) for start in range(0, n_voxels, size)]
