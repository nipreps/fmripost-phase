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
"""Phase unwrapping over time, and the phase offset of multi-echo runs."""

import numpy as np


def temporal_unwrap(unwrapped, mask, threshold=0.98):
    """Make a phase series that was unwrapped volume by volume consistent over time.

    A spatial unwrapping solution is only defined up to a multiple of 2*pi in each
    connected region, so the same voxel can be unwrapped to values 2*pi apart in two
    volumes. This follows the temporal consistency step of *warpkit*
    (``check_temporal_consistency_corr``, for the first echo; Van et al., 2023):
    each volume is correlated with every volume within ``mask``, the volumes whose
    correlation with it exceeds ``threshold`` (itself included) are averaged voxelwise,
    and each voxel of the volume is shifted by the multiple of 2*pi that brings it
    closest to that average. Every volume is compared with the series as it was given,
    not as it is being corrected.

    Parameters
    ----------
    unwrapped : :obj:`numpy.ndarray`
        Phase in radians, unwrapped in space in each volume, shape ``(..., n_volumes)``.
    mask : :obj:`numpy.ndarray`
        Boolean mask of the voxels the volumes are correlated over, with the spatial
        shape of ``unwrapped``. Every voxel is corrected, inside the mask or not.
    threshold : :obj:`float`
        Minimum correlation for a volume to enter the average of another.

    Returns
    -------
    :obj:`numpy.ndarray`
        The corrected phase, float32, with the shape of ``unwrapped``.

    Examples
    --------
    A voxel whose spatial unwrapping landed 2*pi off in one volume is brought back:

    >>> rng = np.random.default_rng(0)
    >>> series = np.repeat(rng.normal(size=(4, 4, 1, 1)), 6, axis=-1)
    >>> wrong = series.copy()
    >>> wrong[0, 0, 0, 3] += 2 * np.pi
    >>> fixed = temporal_unwrap(wrong, np.ones((4, 4, 1), dtype=bool), threshold=0.5)
    >>> bool(np.allclose(fixed, series, atol=1e-6))
    True
    """
    data = np.asarray(unwrapped, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != data.shape[:-1]:
        raise ValueError(
            f'The mask (shape {mask.shape}) does not match the phase series (shape {data.shape}).'
        )

    n_volumes = data.shape[-1]
    series = data.reshape(-1, n_volumes)

    # Correlation between every pair of volumes, over the mask
    in_mask = series[mask.reshape(-1)].astype(np.float64)
    if in_mask.shape[0] < 2:
        return data.copy()

    in_mask -= in_mask.mean(axis=0)
    norms = np.linalg.norm(in_mask, axis=0)
    # A constant volume correlates with no other
    norms[norms == 0] = np.inf
    in_mask /= norms
    selected = (in_mask.T @ in_mask) > threshold
    # Each volume enters its own average, even if it is constant
    np.fill_diagonal(selected, True)

    # Volumes that select the same volumes share their average
    patterns, inverse = np.unique(selected, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    corrected = series.copy()
    for i_pattern, pattern in enumerate(patterns):
        volumes = np.flatnonzero(inverse == i_pattern)
        average = series[:, pattern].mean(axis=1, dtype=np.float64)
        n_wraps = np.round((average[:, np.newaxis] - series[:, volumes]) / (2 * np.pi))
        corrected[:, volumes] += (2 * np.pi * n_wraps).astype(np.float32)

    return corrected.reshape(data.shape)


def phase_offset_change(phase, unwrapped, mask):
    """Change over time of the phase offset that *warpkit* removed from each volume.

    *warpkit* estimates the phase offset of each voxel (MCPC-3D-S) in every volume, from
    the first two echoes, and subtracts it from every echo. The estimate is not smoothed,
    so it carries the thermal noise of both echoes, which adds noise to every echo, and
    makes the first two echoes exactly proportional to each other. Adding this change
    back to every echo leaves only a static offset removed.

    The offset is recovered, up to multiples of 2*pi, as the difference between the phase
    of the first echo before and after unwrapping, and compared with its circular mean
    over time. The multiple of 2*pi added to each volume is the one that keeps the
    corrected first echo continuous over time. As the same change is added to every echo,
    the differences between the echoes do not change. A true change of the first echo of
    more than pi between two volumes is therefore taken for a wrap.

    Parameters
    ----------
    phase : :obj:`numpy.ndarray`
        Phase of the first echo (the one with the shortest echo time) in radians, before
        unwrapping, shape ``(..., n_volumes)``.
    unwrapped : :obj:`numpy.ndarray`
        The same series, unwrapped by *warpkit*.
    mask : :obj:`numpy.ndarray`
        Voxels that *warpkit* unwrapped in each volume, with the shape of ``phase``.
        It sets the others to 0.

    Returns
    -------
    :obj:`numpy.ndarray`
        The change of the offset, in radians, as float32. It is 0 outside the mask, and
        in volumes in which the phase is not finite.

    Examples
    --------
    The change of an offset of 3 radians, which wraps:

    >>> offset = 3 + np.array([[-0.2, 0.0, 0.2]])
    >>> unwrapped = np.array([[7.0, 7.5, 8.0]])
    >>> phase = np.angle(np.exp(1j * (unwrapped + offset)))
    >>> change = phase_offset_change(phase, unwrapped, np.ones((1, 3)))
    >>> bool(np.allclose(change, [[-0.2, 0.0, 0.2]], atol=1e-5))
    True
    """
    mask = np.asarray(mask) > 0
    if not np.shape(phase) == np.shape(unwrapped) == mask.shape:
        raise ValueError(
            f'The phase {np.shape(phase)}, unwrapped phase {np.shape(unwrapped)} and mask '
            f'{mask.shape} do not have the same shape.'
        )

    phase = np.asarray(phase, dtype=np.float32)
    unwrapped = np.asarray(unwrapped, dtype=np.float32)
    # One invalid volume would otherwise make the mean, and the whole series, invalid
    valid = mask & np.isfinite(phase) & np.isfinite(unwrapped)
    unwrapped = np.where(valid, unwrapped, 0)
    offset = _wrap(np.where(valid, phase, 0) - unwrapped)
    sine = np.sum(np.sin(offset), axis=-1, keepdims=True, where=valid)
    cosine = np.sum(np.cos(offset), axis=-1, keepdims=True, where=valid)
    change = _wrap(offset - np.arctan2(sine, cosine))
    # Wrapping each volume on its own can add jumps of 2*pi where the offset is noisy
    change -= (2 * np.pi * _count_turns(unwrapped + change, valid)).astype(np.float32)
    change[~valid] = 0
    return change


def _count_turns(series, valid):
    """Count the turns to subtract from each volume for a series without jumps over pi.

    Each valid volume is compared with the previous valid one. The most typical volume
    (the median) keeps its value, so that the series stays consistent with its neighbors
    in space, whatever its first volume.
    """
    volumes = np.arange(series.shape[-1])
    # The last valid volume up to each volume, or the first one if there is none yet
    last = np.maximum.accumulate(np.where(valid, volumes, -1), axis=-1)
    last = np.where(last < 0, np.argmax(valid, axis=-1)[..., np.newaxis], last)
    filled = np.take_along_axis(series, last, axis=-1)
    steps = np.diff(filled, axis=-1, prepend=filled[..., :1])
    turns = np.cumsum(np.round(steps / (2 * np.pi)), axis=-1)
    return turns - np.round(np.median(turns, axis=-1, keepdims=True))


def _wrap(phase):
    """Wrap a phase in radians to [-pi, pi], in its own precision."""
    return phase - 2 * np.pi * np.round(phase / (2 * np.pi))
