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

#: Largest standard deviation (rad) of the change of the phase between volumes with which
#: an echo may be unwrapped against the volume before: 3 of them are within pi
MAX_STEP_STD = np.pi / 3
#: Largest standard deviation (rad) of the difference between an echo and its prediction
#: from shorter echoes with which the prediction is always used: 4 of them are within pi
MAX_PREDICTED_STD = np.pi / 4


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


def unwrap_echo_over_time(phase, mask, change=None):
    """Unwrap one echo over time, on its own or with the change shorter echoes predict.

    Every value is shifted by a multiple of 2*pi. For the first echo, the reference is the
    volume before: a change of more than pi between two volumes is taken for a wrap. In
    noisy voxels, errors of this accumulate, and the series drifts away from its true
    value. A later echo is therefore compared with the change over time that the shorter
    echoes predict. In each voxel, one of three quantities is taken to stay within pi:
    the difference with the prediction, around its circular mean; the change of that
    difference between two volumes; or the change of the phase itself. It is the one with
    the smallest circular standard deviation, which must be below :data:`MAX_STEP_STD` for
    the last two, as their errors accumulate. The last one would also take a real change of
    more than pi for a wrap, so it is only used if the standard deviations of the other two
    are above :data:`MAX_PREDICTED_STD`.

    The series keeps the level it has in most volumes, so that voxels stay unwrapped in
    space as they were.

    Parameters
    ----------
    phase : :obj:`numpy.ndarray`
        Phase in radians, unwrapped in space or not, shape ``(..., n_volumes)``.
    mask : :obj:`numpy.ndarray`
        Volumes in which each voxel has a phase, with the shape of ``phase``. The others,
        and those with a phase that is not finite, are left as they are, and skipped.
    change : :obj:`numpy.ndarray`, optional
        Predicted change of the phase over time, in radians, with the shape of ``phase``.

    Returns
    -------
    :obj:`numpy.ndarray`
        The unwrapped phase, as float32.

    Examples
    --------
    A slow change, with errors of 2*pi in two volumes, one after the other:

    >>> series = np.linspace(0, 4, 9)[None]
    >>> wrong = series.copy()
    >>> wrong[0, 3:5] += 2 * np.pi
    >>> bool(np.allclose(unwrap_echo_over_time(wrong, np.ones((1, 9))), series, atol=1e-6))
    True
    """
    phase = np.asarray(phase, dtype=np.float32)
    mask = np.asarray(mask) > 0
    if mask.shape != phase.shape:
        raise ValueError(f'The phase {phase.shape} and mask {mask.shape} differ in shape.')

    # One invalid volume would otherwise make the whole series invalid
    mask = mask & np.isfinite(phase)
    # Skipped volumes repeat the volume before them, or the first one after them
    volumes = np.where(mask, np.arange(phase.shape[-1]), -1)
    volumes = np.maximum.accumulate(volumes, axis=-1)
    first = np.argmax(mask, axis=-1)[..., np.newaxis]
    volumes = np.where(volumes < 0, first, volumes)
    if change is None:
        n_wraps, _ = _wraps_between_volumes(phase, mask, volumes)
    else:
        difference = phase - change
        center, best_std = _circular_stats(difference, mask)
        n_wraps = np.round((center - difference) / (2 * np.pi))
        for series in (difference, phase):
            series_wraps, step_std = _wraps_between_volumes(series, mask, volumes)
            better = (step_std < best_std) & (step_std < MAX_STEP_STD)
            if series is phase:
                # Without the prediction, a real change of more than pi is taken for a wrap
                better &= best_std > MAX_PREDICTED_STD

            n_wraps = np.where(better, series_wraps, n_wraps)
            best_std = np.where(better, step_std, best_std)

    # Whole turns that most volumes were shifted by
    if mask.all():
        level = np.median(n_wraps, axis=-1, keepdims=True)
    else:
        shifts = np.where(mask, n_wraps, np.nan)
        shifts[~mask.any(axis=-1)] = 0
        level = np.nanmedian(shifts, axis=-1, keepdims=True)

    n_wraps = n_wraps - np.round(level)
    return phase + np.where(mask, (2 * np.pi * n_wraps).astype(np.float32), 0)


def _wraps_between_volumes(series, mask, volumes):
    """Turns to add to a series so that it changes by less than pi between volumes.

    ``volumes`` are the volumes to read, which repeat others where they are not in the
    mask. The circular standard deviation of the changes is also returned.
    """
    steps = np.diff(np.take_along_axis(series, volumes, axis=-1), axis=-1)
    n_wraps = np.zeros(series.shape, dtype=np.float32)
    n_wraps[..., 1:] = -np.cumsum(np.round(steps / (2 * np.pi)), axis=-1)
    return n_wraps, _circular_stats(steps, mask[..., 1:])[1]


class EchoFit:
    """Change of the phase over time that the echoes added so far predict for another.

    The change is proportional to the echo time, as a change of the field is. The slope is
    fitted through the origin in every voxel and volume. The noise of the phase is the
    inverse of the signal-to-noise ratio of the magnitude, so each echo is weighted by its
    squared mean magnitude.

    Examples
    --------
    >>> fit = EchoFit()
    >>> fit.add(np.array([[1.0, 2.0, 3.0]]), np.ones((1, 3)), np.full((1, 3), 10.0), 0.01)
    >>> fit.predict(0.03).tolist()
    [[-3.0, 0.0, 3.0]]
    """

    def __init__(self):
        self._numerator = 0
        self._denominator = 0

    def add(self, unwrapped, mask, magnitude, echo_time):
        """Add an echo, unwrapped over time, with its ``magnitude`` series."""
        mask = (np.asarray(mask) > 0) & np.isfinite(unwrapped) & np.isfinite(magnitude)
        n_volumes = np.maximum(mask.sum(axis=-1, keepdims=True), 1).astype(np.float32)
        mean = np.sum(unwrapped, axis=-1, keepdims=True, where=mask) / n_volumes
        magnitude = np.sum(magnitude, axis=-1, keepdims=True, where=mask) / n_volumes
        weight = (magnitude**2 * echo_time).astype(np.float32)
        self._numerator = self._numerator + weight * np.where(mask, unwrapped - mean, 0)
        self._denominator = self._denominator + weight * np.float32(echo_time)

    def predict(self, echo_time):
        """Change of the phase at ``echo_time``, 0 in voxels without signal."""
        positive = self._denominator > 0
        slope = self._numerator / np.where(positive, self._denominator, 1)
        return np.where(positive, slope * np.float32(echo_time), 0)


def _circular_stats(phase, mask):
    """Circular mean and standard deviation over the last axis, of the values in the mask.

    The last axis is kept, with length 1.

    >>> phase = np.array([[3.1, 3.2 - 2 * np.pi]])
    >>> mean, std = _circular_stats(phase, np.ones((1, 2), dtype=bool))
    >>> mean.round(3).tolist(), std.round(3).tolist()
    ([[-3.133]], [[0.05]])
    """
    n_volumes = np.maximum(mask.sum(axis=-1, keepdims=True), 1).astype(np.float32)
    sine = np.sum(np.sin(phase), axis=-1, keepdims=True, where=mask) / n_volumes
    cosine = np.sum(np.cos(phase), axis=-1, keepdims=True, where=mask) / n_volumes
    length = np.clip(np.hypot(sine, cosine), np.finfo(np.float32).tiny, 1)
    return np.arctan2(sine, cosine), np.sqrt(-2 * np.log(length))


def _wrap(phase):
    """Wrap a phase in radians to [-pi, pi], in its own precision."""
    return phase - 2 * np.pi * np.round(phase / (2 * np.pi))
