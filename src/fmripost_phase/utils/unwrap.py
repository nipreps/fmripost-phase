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
"""Phase unwrapping over time."""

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
