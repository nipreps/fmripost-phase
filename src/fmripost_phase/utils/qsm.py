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
"""Utilities for quantitative susceptibility mapping (QSM) of EPI data.

Background field removal
------------------------
V-SHARP (Wu et al., 2012) removes the background field, the part of the field map caused
by sources outside the brain mask, using the spherical mean value (SMV) property of
harmonic functions: inside the mask the background field is harmonic, so it equals its
mean over any sphere that fits in the mask, and subtracting that mean removes it.

The 2D variant uses discs in the slice plane instead of spheres, and works slice by slice.
For 2D EPI it also removes any field that is constant (or harmonic in the plane) within a
slice but changes from slice to slice, such as the phase offsets between slices from
interleaved or multiband acquisition. It does not remove the through-plane component of the
background field, so it is followed by a 3D method: 3D V-SHARP (Wei et al., 2017;
Lancione et al., 2021) or projection onto dipole fields (Kiersnowski et al., 2025).

Masking
-------
Kiersnowski et al. (2025) refine the brain mask after background field removal with two
thresholds: the inverse of the field's noise map at its mean, and the magnitude of the
local field gradient (MFLG), which removes regions with steep fields near air-tissue
interfaces that cause streaking. The dipole inversion is then run with this mask, and
again with the mask with its holes filled, to fill the holes (two-pass masking;
Karsa et al., 2020).
"""

import numpy as np
from scipy import ndimage

#: FreeSurfer labels of the iron-rich deep gray matter, as paramagnetic as veins: caudate,
#: putamen, pallidum, accumbens, and ventral diencephalon (red nucleus, substantia nigra)
IRON_RICH_LABELS = (11, 50, 12, 51, 13, 52, 26, 58, 28, 60)
#: Standard deviation (mm) of the Gaussian weights of the fit of the background of veins
VEIN_BACKGROUND_SIGMA = 5.0
#: Robust z-score of the susceptibility above its background, from which a voxel is venous
VEIN_THRESHOLD = 3.0

#: Below this fraction of a kernel inside the mask, a voxel is outside the eroded mask.
_INSIDE = 0.999


def smv_kernel(radius, voxel_size):
    """Build a normalized spherical (or disc) mean value kernel.

    Parameters
    ----------
    radius : :obj:`float`
        Kernel radius, in mm.
    voxel_size : sequence of :obj:`float`
        Voxel size along each kernel axis, in mm.
        Two values give a disc, three a sphere (an ellipsoid in voxels if anisotropic).

    Returns
    -------
    kernel : :obj:`numpy.ndarray`
        Kernel with an odd size along each axis, centered, and summing to 1.
    """
    voxel_size = np.asarray(voxel_size, dtype=float)
    half = np.floor(radius / voxel_size).astype(int)
    grids = np.meshgrid(
        *[np.arange(-h, h + 1) * vs for h, vs in zip(half, voxel_size, strict=True)],
        indexing='ij',
    )
    kernel = (sum(g**2 for g in grids) <= radius**2).astype(float)
    return kernel / kernel.sum()


def _kernel_fft(kernel, shape, axes):
    """Fourier transform of ``kernel``, centered at the origin of an array of ``shape``.

    The kernel spans ``axes`` of the array and has size 1 along the other axes,
    so it broadcasts against them (one kernel per slice, for a 2D kernel).
    """
    padded_shape = [shape[ax] for ax in axes]
    padded = np.zeros(padded_shape)
    padded[tuple(slice(0, n) for n in kernel.shape)] = kernel
    # Move the center of the kernel to the origin
    padded = np.roll(padded, [-(n // 2) for n in kernel.shape], axis=tuple(range(kernel.ndim)))
    full_shape = [1] * len(shape)
    for i_ax, ax in enumerate(axes):
        full_shape[ax] = padded_shape[i_ax]

    return np.fft.fftn(padded).reshape(full_shape)


def default_radii(voxel_size, max_radius=20.0, min_radius=None):
    """List V-SHARP kernel radii, from largest to smallest.

    Parameters
    ----------
    voxel_size : sequence of :obj:`float`
        Voxel size along each kernel axis, in mm.
    max_radius : :obj:`float`
        Largest radius, in mm. 20 mm follows Kiersnowski et al. (2025).
    min_radius : :obj:`float` or None
        Smallest radius, in mm. Defaults to twice the largest voxel size.

    Returns
    -------
    radii : :obj:`list` of :obj:`float`
        Radii in steps of the largest voxel size, from ``max_radius`` down.
    """
    step = float(np.max(voxel_size))
    if min_radius is None:
        min_radius = 2 * step

    if min_radius > max_radius:
        raise ValueError(f'min_radius ({min_radius}) is larger than max_radius ({max_radius}).')

    radii = np.arange(max_radius, min_radius - 1e-6, -step)
    return [float(r) for r in radii]


def vsharp(
    field,
    mask,
    voxel_size,
    radii=None,
    threshold=0.05,
    slice_axis=None,
):
    """Remove the background field with V-SHARP, in 3D or slice by slice in 2D.

    For each radius, from largest to smallest, the mask is eroded to the voxels whose whole
    kernel fits inside it, and each newly included voxel takes the high-pass field
    ``field - mean_over_kernel(field)`` at that radius. Larger kernels are used wherever
    they fit, and smaller ones only near the edge of the mask. The result is deconvolved
    with the largest kernel, with a truncated inverse (Wu et al., 2012).

    Parameters
    ----------
    field : :obj:`numpy.ndarray`
        Total field map (in Hz, rad, or ppm: the operation is linear), 3D, or 4D with
        volumes (time points or echoes) on the last axis.
    mask : :obj:`numpy.ndarray`
        3D brain mask.
    voxel_size : sequence of :obj:`float`
        Voxel size of the three spatial axes, in mm.
    radii : sequence of :obj:`float` or None
        Kernel radii, in mm. Defaults to :func:`default_radii` for the kernel axes.
    threshold : :obj:`float`
        Truncation threshold of the deconvolution: frequencies where the response of the
        largest kernel's high-pass filter is below it are set to zero.
        Must be between 0 and 1 (exclusive).
    slice_axis : :obj:`int` or None
        None for 3D V-SHARP. An axis (0, 1 or 2) for 2D V-SHARP with discs in the planes
        perpendicular to it, which should be the slice-encoding axis of the acquisition.

    Returns
    -------
    local_field : :obj:`numpy.ndarray`
        Local field, with the shape of ``field``, and zero outside ``out_mask``.
    out_mask : :obj:`numpy.ndarray`
        Mask eroded by the smallest kernel, where the local field is defined.
    """
    field = np.asarray(field, dtype=float)
    mask = np.asarray(mask) > 0
    if mask.ndim != 3:
        raise ValueError(f'The mask must be 3D, not {mask.ndim}D.')

    if field.shape[:3] != mask.shape or field.ndim not in (3, 4):
        raise ValueError(
            f'The field ({field.shape}) must be 3D or 4D, with the shape of the mask '
            f'({mask.shape}) on its first three axes.'
        )

    # The high-pass filter is zero at the zero frequency, which must always be truncated
    if not 0 < threshold < 1:
        raise ValueError(f'threshold must be between 0 and 1 (exclusive), not {threshold}.')

    voxel_size = np.asarray(voxel_size, dtype=float)
    if slice_axis is None:
        axes = (0, 1, 2)
    elif slice_axis in (0, 1, 2):
        axes = tuple(ax for ax in range(3) if ax != slice_axis)
    else:
        raise ValueError(f'slice_axis must be None, 0, 1 or 2, not {slice_axis}.')

    kernel_voxel_size = voxel_size[list(axes)]
    if radii is None:
        radii = default_radii(kernel_voxel_size)

    radii = sorted(radii, reverse=True)
    kernels = [smv_kernel(r, kernel_voxel_size) for r in radii]

    # Zero-pad the kernel axes so that the circular convolution does not wrap around
    pad = [(0, 0)] * 3
    for i_ax, ax in enumerate(axes):
        pad[ax] = (0, kernels[0].shape[i_ax])

    padded_mask = np.pad(mask, pad)
    shape = padded_mask.shape
    crop = tuple(slice(0, n) for n in mask.shape)

    def fft(data):
        return np.fft.fftn(data, axes=axes)

    def ifft(data):
        return np.fft.ifftn(data, axes=axes).real

    # The eroded mask of each radius, and the voxels each radius adds to the previous ones
    kernel_ffts = [_kernel_fft(kernel, shape, axes) for kernel in kernels]
    mask_fft = fft(padded_mask.astype(float))
    out_mask = np.zeros(shape, dtype=bool)
    new_voxels = []
    for kernel_fft in kernel_ffts:
        eroded = (ifft(kernel_fft * mask_fft) > _INSIDE) & padded_mask
        new_voxels.append(eroded & ~out_mask)
        out_mask |= eroded

    if not out_mask.any():
        raise ValueError(f'No voxel of the mask fits the smallest kernel (radius {radii[-1]} mm).')

    # Truncated inverse of the largest kernel's high-pass filter
    highpass = 1 - kernel_ffts[0]
    kept = np.abs(highpass) >= threshold
    inverse = np.zeros_like(highpass)
    inverse[kept] = 1 / highpass[kept]

    volumes = field[..., np.newaxis] if field.ndim == 3 else field
    local_field = np.zeros(volumes.shape)
    for i_vol in range(volumes.shape[-1]):
        field_fft = fft(np.pad(volumes[..., i_vol] * mask, pad))
        filtered = np.zeros(shape)
        for kernel_fft, voxels in zip(kernel_ffts, new_voxels, strict=True):
            filtered[voxels] = ifft((1 - kernel_fft) * field_fft)[voxels]

        local_field[..., i_vol] = (ifft(inverse * fft(filtered)) * out_mask)[crop]

    if field.ndim == 3:
        local_field = local_field[..., 0]

    return local_field, out_mask[crop]


def b0_direction(affine):
    """Return the direction of B0 in the voxel axes of an image.

    B0 is along the scanner's z axis. The NIfTI affine maps voxel axes to scanner
    (RAS+) coordinates, so B0 in voxel axes is the z axis through the inverse of the
    affine's rotation. For an oblique acquisition, B0 is not along any voxel axis.

    Examples
    --------
    >>> b0_direction(np.diag([2.0, 2.0, 3.0, 1.0])).tolist()
    [0.0, 0.0, 1.0]
    >>> tilted = np.eye(4)
    >>> tilted[1:3, 1:3] = [[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]]
    >>> np.round(b0_direction(tilted), 3).tolist()
    [0.0, 0.296, 0.955]
    """
    linear = np.asarray(affine, dtype=float)[:3, :3]
    rotation = linear / np.linalg.norm(linear, axis=0)
    direction = np.linalg.solve(rotation, [0.0, 0.0, 1.0])
    return direction / np.linalg.norm(direction)


def evenly_spaced(echo_times, rtol=1e-3):
    """Whether there are several echo times, evenly spaced, as the complex fit needs.

    Examples
    --------
    >>> evenly_spaced([0.015, 0.035, 0.055])
    True
    >>> evenly_spaced([0.015, 0.035, 0.065])
    False
    >>> evenly_spaced([0.015])
    False
    """
    spacing = np.diff(np.asarray(echo_times, dtype=float))
    return spacing.size > 0 and bool(np.allclose(spacing, spacing[0], rtol=rtol))


def noise_mask(noise, mask):
    """Keep the voxels of a mask whose inverse noise is at least its mean.

    The mean is over the whole field of view, as the noise map covers it (Kiersnowski
    et al., 2025, threshold "the inverse noise map at its mean"). The air and the regions
    of signal dropout, where the noise is high, lower the mean, so the threshold removes
    the noisiest voxels of the brain, not half of them.

    Parameters
    ----------
    noise : :obj:`numpy.ndarray`
        Noise map over the field of view (e.g., the standard deviation of the field).
        Voxels with a zero, negative or non-finite noise have an inverse noise of zero.
    mask : :obj:`numpy.ndarray`
        Brain mask.

    Returns
    -------
    :obj:`numpy.ndarray`
        The voxels of ``mask`` with a low enough noise.
    """
    mask = np.asarray(mask) > 0
    noise = np.asarray(noise, dtype=float)
    valid = np.isfinite(noise) & (noise > 0)
    inverse = np.zeros(noise.shape)
    inverse[valid] = 1 / noise[valid]
    return mask & valid & (inverse >= inverse.mean())


def mflg_mask(local_field, mask, voxel_size, lam=13.0):
    """Remove the voxels with a steep local field, by the magnitude of its gradient (MFLG).

    The threshold is the geometric mean of the MFLG within the mask plus ``lam`` times its
    standard deviation (Kiersnowski et al., 2025, Eqs. 2 and 3).

    Parameters
    ----------
    local_field : :obj:`numpy.ndarray`
        Local field map, after background field removal.
    mask : :obj:`numpy.ndarray`
        Mask of the local field.
    voxel_size : sequence of :obj:`float`
        Voxel size, in mm.
    lam : :obj:`float`
        Number of standard deviations above the geometric mean to threshold at.

    Returns
    -------
    :obj:`numpy.ndarray`
        The voxels of ``mask`` whose MFLG is at most the threshold.
    """
    mask = np.asarray(mask) > 0
    gradients = np.gradient(np.where(mask, local_field, 0), *voxel_size)
    mflg = np.sqrt(sum(g**2 for g in gradients))
    values = mflg[mask]
    positive = values[values > 0]
    if positive.size == 0:
        return mask

    threshold = np.exp(np.log(positive).mean()) + lam * values.std()
    return mask & (mflg <= threshold)


def two_pass_masks(field_mask, noise=None, local_field=None, voxel_size=None, lam=13.0):
    """Masks of the two-pass dipole inversion of Kiersnowski et al. (2025).

    Parameters
    ----------
    field_mask : :obj:`numpy.ndarray`
        Mask of the local field, after background field removal.
    noise : :obj:`numpy.ndarray` or None
        Noise map, thresholded with :func:`noise_mask`, if given.
    local_field : :obj:`numpy.ndarray` or None
        Local field, thresholded with :func:`mflg_mask`, if given (with ``voxel_size``).
    voxel_size : sequence of :obj:`float` or None
        Voxel size, in mm.
    lam : :obj:`float`
        Threshold of the MFLG, in standard deviations.

    Returns
    -------
    tight : :obj:`numpy.ndarray`
        The mask of the main inversion: ``field_mask`` less the noisy and steep voxels.
    filled : :obj:`numpy.ndarray`
        ``tight`` with its holes filled (within ``field_mask``), the mask of the inversion
        whose values fill the holes.
    """
    tight = np.asarray(field_mask) > 0
    if noise is not None:
        tight = tight & noise_mask(noise, tight)

    if local_field is not None:
        tight = tight & mflg_mask(local_field, tight, voxel_size, lam=lam)

    filled = ndimage.binary_fill_holes(tight) & (np.asarray(field_mask) > 0)
    return tight, filled


def run_mask(mean_magnitude, affine, erode=1):
    """Brain mask of a run in its native space, from its temporal mean magnitude.

    The mask is computed with Nilearn's :func:`~nilearn.masking.compute_epi_mask`
    (a histogram-based lower cutoff, then morphological opening and the largest
    connected component), and eroded by ``erode`` voxels, as Kiersnowski et al. (2025)
    erode their brain masks to improve background field removal.
    """
    import nibabel as nb
    from nilearn.masking import compute_epi_mask

    mask = compute_epi_mask(nb.Nifti1Image(np.asarray(mean_magnitude, dtype=np.float32), affine))
    mask = np.asanyarray(mask.dataobj) > 0
    if erode:
        mask = ndimage.binary_erosion(mask, iterations=erode)

    return mask


def temporal_mean(
    series,
    skip_vols=0,
    min_fraction=0.5,
    masks=None,
    trim=0.0,
    exclude=None,
    return_deviation=False,
    chunk_size=4,
):
    """Average a QSM series over its steady-state volumes, where each voxel is defined.

    A voxel is defined in a volume where it is within that volume's mask: ``masks`` (a
    series of the same shape, defined where above 0.5, as after interpolation), or the
    nonzero voxels without it, and where its value is finite (not NaN or infinite). Each
    voxel is averaged over the volumes it is defined in,
    and is zero if it is defined in fewer than ``min_fraction`` of the volumes.

    With ``trim``, the average is a trimmed mean: in each voxel, the lowest and highest
    ``floor(trim * n)`` of its ``n`` values are left out, so that a few volumes with
    artifacts (a reconstruction gone wrong, motion within a volume, corrupted slices)
    do not bias it.

    ``exclude`` (a boolean per volume of the whole series, such as the volumes with
    too much head motion) leaves volumes out of the average, and out of the count that
    ``min_fraction`` applies to.

    The series is processed ``chunk_size`` slices (of its first axis) at a time, to
    bound the memory the sorting takes.

    Returns
    -------
    mean : :obj:`numpy.ndarray`
        The average.
    deviation : :obj:`numpy.ndarray`
        With ``return_deviation``: for each steady-state volume, the root mean square
        difference from the voxelwise median (of the volumes not excluded), over the
        voxels that are averaged and defined in that volume (NaN if there are none):
        a score of how much the volume stands out from the others. Excluded volumes are
        scored too.

    Examples
    --------
    >>> series = np.array([[[[1.0, 3.0, 0.0, 5.0]]], [[[0.0, 0.0, 0.0, 2.0]]]])
    >>> temporal_mean(series, skip_vols=1).ravel().tolist()
    [4.0, 0.0]
    >>> masks = np.array([[[[1.0, 0.9, 0.2, 1.0]]], [[[1.0, 1.0, 1.0, 1.0]]]])
    >>> temporal_mean(series, skip_vols=1, masks=masks).ravel().tolist()
    [4.0, 0.6666666666666666]
    >>> series = np.array([[[[1.0, 2.0, 3.0, 4.0, 100.0]]]])
    >>> temporal_mean(series, trim=0.2).ravel().tolist()
    [3.0]
    >>> _, deviation = temporal_mean(series, trim=0.2, return_deviation=True)
    >>> deviation.tolist()
    [2.0, 1.0, 0.0, 1.0, 97.0]
    >>> exclude = np.array([False, False, False, False, True])
    >>> temporal_mean(series, exclude=exclude).ravel().tolist()
    [2.5]
    """
    if not 0 <= trim < 0.5:
        raise ValueError(f'trim must be in [0, 0.5), not {trim}.')

    n_total = np.shape(series)[-1]
    included = np.ones(n_total, dtype=bool)
    if exclude is not None:
        exclude = np.asarray(exclude, dtype=bool)
        if exclude.shape != (n_total,):
            raise ValueError(
                f'exclude has {exclude.size} values, for a series of {n_total} volumes.'
            )

        included = ~exclude

    included = included[skip_vols:]
    series = np.asarray(series)[..., skip_vols:]
    n_vols = series.shape[-1]
    if n_vols == 0:
        raise ValueError('There are no steady-state volumes to average.')

    if not included.any():
        raise ValueError('Every steady-state volume is excluded: there is nothing to average.')

    if masks is not None:
        masks = np.asarray(masks)[..., skip_vols:]
        if masks.shape != series.shape:
            raise ValueError(
                f'The masks ({masks.shape}) do not match the series ({series.shape}).'
            )

    mean = np.zeros(series.shape[:-1])
    squares = np.zeros(n_vols)
    counts = np.zeros(n_vols)
    for first in range(0, series.shape[0], chunk_size):
        chunk = np.asarray(series[first : first + chunk_size], dtype=float)
        if masks is None:
            in_mask = chunk != 0
        else:
            in_mask = np.asarray(masks[first : first + chunk_size], dtype=float) > 0.5

        in_mask &= np.isfinite(chunk)
        defined = in_mask & included
        count = defined.sum(axis=-1)
        # A voxel in no volume's mask stays zero, even with min_fraction=0
        enough = (count > 0) & (count >= min_fraction * included.sum())

        # The defined values of each voxel in order, then the undefined ones (NaN)
        ordered = np.sort(np.where(defined, chunk, np.nan), axis=-1)
        cumulative = np.concatenate(
            [np.zeros((*ordered.shape[:-1], 1)), np.cumsum(np.nan_to_num(ordered), axis=-1)],
            axis=-1,
        )
        cut = np.floor(trim * count).astype(int)

        def at(values, index):
            return np.take_along_axis(values, index[..., None], axis=-1)[..., 0]

        total = at(cumulative, count - cut) - at(cumulative, cut)
        kept = count - 2 * cut
        chunk_mean = np.zeros(count.shape)
        chunk_mean[enough] = total[enough] / kept[enough]
        mean[first : first + chunk_size] = chunk_mean

        if return_deviation:
            last = np.maximum(count - 1, 0)
            median = (at(ordered, last // 2) + at(ordered, (last + 1) // 2)) / 2
            used = in_mask & enough[..., None]
            difference = np.where(used, chunk - np.nan_to_num(median)[..., None], 0)
            squares += (difference**2).reshape(-1, n_vols).sum(axis=0)
            counts += used.reshape(-1, n_vols).sum(axis=0)

    if not return_deviation:
        return mean

    with np.errstate(invalid='ignore', divide='ignore'):
        deviation = np.sqrt(squares / counts)

    return mean, deviation


def local_linear_background(data, used, sigmas):
    """Fit a plane around each voxel, with Gaussian weights, and evaluate it there.

    A Gaussian average is biased wherever the voxels it averages are not centered on the
    voxel, as at the edge of the brain: on the high side of a smooth gradient, it is too
    low. The plane follows the gradient instead.

    Parameters
    ----------
    data : :obj:`numpy.ndarray`
        3D map.
    used : :obj:`numpy.ndarray`
        Boolean mask of the voxels to fit, and to evaluate the fit in.
    sigmas : sequence of :obj:`float`
        Standard deviation of the Gaussian weights along each axis, in voxels.

    Returns
    -------
    :obj:`numpy.ndarray`
        The background of each voxel of ``used``, in the order of ``data[used]``.

    Examples
    --------
    >>> ramp = np.arange(12.0)[:, None, None] * np.ones((12, 12, 12))
    >>> used = np.ones(ramp.shape, dtype=bool)
    >>> bool(np.allclose(local_linear_background(ramp, used, (2, 2, 2)), ramp[used], atol=0.01))
    True
    """
    weight = ndimage.gaussian_filter(used.astype(float), sigmas, mode='constant')[used]

    def average(values):
        total = ndimage.gaussian_filter(np.where(used, values, 0.0), sigmas, mode='constant')
        return total[used] / weight

    # Coordinates in standard deviations of the Gaussian, so their covariances are about 1
    coords = [
        (axis - axis.mean()) / sigma
        for axis, sigma in zip(
            np.meshgrid(*[np.arange(n, dtype=float) for n in data.shape], indexing='ij'),
            sigmas,
            strict=True,
        )
    ]
    data_mean = average(data)
    means = [average(coord) for coord in coords]
    covariance = np.empty((weight.size, 3, 3))
    projection = np.empty((weight.size, 3))
    for i in range(3):
        projection[:, i] = average(coords[i] * data) - means[i] * data_mean
        for j in range(i, 3):
            covariance[:, i, j] = average(coords[i] * coords[j]) - means[i] * means[j]
            covariance[:, j, i] = covariance[:, i, j]

    # A small ridge, for voxels whose neighbors are all in one plane or line
    covariance += 1e-3 * np.eye(3)
    slopes = np.linalg.solve(covariance, projection[..., None])[..., 0]
    offsets = np.stack([coord[used] - mean for coord, mean in zip(coords, means, strict=True)])
    return data_mean + np.sum(slopes * offsets.T, axis=-1)


def vein_mask(
    chi,
    voxel_size,
    exclude=None,
    sigma=VEIN_BACKGROUND_SIGMA,
    threshold=VEIN_THRESHOLD,
):
    """Find the veins of a susceptibility map: focal increases over the local background.

    Deoxygenated blood is paramagnetic, so veins are brighter than the tissue around
    them. EPI-QSM also varies smoothly across the brain, by as much as the partial volume
    of a vein changes a voxel, so the map is not thresholded directly: its background, a
    local linear fit over the defined voxels (:func:`local_linear_background`), is
    subtracted first. The voxels whose difference has a robust z-score (:func:`robust_z`)
    above ``threshold`` are venous.

    Parameters
    ----------
    chi : :obj:`numpy.ndarray`
        3D susceptibility map, zero (or not finite) where it is not defined.
    voxel_size : sequence of :obj:`float`
        Voxel size, in mm.
    exclude : :obj:`numpy.ndarray`, optional
        Voxels that are never venous, such as the iron-rich deep gray matter
        (:data:`IRON_RICH_LABELS`). They are left out of the background and the z-scores too.
    sigma : :obj:`float`
        Standard deviation of the Gaussian weights of the background fit, in mm.
    threshold : :obj:`float`
        Minimum robust z-score of a venous voxel.

    Returns
    -------
    :obj:`numpy.ndarray`
        Boolean mask of the venous voxels.

    Examples
    --------
    >>> chi = 0.01 * np.random.default_rng(0).standard_normal((20, 20, 20))
    >>> chi += np.linspace(0.1, 0.5, 20)[:, None, None]
    >>> chi[5, 5] += 0.2
    >>> veins = vein_mask(chi, (2, 2, 2))
    >>> bool(veins[5, 5].all()), bool(veins.mean() < 0.01)
    (True, True)
    """
    used = np.isfinite(chi) & (chi != 0)
    if exclude is not None:
        used &= ~np.asarray(exclude, dtype=bool)

    veins = np.zeros(chi.shape, dtype=bool)
    if not used.any():
        return veins

    sigmas = sigma / np.asarray(voxel_size, dtype=float)
    # Not finite values would spread through the products of the fit
    data = np.where(used, chi, 0).astype(float)
    veins[used] = robust_z(data[used] - local_linear_background(data, used, sigmas)) > threshold
    return veins


def robust_z(values):
    """Robust z-scores: the distance from the median, in scaled median absolute deviations.

    NaN values are left out of the median and returned as NaN. If the median absolute
    deviation is zero (more than half of the values are equal), the scaled mean absolute
    deviation is used instead; if it is zero too, every score is zero.

    Examples
    --------
    >>> robust_z(np.array([1.0, 1.1, 0.9, 1.0, 5.0])).round(2).tolist()
    [0.0, 0.67, -0.67, 0.0, 26.98]
    >>> robust_z(np.array([1.0, 1.0, 1.0, 5.0])).round(2).tolist()
    [0.0, 0.0, 0.0, 3.19]
    """
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.full(values.shape, np.nan)

    median = np.median(finite)
    scale = 1.4826 * np.median(np.abs(finite - median))
    if scale == 0:
        scale = 1.2533 * np.mean(np.abs(finite - median))

    if scale == 0:
        return np.where(np.isfinite(values), 0.0, np.nan)

    return (values - median) / scale


def phase_scale(*echoes):
    """The scale that converts the raw phase of every echo to radians, decided jointly.

    The phase of every echo must be converted alike, or the phase offsets between echoes
    change, and the fit of the phase over the echo times with them. So the scale comes
    from the units of the data of all the echoes together, not from the range of each:

    - data within [-pi, pi] or [0, 2 pi] are already in radians;
    - integers within [0, 4095], with no negative values in any echo and spanning more
      than half of that range together, are the unsigned 12-bit encoding of
      [0, 2 pi), scaled by 2 pi / 4096 (phase written without its NIfTI scale factor,
      or encoded unsigned). Phase covers the whole circle, so signed data are not all
      positive;
    - data within [-4096, 4095] are the 12-bit encoding of [-pi, pi) (Siemens), scaled
      by pi / 4096, if every echo is integers or spans more than half of that range.
      Data stored with a NIfTI scale factor are not integers, but still span the range
      (data in radians or degrees cannot), and may pass its limits by float rounding.

    The phase only enters as an angle, so an offset of 2 pi does not matter.

    Raises
    ------
    ValueError
        For data in any other range, whose units cannot be told.

    Examples
    --------
    >>> phase_scale(np.array([-4096, 0, 2048])) == np.pi / 4096
    True
    >>> phase_scale(np.array([0.5, 6.0]))
    1.0

    An echo of 12-bit data whose values happen to be within [-pi, pi] is scaled as the
    other echoes are:

    >>> phase_scale(np.array([-3, 2]), np.array([-4000, 4000])) == np.pi / 4096
    True

    12-bit data stored as unsigned integers with a scale factor (and so not integers):

    >>> phase_scale(np.array([-4096.0, 0.0625, 4094.0])) == np.pi / 4096
    True

    Unsigned 12-bit integers, without a scale factor:

    >>> phase_scale(np.array([0, 2048, 4095])) == 2 * np.pi / 4096
    True
    """
    if not echoes:
        raise ValueError('No phase data were given.')

    return phase_scale_from_summaries([phase_summary(echo) for echo in echoes])


def phase_summary(echo):
    """What :func:`phase_scale` needs to know of the raw phase of one echo.

    Returns
    -------
    tuple or None
        The smallest and largest finite values, and whether the echo looks like 12-bit
        data (integers, or spanning more than half of [-4096, 4095]); ``None`` if the
        echo has no finite values.

    Examples
    --------
    >>> phase_summary(np.array([-4096, 0, 2048]))
    (-4096, 2048, True)
    >>> phase_summary(np.array([np.nan])) is None
    True
    """
    echo = np.asarray(echo)
    finite = echo[np.isfinite(echo)]
    if finite.size == 0:
        return None

    low, high = finite.min().item(), finite.max().item()
    return low, high, bool(np.all(finite == np.round(finite)) or high - low > 4096)


def phase_scale_from_summaries(summaries):
    """The scale of :func:`phase_scale`, from the :func:`phase_summary` of every echo.

    Examples
    --------
    >>> phase_scale_from_summaries([(-3, 2, True), (-4000, 4000, True)]) == np.pi / 4096
    True
    """
    if not summaries:
        raise ValueError('No phase data were given.')

    low, high = np.inf, -np.inf
    # Whether every echo looks like 12-bit data: integers, or spanning the 12-bit range
    twelve_bit = True
    for summary in summaries:
        if summary is None:
            continue

        echo_low, echo_high, echo_twelve_bit = summary
        low, high = min(low, echo_low), max(high, echo_high)
        twelve_bit = twelve_bit and echo_twelve_bit

    if low > high:
        raise ValueError('The phase data have no finite values.')

    tolerance = 1e-3
    if (low >= -np.pi - tolerance and high <= np.pi + tolerance) or (
        low >= -tolerance and high <= 2 * np.pi + tolerance
    ):
        return 1.0

    # Unsigned 12-bit integers: within [0, 4095] here, so every echo is integers
    if low >= 0 and high <= 4095 and high - low > 2048 and twelve_bit:
        return 2 * np.pi / 4096

    # A NIfTI scale factor is stored as float32, so the scaled data can round to just past
    # the limits. The integers above need no tolerance.
    tolerance = 0.01
    if low >= -4096 - tolerance and high <= 4095 + tolerance and twelve_bit:
        return np.pi / 4096

    raise ValueError(
        f'Cannot tell the units of phase data ranging from {low:g} to {high:g}: they must be '
        'in radians, in [-4096, 4095] (each echo integers, or spanning more than half '
        'that range), or integers in [0, 4095].'
    )


def phase_to_radians(phase):
    """Convert the raw phase of one echo to radians (see :func:`phase_scale`).

    Examples
    --------
    >>> phase_to_radians(np.array([-4096, 0, 2048])).tolist()
    [-3.141592653589793, 0.0, 1.5707963267948966]
    """
    phase = np.asarray(phase, dtype=float)
    return phase * phase_scale(phase)


def _voxel_map(matrix, affine):
    """A world-space affine mapping, as a mapping of voxel indices on the grid ``affine``."""
    affine = np.asarray(affine, dtype=float)
    return np.linalg.inv(affine) @ np.asarray(matrix, dtype=float) @ affine


def to_reference(volume, matrix, affine, order=1):
    """Resample a volume of a series into the reference position of the series.

    ``matrix`` is the volume's head-motion transform, as *nitransforms* reads fMRIPrep's:
    it maps a point of the reference to the same point in the volume (both in the
    scanner's coordinates), and the volume and reference share the grid ``affine``.
    """
    voxels = _voxel_map(matrix, affine)
    return ndimage.affine_transform(
        np.asarray(volume, dtype=float),
        voxels[:3, :3],
        offset=voxels[:3, 3],
        order=order,
        mode='constant',
        cval=0.0,
    )


def to_volume(mask, matrix, affine):
    """Move a mask from the reference position of a series to one of its volumes.

    The inverse of :func:`to_reference`, with nearest-neighbor interpolation, so that the
    mask follows the head in the raw (not motion-corrected) volume.
    """
    voxels = np.linalg.inv(_voxel_map(matrix, affine))
    moved = ndimage.affine_transform(
        np.asarray(mask, dtype=float),
        voxels[:3, :3],
        offset=voxels[:3, 3],
        order=0,
        mode='constant',
        cval=0.0,
    )
    return moved > 0.5


def qsm_workers(n_threads, threads_per_volume, n_vols):
    """Split ``n_threads`` threads into volumes reconstructed at once, and threads for each.

    Returns
    -------
    :obj:`tuple`
        The threads for each volume, and the number of volumes reconstructed at once.

    Examples
    --------
    >>> qsm_workers(8, 1, 300)
    (1, 8)
    >>> qsm_workers(8, 4, 300)
    (4, 2)
    >>> qsm_workers(8, 3, 300)
    (3, 2)
    >>> qsm_workers(2, 4, 300)
    (2, 1)
    >>> qsm_workers(8, 1, 3)
    (1, 3)
    """
    threads = max(1, min(threads_per_volume, n_threads))
    return threads, max(1, min(n_vols, n_threads // threads))


def invert_mapping(mapped, mask, target_affine, source_affine, source_shape, iterations=20):
    """Bring a mask from a corrected grid onto the source grid it was resampled from.

    ``mapped`` gives, for each voxel of the corrected (target) grid, the source voxel
    coordinates it was sampled from (shape ``(*target_shape, 3)``), as the resampling
    with distortion correction maps them. For each source voxel, the target voxel
    mapped onto it is found by fixed-point iteration, from the affine mapping between
    the grids, which converges where the distortion does not fold the image.

    Returns
    -------
    mask : :obj:`numpy.ndarray`
        The mask on the source grid (boolean), with nearest-neighbor interpolation.
    residual : :obj:`numpy.ndarray`
        The distance, in source voxels, between each source voxel and where its target
        voxel is mapped to.
    """
    # Target voxel -> source voxel, without the distortion
    affine = np.linalg.inv(source_affine) @ target_affine
    to_target = np.linalg.inv(affine)
    source = np.stack(
        np.meshgrid(*[np.arange(n, dtype=float) for n in source_shape], indexing='ij'),
    ).reshape(3, -1)
    target = to_target[:3, :3] @ source + to_target[:3, 3:]
    mapped = np.moveaxis(np.asarray(mapped, dtype=float), -1, 0)

    def land(target):
        return np.stack(
            [
                ndimage.map_coordinates(component, target, order=1, mode='nearest')
                for component in mapped
            ]
        )

    for _ in range(iterations):
        target = target + to_target[:3, :3] @ (source - land(target))

    landed = land(target)
    residual = np.linalg.norm(source - landed, axis=0).reshape(source_shape)
    values = ndimage.map_coordinates(
        np.asarray(mask, dtype=float),
        target,
        order=0,
        mode='constant',
        cval=0.0,
    )
    return values.reshape(source_shape) > 0.5, residual
