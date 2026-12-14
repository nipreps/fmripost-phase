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
"""Background field removal for quantitative susceptibility mapping (QSM).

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
"""

import numpy as np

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
