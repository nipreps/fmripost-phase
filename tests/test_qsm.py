"""Tests for V-SHARP background field removal (fmripost_phase.utils.qsm, interfaces.qsm)."""

import nibabel as nb
import numpy as np
import pytest
from traits.api import TraitError

from fmripost_phase.interfaces.qsm import VSHARP
from fmripost_phase.utils.qsm import default_radii, smv_kernel, vsharp

SHAPE = (40, 40, 24)
VOXEL_SIZE = (2.0, 2.0, 2.0)
RADII = [8.0, 6.0, 4.0]


def _coordinates(shape=SHAPE, voxel_size=VOXEL_SIZE):
    """Coordinates of each voxel, in mm, from the center of the field of view."""
    return np.meshgrid(
        *[(np.arange(n) - (n - 1) / 2) * vs for n, vs in zip(shape, voxel_size, strict=True)],
        indexing='ij',
    )


def _ellipsoid_mask(shape=SHAPE, voxel_size=VOXEL_SIZE, semi_axes=(32.0, 30.0, 20.0)):
    x, y, z = _coordinates(shape, voxel_size)
    a, b, c = semi_axes
    return (x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2 <= 1


def _harmonic_background():
    """A background field that is harmonic in 3D, and in each axial (x-y) plane."""
    x, y, z = _coordinates()
    return 0.3 * x - 0.2 * y + 0.1 * z + 0.01 * (x**2 - y**2) + 0.004 * x * y


def _local_source():
    """A non-harmonic local field: two Gaussian blobs inside the mask."""
    x, y, z = _coordinates()
    blob1 = np.exp(-((x - 8) ** 2 + (y - 4) ** 2 + z**2) / (2 * 5.0**2))
    blob2 = -0.5 * np.exp(-((x + 10) ** 2 + (y + 6) ** 2 + (z - 4) ** 2) / (2 * 4.0**2))
    return blob1 + blob2


def test_smv_kernel():
    """Kernels sum to 1 and span the radius in voxels along each axis."""
    disc = smv_kernel(4.0, (2.0, 2.0))
    assert disc.shape == (5, 5)
    assert np.isclose(disc.sum(), 1)
    assert disc[0, 0] == 0  # the corner is outside the disc

    sphere = smv_kernel(4.0, (1.0, 1.0, 2.0))
    assert sphere.shape == (9, 9, 5)
    assert np.isclose(sphere.sum(), 1)


def test_default_radii():
    assert default_radii((2.0, 2.0), max_radius=10.0) == [10.0, 8.0, 6.0, 4.0]
    assert default_radii((1.6, 1.6, 2.0), max_radius=8.0, min_radius=4.0) == [8.0, 6.0, 4.0]
    with pytest.raises(ValueError, match='larger than max_radius'):
        default_radii((2.0, 2.0), max_radius=2.0)


@pytest.mark.parametrize('slice_axis', [None, 2])
def test_harmonic_background_is_removed(slice_axis):
    """A field that is harmonic inside the mask is removed entirely, in 2D and 3D."""
    mask = _ellipsoid_mask()
    local, out_mask = vsharp(
        _harmonic_background(),
        mask,
        VOXEL_SIZE,
        radii=RADII,
        slice_axis=slice_axis,
    )
    assert out_mask.any()
    assert not (out_mask & ~mask).any()
    assert np.all(local[~out_mask] == 0)
    assert np.abs(local[out_mask]).max() < 1e-8


def test_slice_offsets_need_2d():
    """Phase offsets that change from slice to slice are removed by 2D V-SHARP, not 3D."""
    rng = np.random.default_rng(0)
    offsets = rng.normal(0, 1, SHAPE[2])
    field = _harmonic_background() + offsets[np.newaxis, np.newaxis, :]
    mask = _ellipsoid_mask()

    local_2d, mask_2d = vsharp(field, mask, VOXEL_SIZE, radii=RADII, slice_axis=2)
    assert np.abs(local_2d[mask_2d]).max() < 1e-8

    local_3d, mask_3d = vsharp(field, mask, VOXEL_SIZE, radii=RADII)
    assert np.abs(local_3d[mask_3d]).max() > 0.1


def test_2d_mask_is_eroded_in_plane_only():
    """2D V-SHARP keeps the end slices of a slab mask, which 3D V-SHARP erodes."""
    mask = np.zeros(SHAPE, dtype=bool)
    mask[4:-4, 4:-4, 8:16] = True  # an 8-slice slab
    _, mask_2d = vsharp(np.zeros(SHAPE), mask, VOXEL_SIZE, radii=RADII, slice_axis=2)
    assert mask_2d[:, :, 8].any()
    assert mask_2d[:, :, 15].any()

    _, mask_3d = vsharp(np.zeros(SHAPE), mask, VOXEL_SIZE, radii=RADII)
    assert not mask_3d[:, :, 8].any()


@pytest.mark.parametrize('slice_axis', [None, 2])
def test_local_field_is_kept(slice_axis):
    """The local field of sources inside the mask survives the background removal."""
    mask = _ellipsoid_mask()
    true_local = _local_source()
    local, out_mask = vsharp(
        true_local + _harmonic_background(),
        mask,
        VOXEL_SIZE,
        radii=RADII,
        slice_axis=slice_axis,
    )
    r = np.corrcoef(local[out_mask], true_local[out_mask])[0, 1]
    assert r > 0.9


def test_4d_matches_volumes():
    """A 4D field gives the same result as each of its volumes on its own."""
    mask = _ellipsoid_mask()
    rng = np.random.default_rng(1)
    volumes = [_local_source() * rng.uniform(0.5, 2) + _harmonic_background() for _ in range(3)]
    local_4d, mask_4d = vsharp(np.stack(volumes, axis=-1), mask, VOXEL_SIZE, radii=RADII)
    assert local_4d.shape == (*SHAPE, 3)

    for i_vol, volume in enumerate(volumes):
        local_3d, mask_3d = vsharp(volume, mask, VOXEL_SIZE, radii=RADII)
        assert np.array_equal(mask_3d, mask_4d)
        assert np.allclose(local_4d[..., i_vol], local_3d)


def test_vsharp_errors():
    mask = _ellipsoid_mask()
    with pytest.raises(ValueError, match='shape of the mask'):
        vsharp(np.zeros((10, 10, 10)), mask, VOXEL_SIZE, radii=RADII)

    with pytest.raises(ValueError, match='slice_axis'):
        vsharp(np.zeros(SHAPE), mask, VOXEL_SIZE, radii=RADII, slice_axis=3)

    with pytest.raises(ValueError, match='No voxel of the mask'):
        vsharp(np.zeros(SHAPE), mask, VOXEL_SIZE, radii=[60.0])

    for threshold in (0.0, -0.1, 1.0):
        with pytest.raises(ValueError, match='threshold must be between 0 and 1'):
            vsharp(np.zeros(SHAPE), mask, VOXEL_SIZE, radii=RADII, threshold=threshold)


@pytest.mark.parametrize('threshold', [0.0, 1.0])
def test_vsharp_interface_rejects_threshold(threshold):
    """The interface refuses a threshold that would keep the zero frequency."""
    with pytest.raises(TraitError):
        VSHARP(threshold=threshold)


def test_vsharp_interface(tmp_path):
    """The interface reads the slice axis from the slice-encoding direction."""
    # Slices along the second axis (j), with offsets that change from slice to slice
    shape = (40, 24, 40)
    rng = np.random.default_rng(2)
    x, y, z = _coordinates(shape)
    # Harmonic in each i-k plane, plus offsets that change along j
    field = 0.3 * x + 0.1 * y - 0.2 * z + 0.01 * (x**2 - z**2)
    field = field + rng.normal(0, 1, shape[1])[np.newaxis, :, np.newaxis]
    field = np.stack([field, 2 * field], axis=-1)
    mask = _ellipsoid_mask(shape, semi_axes=(32.0, 20.0, 30.0))

    affine = np.diag([*VOXEL_SIZE, 1.0])
    nb.Nifti1Image(field.astype(np.float32), affine).to_filename(tmp_path / 'field.nii.gz')
    nb.Nifti1Image(mask.astype(np.uint8), affine).to_filename(tmp_path / 'mask.nii.gz')

    result = VSHARP(
        in_file=str(tmp_path / 'field.nii.gz'),
        mask_file=str(tmp_path / 'mask.nii.gz'),
        dimensions='2d',
        slice_encoding_direction='j-',
        radii=RADII,
    ).run(cwd=tmp_path)

    local_img = nb.load(result.outputs.out_file)
    assert local_img.get_data_dtype() == np.float32
    assert local_img.shape == field.shape
    out_mask = np.asanyarray(nb.load(result.outputs.out_mask).dataobj) > 0
    assert out_mask.any()
    assert np.abs(local_img.get_fdata()[out_mask]).max() < 1e-4
