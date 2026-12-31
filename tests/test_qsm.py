"""Tests for QSM of EPI data (fmripost_phase.utils.qsm, fmripost_phase.interfaces.qsm)."""

import shutil

import nibabel as nb
import numpy as np
import pytest
from traits.api import TraitError

from fmripost_phase.interfaces.qsm import VSHARP, MaskToRaw, QSMSeries, QSMTemporalMean
from fmripost_phase.utils.qsm import (
    default_radii,
    mflg_mask,
    noise_mask,
    phase_scale,
    phase_to_radians,
    robust_z,
    smv_kernel,
    temporal_mean,
    to_reference,
    to_volume,
    two_pass_masks,
    vsharp,
)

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


def test_noise_and_mflg_masks():
    """The noise mask drops noisy voxels, and the MFLG mask drops a steep field."""
    mask = _ellipsoid_mask()
    rng = np.random.default_rng(4)
    # Noisy air around a brain whose noise varies a little, with one dropout region
    noise = np.where(mask, rng.uniform(0.9, 1.1, SHAPE), 50.0)
    noise[18:22, 18:22, 10:14] = 20.0
    kept = noise_mask(noise, mask)
    assert not kept[20, 20, 12]
    # The threshold is the mean over the field of view, so the rest of the brain stays
    assert kept[mask].mean() > 0.95

    field = rng.normal(0, 0.01, SHAPE)  # a smooth local field, ...
    field[10, 20, 12] = 50.0  # ... and a spike: a steep local field
    kept = mflg_mask(field, mask, VOXEL_SIZE)
    assert not kept[11, 20, 12]
    assert kept[30, 20, 12]
    assert not (kept & ~mask).any()


def test_two_pass_masks():
    """The filled mask is the tight mask with its holes filled, within the field mask."""
    mask = _ellipsoid_mask()
    noise = np.where(mask, 1.0, 50.0)
    noise[18:22, 18:22, 10:14] = 100.0  # a noisy hole inside the brain
    tight, filled = two_pass_masks(mask, noise=noise)
    assert not tight[20, 20, 12]
    assert filled[20, 20, 12]
    assert not (filled & ~mask).any()
    assert not (tight & ~filled).any()


def _qsm_phantom(n_echoes, n_vols, rng):
    """A phantom series: two spheres of susceptibility with a background field."""
    shape = (48, 48, 32)
    voxel = 2.5
    x, y, z = _coordinates(shape, (voxel,) * 3)
    brain = (x / 50) ** 2 + (y / 55) ** 2 + (z / 35) ** 2 <= 1
    sphere = (x - 10) ** 2 + y**2 + z**2 <= 9**2
    chi = np.where(sphere, 0.1, 0.0)
    chi[(x + 15) ** 2 + (y - 10) ** 2 + z**2 <= 7**2] = -0.05

    # Field of the susceptibility (ppm), with B0 along z, computed on a padded grid
    padded = np.zeros([2 * n for n in shape])
    padded[: shape[0], : shape[1], : shape[2]] = chi
    k = np.meshgrid(*[np.fft.fftfreq(2 * n, voxel) for n in shape], indexing='ij')
    k2 = sum(ki**2 for ki in k)
    k2[0, 0, 0] = 1
    kernel = 1 / 3 - k[2] ** 2 / k2
    kernel[0, 0, 0] = 0
    local = np.fft.ifftn(kernel * np.fft.fftn(padded)).real[: shape[0], : shape[1], : shape[2]]
    total = local + 0.5 * (x**2 - y**2) / 50**2 + 0.2 * z / 35

    echo_times = [0.015 + 0.02 * i for i in range(n_echoes)]
    magnitude, phase = [], []
    for te in echo_times:
        signal = np.where(brain, 1000.0, 10.0) * np.exp(-te / 0.05)
        angle = 2 * np.pi * 42.577e6 * 3.0 * total * 1e-6 * te + 0.3
        mag_vols, phase_vols = [], []
        for _ in range(n_vols):
            noisy = (
                signal * np.exp(1j * angle)
                + rng.normal(0, 5, shape)
                + 1j * rng.normal(0, 5, shape)
            )
            mag_vols.append(np.abs(noisy))
            phase_vols.append(np.angle(noisy))

        magnitude.append(np.stack(mag_vols, axis=-1))
        phase.append(np.stack(phase_vols, axis=-1))

    return magnitude, phase, echo_times, chi, sphere, brain, voxel


def _write_identity_hmc(path, img, n_vols):
    import nitransforms as nt

    xfm = nt.linear.LinearTransformsMapping([np.eye(4)] * n_vols, reference=img)
    xfm.to_filename(path, fmt='itk')
    return str(path)


@pytest.mark.skipif(shutil.which('qsmxt') is None, reason='qsmxt is not installed')
@pytest.mark.parametrize(('n_echoes', 'two_pass'), [(3, True), (1, False)])
def test_qsm_series(tmp_path, n_echoes, two_pass):
    """The susceptibility of a phantom is recovered in every volume, with QSMxT.

    The multi-echo phase is in radians, with a given mask; the single-echo phase is coded
    as 12-bit integers, with a mask from the data and (identity) head-motion transforms.
    """
    rng = np.random.default_rng(3)
    magnitude, phase, echo_times, chi, sphere, brain, voxel = _qsm_phantom(n_echoes, 2, rng)
    affine = np.diag([voxel, voxel, voxel, 1.0])
    mag_files, phase_files = [], []
    for i_echo in range(n_echoes):
        mag_files.append(str(tmp_path / f'mag{i_echo}.nii.gz'))
        phase_files.append(str(tmp_path / f'phase{i_echo}.nii.gz'))
        nb.Nifti1Image(magnitude[i_echo].astype(np.float32), affine).to_filename(mag_files[-1])
        echo_phase = phase[i_echo]
        if n_echoes == 1:
            echo_phase = np.clip(np.round(echo_phase / np.pi * 4096), -4096, 4095)

        nb.Nifti1Image(echo_phase.astype(np.float32), affine).to_filename(phase_files[-1])

    kwargs = {}
    if n_echoes > 1:
        nb.Nifti1Image(brain.astype(np.uint8), affine).to_filename(tmp_path / 'mask.nii.gz')
        kwargs['mask_file'] = str(tmp_path / 'mask.nii.gz')
    else:
        img = nb.load(mag_files[0])
        kwargs['hmc_xfm'] = _write_identity_hmc(tmp_path / 'hmc.txt', img, 2)

    result = QSMSeries(
        magnitude=mag_files,
        phase=phase_files,
        echo_times=echo_times,
        field_strength=3.0,
        max_radius=10.0,
        two_pass=two_pass,
        # Both volumes at once
        n_threads=2,
        **kwargs,
    ).run(cwd=tmp_path)
    assert not list((tmp_path / 'qsm_volumes').glob('vol-*'))

    qsm = nb.load(result.outputs.out_file).get_fdata()
    masks = nb.load(result.outputs.volume_masks).get_fdata() > 0
    assert qsm.shape == (*chi.shape, 2)
    assert masks.shape == qsm.shape
    assert not (qsm[~masks]).any()
    start = nb.load(result.outputs.mask_file).get_fdata() > 0
    assert not (start & ~brain).any()
    for i_vol in range(2):
        volume = qsm[..., i_vol]
        defined = masks[..., i_vol]
        assert not (defined & ~start).any()
        # Most of the mask is kept, and the sphere stands out from the tissue around it
        assert defined[start].mean() > 0.5
        assert (defined & sphere).sum() > 0.5 * sphere.sum()
        assert volume[defined & sphere].mean() > 0.05
        assert np.corrcoef(volume[defined], chi[defined])[0, 1] > 0.6


def _write_phantom(tmp_path, n_echoes, n_vols):
    rng = np.random.default_rng(5)
    magnitude, phase, echo_times, _, _, brain, voxel = _qsm_phantom(n_echoes, n_vols, rng)
    affine = np.diag([voxel, voxel, voxel, 1.0])
    mag_files, phase_files = [], []
    for i_echo in range(n_echoes):
        mag_files.append(str(tmp_path / f'mag{i_echo}.nii.gz'))
        phase_files.append(str(tmp_path / f'phase{i_echo}.nii.gz'))
        nb.Nifti1Image(magnitude[i_echo].astype(np.float32), affine).to_filename(mag_files[-1])
        nb.Nifti1Image(phase[i_echo].astype(np.float32), affine).to_filename(phase_files[-1])

    return mag_files, phase_files, echo_times, brain, affine


@pytest.mark.skipif(shutil.which('qsmxt') is None, reason='qsmxt is not installed')
def test_qsm_series_parallel_matches_serial(tmp_path):
    """Volumes reconstructed at once give the same series as one after another."""
    mag_files, phase_files, echo_times, brain, affine = _write_phantom(tmp_path, 1, 3)
    nb.Nifti1Image(brain.astype(np.uint8), affine).to_filename(tmp_path / 'mask.nii.gz')
    outputs = []
    for n_threads in (1, 3):
        cwd = tmp_path / f'threads-{n_threads}'
        cwd.mkdir()
        result = QSMSeries(
            magnitude=mag_files,
            phase=phase_files,
            echo_times=echo_times,
            field_strength=3.0,
            mask_file=str(tmp_path / 'mask.nii.gz'),
            max_radius=10.0,
            two_pass=False,
            n_threads=n_threads,
        ).run(cwd=cwd)
        outputs.append(
            (
                nb.load(result.outputs.out_file).get_fdata(),
                nb.load(result.outputs.volume_masks).get_fdata(),
            )
        )

    np.testing.assert_array_equal(outputs[0][1], outputs[1][1])
    np.testing.assert_allclose(outputs[0][0], outputs[1][0], atol=1e-6)
    # Each volume is its own reconstruction, not a copy of another
    assert not np.array_equal(outputs[1][0][..., 0], outputs[1][0][..., 1])


@pytest.mark.skipif(shutil.which('qsmxt') is None, reason='qsmxt is not installed')
def test_qsm_series_parallel_error(tmp_path):
    """A volume that fails stops the reconstruction with its error."""
    mag_files, phase_files, echo_times, brain, affine = _write_phantom(tmp_path, 1, 2)
    nb.Nifti1Image(np.zeros(brain.shape, np.uint8), affine).to_filename(tmp_path / 'm.nii.gz')
    with pytest.raises((RuntimeError, ValueError)):
        QSMSeries(
            magnitude=mag_files,
            phase=phase_files,
            echo_times=echo_times,
            field_strength=3.0,
            mask_file=str(tmp_path / 'm.nii.gz'),
            n_threads=2,
        ).run(cwd=tmp_path)


def test_qsm_series_checks_echoes(tmp_path):
    img = nb.Nifti1Image(np.zeros((4, 4, 4, 2), dtype=np.float32), np.eye(4))
    img.to_filename(tmp_path / 'a.nii.gz')
    with pytest.raises(ValueError, match='one of each per echo'):
        QSMSeries(
            magnitude=[str(tmp_path / 'a.nii.gz')] * 2,
            phase=[str(tmp_path / 'a.nii.gz')],
            echo_times=[0.01, 0.02],
            field_strength=3.0,
        ).run(cwd=tmp_path)


def test_qsm_series_checks_grids(tmp_path):
    """Echoes on different grids, or transforms for other volumes, are refused."""
    data = np.zeros((4, 4, 4, 2), dtype=np.float32)
    nb.Nifti1Image(data, np.eye(4)).to_filename(tmp_path / 'a.nii.gz')
    nb.Nifti1Image(data, np.diag([2.0, 1.0, 1.0, 1.0])).to_filename(tmp_path / 'b.nii.gz')
    with pytest.raises(ValueError, match='same shape and affine'):
        QSMSeries(
            magnitude=[str(tmp_path / 'a.nii.gz'), str(tmp_path / 'b.nii.gz')],
            phase=[str(tmp_path / 'a.nii.gz')] * 2,
            echo_times=[0.01, 0.02],
            field_strength=3.0,
        ).run(cwd=tmp_path)

    hmc = _write_identity_hmc(tmp_path / 'hmc.txt', nb.load(tmp_path / 'a.nii.gz'), 3)
    with pytest.raises(ValueError, match='3 head-motion transforms, for 2 volumes'):
        QSMSeries(
            magnitude=[str(tmp_path / 'a.nii.gz')],
            phase=[str(tmp_path / 'a.nii.gz')],
            echo_times=[0.01],
            field_strength=3.0,
            hmc_xfm=hmc,
        ).run(cwd=tmp_path)


def test_phase_to_radians():
    """Every echo gets the same fixed scale, whatever range its values span."""
    assert phase_to_radians(np.array([-100.0, 100.0])).tolist() == pytest.approx(
        [-100 * np.pi / 4096, 100 * np.pi / 4096]
    )
    assert phase_to_radians(np.array([-3.0, 3.0])).tolist() == [-3.0, 3.0]
    with pytest.raises(ValueError, match='Cannot tell the units'):
        phase_to_radians(np.array([0.5, 10.5]))

    with pytest.raises(ValueError, match='Cannot tell the units'):
        phase_to_radians(np.array([0, 8191]))

    with pytest.raises(ValueError, match='no finite values'):
        phase_to_radians(np.array([np.nan]))

    # Decided from every echo together
    assert phase_scale(np.array([-3, 2]), np.array([-4000, 4000])) == np.pi / 4096
    assert phase_scale(np.array([-3.0, 2.0]), np.array([0.5, 3.1])) == 1.0
    with pytest.raises(ValueError, match='Cannot tell the units'):
        # Integers with radians
        phase_scale(np.array([-4000, 4000]), np.array([0.5, 3.1]))

    # 12-bit data stored with a NIfTI scale factor are not integers, but span the range
    scaled = np.arange(65536, dtype=np.uint16)[::97] * np.float32(8190 / 65535) - 4096
    assert phase_scale(scaled) == np.pi / 4096
    with pytest.raises(ValueError, match='Cannot tell the units'):
        # Degrees: not integers, and spanning less than half the 12-bit range
        phase_scale(np.array([-179.5, 0.5, 179.5]))

    with pytest.raises(ValueError, match='Cannot tell the units'):
        # Beyond the 12-bit range
        phase_scale(np.array([-4096, 4096]))

    # The scale factor of ds006185 (float32 in the header) takes the largest stored value
    # just past -4096, by rounding
    rounded = np.array([0, 30000, 65535]) * -0.12497138977050781 + 4094
    assert rounded.min() < -4096
    assert phase_scale(rounded) == np.pi / 4096
    assert phase_scale(-rounded - 1) == np.pi / 4096
    with pytest.raises(ValueError, match='Cannot tell the units'):
        # Further beyond the range than rounding explains
        phase_scale(np.array([-4096.1, 0.5, 4094.0]))

    # Unsigned 12-bit integers cover the whole circle, decided from every echo together
    assert phase_scale(np.array([0, 4095])) == 2 * np.pi / 4096
    assert phase_scale(np.array([100, 1500]), np.array([0, 4000])) == 2 * np.pi / 4096
    # Positive integers spanning less than half of [0, 4095] stay signed 12-bit
    assert phase_scale(np.array([0, 1000])) == np.pi / 4096
    # Any negative value makes them signed
    assert phase_scale(np.array([-1, 4095])) == np.pi / 4096


def test_mask_follows_head_motion():
    """A mask moves to where the head is in a volume, and back to the reference."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-10, 5, 3]
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[8:12, 8:12, 8:12] = True
    # The head moved 4 mm along x in the volume: a point of the reference is 4 mm
    # further along x there
    matrix = np.eye(4)
    matrix[0, 3] = 4.0
    moved = to_volume(mask, matrix, affine)
    assert np.array_equal(np.argwhere(moved), np.argwhere(mask) + [2, 0, 0])
    back = to_reference(moved.astype(float), matrix, affine, order=0) > 0.5
    assert np.array_equal(back, mask)


def test_temporal_mean_masks():
    series = np.ones((2, 2, 2, 3))
    with pytest.raises(ValueError, match='do not match'):
        temporal_mean(series, masks=np.ones((2, 2, 2, 2)))

    # Values that are not finite are not data, with or without masks
    values = np.array([[[[1.0, np.nan, 3.0, np.inf]]]])
    assert temporal_mean(values, min_fraction=0).ravel().tolist() == [2.0]
    masked = temporal_mean(values, min_fraction=0, masks=np.ones(values.shape))
    assert masked.ravel().tolist() == [2.0]
    _, deviation = temporal_mean(values, min_fraction=0, return_deviation=True)
    assert np.isnan(deviation[[1, 3]]).all()

    # Voxels outside every mask stay zero, whatever the fraction required
    masks = np.zeros_like(series)
    masks[0, 0, 0] = [1.0, 0.0, 0.0]
    mean = temporal_mean(series, masks=masks, min_fraction=0.0)
    assert np.isfinite(mean).all()
    assert mean[0, 0, 0] == 1.0
    assert not mean[1, 1, 1]


def test_qsm_temporal_mean(tmp_path):
    series = np.zeros((3, 3, 3, 4), dtype=np.float32)
    series[1, 1, 1] = [9.0, 1.0, 3.0, 0.0]
    series[0, 0, 0] = [0.0, 0.0, 0.0, 2.0]
    nb.Nifti1Image(series, np.eye(4)).to_filename(tmp_path / 'qsm.nii.gz')
    result = QSMTemporalMean(in_file=str(tmp_path / 'qsm.nii.gz'), skip_vols=1).run(cwd=tmp_path)
    mean = nb.load(result.outputs.out_file)
    assert mean.shape == (3, 3, 3)
    assert mean.get_fdata()[1, 1, 1] == pytest.approx(2.0)
    assert mean.get_fdata()[0, 0, 0] == 0

    # With masks, voxels at the mask's edge are averaged only where they were inside it
    masks = np.zeros_like(series)
    masks[1, 1, 1] = [1.0, 1.0, 0.4, 0.9]
    masks[0, 0, 0] = [1.0, 1.0, 1.0, 1.0]
    nb.Nifti1Image(masks, np.eye(4)).to_filename(tmp_path / 'masks.nii.gz')
    result = QSMTemporalMean(
        in_file=str(tmp_path / 'qsm.nii.gz'),
        mask_file=str(tmp_path / 'masks.nii.gz'),
        skip_vols=1,
    ).run(cwd=tmp_path)
    mean = nb.load(result.outputs.out_file).get_fdata()
    assert mean[1, 1, 1] == pytest.approx(0.5)
    assert mean[0, 0, 0] == pytest.approx(2 / 3)


def _distorted_box(tmp_path, pe_dir, hz=30):
    """A box mask on a raw grid, and the same box after fMRIPrep's distortion correction."""
    from fmripost.interfaces.nipost import NiPostResample

    shape = (32, 36, 20)
    # LAS, as from most scanners, so the phase-encoding polarity is flipped by nipost
    affine = np.diag([-2.5, 2.5, 2.5, 1.0])
    affine[:3, 3] = [40.0, -45.0, -25.0]
    box = np.zeros(shape, dtype=np.float32)
    box[8:24, 9:27, 5:15] = 1
    raw = tmp_path / 'raw.nii.gz'
    nb.Nifti1Image(np.stack([box, box], axis=-1), affine).to_filename(raw)

    # A smooth fieldmap (hz is its typical magnitude): shifts of a few voxels, no folding
    rng = np.random.default_rng(0)
    coeff_affine = np.diag([40.0, 40.0, 40.0, 1.0])
    coeff_affine[:3, 3] = [-80.0, -80.0, -80.0]
    coeffs = tmp_path / 'coeff.nii.gz'
    nb.Nifti1Image((hz * rng.standard_normal((5, 5, 5))).astype('f4'), coeff_affine).to_filename(
        coeffs
    )
    run2fmap = tmp_path / 'run2fmap.txt'
    import nitransforms as nt

    nt.linear.Affine(np.eye(4)).to_filename(run2fmap, fmt='itk')
    metadata = {'PhaseEncodingDirection': pe_dir, 'TotalReadoutTime': 0.05}
    corrected = NiPostResample(
        bold_file=str(raw),
        metadata=metadata,
        target_ref=str(raw),
        run2fmap_xfm=str(run2fmap),
        fmap_coeffs=[str(coeffs)],
        order=1,
    ).run(cwd=tmp_path)
    mask = nb.load(corrected.outputs.out_file).get_fdata()[..., 0] > 0.5
    mask_file = tmp_path / 'boldref_mask.nii.gz'
    nb.Nifti1Image(mask.astype(np.uint8), affine).to_filename(mask_file)
    return {
        'raw': str(raw),
        'box': box > 0,
        'mask': mask,
        'mask_file': str(mask_file),
        'metadata': metadata,
        'coeffs': str(coeffs),
        'run2fmap': str(run2fmap),
    }


@pytest.mark.filterwarnings('ignore:Reference space not set:UserWarning')
@pytest.mark.parametrize('pe_dir', ['j', 'j-', 'i'])
def test_mask_to_raw(tmp_path, pe_dir):
    """fMRIPrep's corrected mask is brought back onto the raw, distorted grid."""
    data = _distorted_box(tmp_path, pe_dir, hz=60)
    # The distortion moved the box
    assert (data['mask'] != data['box']).sum() > 0.05 * data['box'].sum()

    result = MaskToRaw(
        mask_file=data['mask_file'],
        bold_file=data['raw'],
        metadata=data['metadata'],
        run2fmap_xfm=data['run2fmap'],
        fmap_coeffs=[data['coeffs']],
        erode=0,
    ).run(cwd=tmp_path)
    raw_mask = nb.load(result.outputs.out_file).get_fdata() > 0
    mismatch = (raw_mask != data['box']).sum()
    # Only voxels at the box's edges, where the interpolation rounds, may differ
    assert mismatch < 0.02 * data['box'].sum()
    assert mismatch < 0.2 * (data['mask'] != data['box']).sum()


@pytest.mark.filterwarnings('ignore:Reference space not set:UserWarning')
def test_mask_to_raw_without_fieldmap(tmp_path):
    """Without a fieldmap, the mask is resampled to the raw grid, then eroded."""
    raw_affine = np.diag([3.0, 3.0, 3.0, 1.0])
    raw = tmp_path / 'raw.nii.gz'
    nb.Nifti1Image(np.zeros((20, 20, 20, 2), np.float32), raw_affine).to_filename(raw)
    # The BOLD reference has a finer grid, shifted by half a raw voxel
    ref_affine = np.diag([1.5, 1.5, 1.5, 1.0])
    ref_affine[:3, 3] = 1.5
    mask = np.zeros((40, 40, 40), np.uint8)
    mask[10:30, 12:32, 8:28] = 1
    nb.Nifti1Image(mask, ref_affine).to_filename(tmp_path / 'mask.nii.gz')

    for erode, expected in ((0, (10, 10, 10)), (1, (8, 8, 8))):
        result = MaskToRaw(
            mask_file=str(tmp_path / 'mask.nii.gz'),
            bold_file=str(raw),
            metadata={},
            erode=erode,
        ).run(cwd=tmp_path)
        raw_mask = nb.load(result.outputs.out_file).get_fdata() > 0
        extent = tuple(int(n) for n in np.ptp(np.argwhere(raw_mask), axis=0) + 1)
        assert extent == expected


def test_temporal_mean_trim_and_exclude():
    """A trimmed mean resists outlying volumes, and excluded volumes are left out."""
    rng = np.random.default_rng(0)
    series = rng.normal(0.1, 0.01, (6, 5, 4, 40))
    # Two volumes gone wrong
    series[..., 7] += 1.0
    series[..., 21] += 0.8
    plain = temporal_mean(series)
    trimmed, deviation = temporal_mean(series, trim=0.1, return_deviation=True)
    assert np.abs(plain - 0.1).max() > 0.01
    assert np.abs(trimmed - 0.1).max() < 0.01
    scores = robust_z(deviation)
    assert set(np.flatnonzero(scores > 5)) == {7, 21}

    # Leaving the volumes out gives the mean of the others, and they are still scored
    exclude = np.zeros(40, dtype=bool)
    exclude[[7, 21]] = True
    mean, deviation = temporal_mean(series, exclude=exclude, return_deviation=True)
    np.testing.assert_allclose(mean, np.delete(series, [7, 21], axis=-1).mean(axis=-1))
    assert set(np.flatnonzero(robust_z(deviation) > 5)) == {7, 21}

    # The chunks give the same result as one pass
    np.testing.assert_allclose(temporal_mean(series, trim=0.1, chunk_size=100), trimmed)
    with pytest.raises(ValueError, match='Every steady-state volume is excluded'):
        temporal_mean(series, exclude=np.ones(40, dtype=bool))

    with pytest.raises(ValueError, match='trim must be'):
        temporal_mean(series, trim=0.5)


def test_qsm_temporal_mean_fd(tmp_path):
    """Volumes with too much head motion are left out, and recorded in the metadata."""
    rng = np.random.default_rng(0)
    series = rng.normal(0.1, 0.01, (3, 3, 3, 6)).astype(np.float32)
    series[..., 4] = 5.0
    nb.Nifti1Image(series, np.eye(4)).to_filename(tmp_path / 'qsm.nii.gz')
    confounds = tmp_path / 'confounds.tsv'
    fd = ['n/a', '0.1', '0.9', '0.2', '0.7', '0.1']
    confounds.write_text('framewise_displacement\tother\n' + ''.join(f'{v}\t0\n' for v in fd))
    result = QSMTemporalMean(
        in_file=str(tmp_path / 'qsm.nii.gz'),
        skip_vols=1,
        trim=0.0,
        confounds_file=str(confounds),
        fd_thresh=0.5,
        metadata={'Units': 'ppm'},
    ).run(cwd=tmp_path)
    expected = series[..., [1, 3, 5]].mean(axis=-1)
    np.testing.assert_allclose(nb.load(result.outputs.out_file).get_fdata(), expected, rtol=1e-5)
    meta = result.outputs.out_meta
    assert meta['Units'] == 'ppm'
    assert meta['ExcludedVolumes'] == [2, 4]
    assert meta['FramewiseDisplacementThreshold'] == 0.5
    assert meta['TrimFraction'] == 0.0
    assert len(meta['VolumeOutlierScores']) == 6
    assert meta['VolumeOutlierScores'][0] is None
    assert meta['VolumeOutlierScores'][4] > 5

    confounds.write_text('other\n' + '0\n' * 6)
    with pytest.raises(ValueError, match='no framewise_displacement'):
        QSMTemporalMean(
            in_file=str(tmp_path / 'qsm.nii.gz'),
            confounds_file=str(confounds),
            fd_thresh=0.5,
        ).run(cwd=tmp_path)


@pytest.mark.parametrize(
    ('desc', 'shape', 'expected'),
    [
        ('fQSM', (4, 4, 4, 3), 'sub-01_task-rest_space-T1w_desc-fQSM_Chimap.nii.gz'),
        (None, (4, 4, 4), 'sub-01_task-rest_space-T1w_Chimap.nii.gz'),
        ('veinmask', (4, 4, 4), 'sub-01_task-rest_space-T1w_desc-veinmask_mask.nii.gz'),
    ],
)
def test_qsm_output_names(tmp_path, desc, shape, expected):
    """The derivatives sink names the susceptibility maps, without echo or part."""
    from fmripost_phase.interfaces.bids import DerivativesDataSink

    in_file = tmp_path / 'qsm.nii.gz'
    nb.Nifti1Image(np.zeros(shape, np.float32), np.eye(4)).to_filename(in_file)
    sink = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        source_file='sub-01/func/sub-01_task-rest_echo-1_part-mag_bold.nii.gz',
        in_file=str(in_file),
        suffix='mask' if desc == 'veinmask' else 'Chimap',
        dismiss_entities=['echo', 'part'],
        space='T1w',
        compress=True,
        meta_dict={'Units': 'ppm'},
    )
    if desc:
        sink.inputs.desc = desc

    result = sink.run(cwd=tmp_path)
    out_file = result.outputs.out_file
    out_file = out_file[0] if isinstance(out_file, list) else out_file
    assert out_file.endswith(f'sub-01/func/{expected}')
    assert (tmp_path / 'out' / 'sub-01' / 'func' / expected.replace('.nii.gz', '.json')).exists()


@pytest.mark.parametrize(('with_confounds', 'with_aseg'), [(True, True), (False, False)])
def test_epi_qsm_plot(tmp_path, with_confounds, with_aseg):
    """The EPI-QSM reportlet, with or without the FD trace and the outlines."""
    from pathlib import Path

    from fmripost_phase.interfaces.plotting import EPIQSMPlot

    rng = np.random.default_rng(0)
    chi = np.zeros((20, 20, 12), dtype=np.float32)
    chi[4:16, 4:16, 2:10] = rng.normal(0, 0.05, (12, 12, 8))
    in_file = tmp_path / 'chi.nii.gz'
    nb.Nifti1Image(chi, np.diag([2.0, 2.0, 2.0, 1.0])).to_filename(in_file)
    metadata = {
        'TrimFraction': 0.1,
        'ExcludedVolumes': [4, 5],
        'VolumeOutlierScores': [None, 3.0, 1.0, -0.5, 2.5, 0.0, -1.0, 0.2],
    }
    inputs = {'in_file': str(in_file), 'metadata': metadata}
    if with_confounds:
        confounds = tmp_path / 'confounds.tsv'
        fd = ['n/a', '0.1', '0.05', '0.1', '0.4', '0.3', '0.1', '0.05']
        confounds.write_text('framewise_displacement\n' + '\n'.join(fd) + '\n')
        inputs.update(confounds_file=str(confounds), fd_thresh=0.2)

    if with_aseg:
        # A putamen and a ventricle, FreeSurfer labels 12 and 4
        aseg = np.zeros(chi.shape, dtype=np.int16)
        aseg[6:9, 6:9, 4:7] = 12
        aseg[11:13, 10:14, 5:8] = 4
        aseg_file = tmp_path / 'aseg.nii.gz'
        nb.Nifti1Image(aseg, np.diag([2.0, 2.0, 2.0, 1.0])).to_filename(aseg_file)
        inputs['segmentation'] = str(aseg_file)
        veins_file = tmp_path / 'veins.nii.gz'
        nb.Nifti1Image((chi > 0.1).astype(np.uint8), np.diag([2.0, 2.0, 2.0, 1.0])).to_filename(
            veins_file
        )
        inputs['vein_mask'] = str(veins_file)

    result = EPIQSMPlot(**inputs).run(cwd=tmp_path)

    out_report = Path(result.outputs.out_report)
    assert out_report.suffix == '.svg'
    assert out_report.stat().st_size > 1000


def _vein_phantom():
    """A map with noise, a smooth background, a vein along y, and an iron-rich nucleus."""
    shape = (40, 40, 30)
    chi = np.random.default_rng(0).normal(0, 0.02, shape)
    # As strong as the vein, but smooth
    chi += np.linspace(-0.15, 0.15, shape[0])[:, None, None]
    vein = np.zeros(shape, dtype=bool)
    vein[10, 5:35, 15] = True
    nucleus = np.zeros(shape, dtype=bool)
    nucleus[26:30, 18:22, 13:17] = True
    chi[vein | nucleus] += 0.15
    chi[:3] = 0
    return chi, vein, nucleus


def test_vein_mask():
    """The vein is found over the smooth background, and the iron-rich nucleus left out."""
    from fmripost_phase.utils.qsm import vein_mask

    chi, vein, nucleus = _vein_phantom()
    defined = chi != 0
    veins = vein_mask(chi, (2, 2, 2), exclude=nucleus)
    assert veins[vein].mean() > 0.9
    assert not veins[nucleus].any()
    assert not veins[~defined].any()
    assert veins[defined & ~vein].mean() < 0.005

    # The nucleus is as susceptible as a vein
    assert vein_mask(chi, (2, 2, 2))[nucleus].mean() > 0.5
    # The scale of the map does not matter, nor values that are not finite
    np.testing.assert_array_equal(vein_mask(10 * chi, (2, 2, 2), exclude=nucleus), veins)
    chi[~defined] = np.nan
    np.testing.assert_array_equal(vein_mask(chi, (2, 2, 2), exclude=nucleus), veins)


def test_vein_mask_gradient_at_edges():
    """A smooth gradient is not a vein, at the edge of the brain nor next to a nucleus."""
    from fmripost_phase.utils.qsm import vein_mask

    x, y, z = np.meshgrid(*[np.arange(n) for n in (40, 40, 30)], indexing='ij')
    radius = np.sqrt((x - 19.5) ** 2 + (y - 19.5) ** 2 + (z - 14.5) ** 2)
    brain = (radius < 13) & (radius > 3)
    nucleus = np.zeros(brain.shape, dtype=bool)
    nucleus[24:28, 17:23, 12:17] = True
    chi = 0.05 * (x - 5) + np.random.default_rng(0).normal(0, 0.02, brain.shape)
    chi[~brain] = 0
    veins = vein_mask(chi, (2, 2, 2), exclude=nucleus)
    # Noise alone exceeds 3 standard deviations in 0.1% of the voxels. Subtracting a
    # Gaussian average instead of a linear fit gives 0.6%
    assert veins[brain].mean() < 0.003


def test_vein_mask_flat():
    """One slice does not define a gradient across slices, but veins are still found."""
    from fmripost_phase.utils.qsm import vein_mask

    chi = np.random.default_rng(0).normal(0.1, 0.02, (30, 30, 1))
    chi[10, 5:25] += 0.3
    assert vein_mask(chi, (2, 2, 2))[10, 5:25].mean() > 0.9


def test_vein_mask_empty():
    from fmripost_phase.utils.qsm import vein_mask

    assert not vein_mask(np.zeros((4, 4, 4)), (2, 2, 2)).any()


def test_vein_mask_interface(tmp_path):
    """The interface leaves out the iron-rich labels, and checks the grids."""
    from fmripost_phase.interfaces.qsm import VeinMask

    chi, vein, nucleus = _vein_phantom()
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    chi_file, aseg_file = str(tmp_path / 'chi.nii.gz'), str(tmp_path / 'aseg.nii.gz')
    nb.Nifti1Image(chi.astype(np.float32), affine).to_filename(chi_file)
    nb.Nifti1Image(np.where(nucleus, 13, 2).astype(np.int16), affine).to_filename(aseg_file)

    result = VeinMask(
        in_file=chi_file,
        segmentation=aseg_file,
        metadata={'Type': 'ROI'},
        average_metadata={'Units': 'ppm', 'ExcludedVolumes': [4], 'TrimFraction': 0.1},
    ).run(cwd=tmp_path)
    # What was averaged, but not what only describes the map
    assert result.outputs.out_meta == {
        'Type': 'ROI',
        'ExcludedVolumes': [4],
        'TrimFraction': 0.1,
    }
    img = nb.load(result.outputs.out_file)
    veins = np.asanyarray(img.dataobj)
    assert img.get_data_dtype() == np.uint8
    np.testing.assert_array_equal(img.affine, affine)
    assert veins[vein].mean() > 0.9
    assert not veins[nucleus].any()

    # Without the segmentation, nor any vein
    nb.Nifti1Image(np.zeros((4, 4, 4), np.float32), affine).to_filename(chi_file)
    result = VeinMask(in_file=chi_file).run(cwd=tmp_path)
    assert not np.asanyarray(nb.load(result.outputs.out_file).dataobj).any()

    with pytest.raises(ValueError, match='not on the grid'):
        VeinMask(in_file=chi_file, segmentation=aseg_file).run(cwd=tmp_path)
