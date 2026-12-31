"""Tests for fmripost_phase.interfaces.complex."""

import nibabel as nb
import numpy as np
from scipy import ndimage

from fmripost_phase.interfaces.complex import CartesianToPolar, PolarToCartesian


def _resample_through_complex(tmp_path, magnitude, phase, shift):
    """Convert to real and imaginary parts, shift them (cubic), and convert back."""
    affine = np.eye(4)
    mag_img = nb.Nifti1Image(magnitude, affine)
    mag_img.to_filename(tmp_path / 'mag.nii.gz')
    nb.Nifti1Image(phase, affine).to_filename(tmp_path / 'phase.nii.gz')
    cartesian = PolarToCartesian(
        magnitude=str(tmp_path / 'mag.nii.gz'),
        phase=str(tmp_path / 'phase.nii.gz'),
    ).run(cwd=tmp_path)

    for part in ('real', 'imaginary'):
        img = nb.load(getattr(cartesian.outputs, part))
        assert img.get_data_dtype() == np.float32
        shifted = ndimage.shift(img.get_fdata(), shift, order=3, mode='nearest')
        shifted_img = nb.Nifti1Image(shifted.astype(np.float32), affine)
        shifted_img.to_filename(tmp_path / f'{part}_s.nii.gz')

    polar = CartesianToPolar(
        real=str(tmp_path / 'real_s.nii.gz'),
        imaginary=str(tmp_path / 'imaginary_s.nii.gz'),
    ).run(cwd=tmp_path)
    return polar.outputs


def test_roundtrip_int16_magnitude(tmp_path):
    """An int16 magnitude gives float32 real and imaginary parts, and comes back intact."""
    rng = np.random.default_rng(0)
    magnitude = rng.integers(100, 3000, (6, 6, 6, 3)).astype(np.int16)
    phase = rng.uniform(-np.pi, np.pi, (6, 6, 6, 3)).astype(np.float32)
    out = _resample_through_complex(tmp_path, magnitude, phase, shift=0)

    assert np.allclose(nb.load(out.magnitude).get_fdata(), magnitude, rtol=1e-5)
    back = nb.load(out.phase).get_fdata()
    assert np.allclose(np.angle(np.exp(1j * (back - phase))), 0, atol=1e-4)


def test_interpolation_across_a_wrap(tmp_path):
    """Interpolating the real and imaginary parts does not blend values across a phase wrap,
    as interpolating the phase itself does."""
    # A phase ramp along x that wraps from pi to -pi, with a constant magnitude
    x = np.arange(16)
    true_phase = 0.9 * x - 7.0  # 0.9 rad per voxel
    phase = np.angle(np.exp(1j * true_phase))[:, None, None] * np.ones((16, 4, 4))
    magnitude = np.full((16, 4, 4), 1000.0, dtype=np.float32)
    shift = (0.5, 0, 0)  # half a voxel along x
    out = _resample_through_complex(tmp_path, magnitude, phase.astype(np.float32), shift)

    expected = np.angle(np.exp(1j * (true_phase - 0.9 * 0.5)))
    inner = slice(3, 13)  # away from the edges of the field of view
    resampled = nb.load(out.phase).get_fdata()[inner, 1, 1]
    complex_error = np.angle(np.exp(1j * (resampled - expected[inner])))
    direct = ndimage.shift(phase, shift, order=3, mode='nearest')[inner, 1, 1]
    direct_error = np.angle(np.exp(1j * (direct - expected[inner])))

    assert np.abs(complex_error).max() < 0.05
    assert np.abs(direct_error).max() > 1


def test_delta_phase_matches_complex_division():
    """The phase change is Arg(exp(i*phase[t]) / exp(i*phase[ref])), ref the middle volume."""
    from fmripost_phase.utils.complex import delta_phase

    rng = np.random.default_rng(0)
    static = rng.uniform(-np.pi, np.pi, (4, 4, 1))
    change = 0.2 * np.sin(np.linspace(0, 4 * np.pi, 21))  # zero at the middle volume
    phase = np.angle(np.exp(1j * (static + change)))  # wrapped

    delta = delta_phase(phase)
    expected = np.angle(np.exp(1j * phase) / np.exp(1j * phase[..., 10:11]))
    assert delta.shape == phase.shape
    assert np.allclose(delta, expected)
    # The static phase cancels, so the change is recovered in every voxel
    assert np.allclose(delta, np.broadcast_to(change, delta.shape))


def test_delta_phase_wraps():
    """Changes beyond pi from the reference wrap, without unwrapping."""
    from fmripost_phase.utils.complex import delta_phase

    phase = np.array([[0.0, 2.0, 4.0]])
    assert np.allclose(delta_phase(phase), [[-2.0, 0.0, 2.0]])
    # The middle of the two steady-state volumes is the last one
    delta = delta_phase(phase, skip_vols=1)
    assert np.allclose(delta, [[np.angle(np.exp(-4j)), -2.0, 0.0]])


def test_delta_phase_skip_vols():
    """Non-steady-state volumes are left out when choosing the middle volume, but kept."""
    from fmripost_phase.utils.complex import delta_phase

    phase = np.array([[0.5, 0.5, 0.1, 0.2, 0.3]])
    # The middle of all five volumes is the third; of the last three, the fourth
    assert np.allclose(delta_phase(phase), phase - 0.1)
    assert np.allclose(delta_phase(phase, skip_vols=2), phase - 0.2)
    # With only non-steady-state volumes, the middle of all of them is used
    assert np.allclose(delta_phase(phase, skip_vols=5), phase - 0.1)


def test_delta_phase_interface(tmp_path):
    """DeltaPhase writes float32 phase changes, in radians, on the phase's grid."""
    from fmripost_phase.interfaces.complex import DeltaPhase

    rng = np.random.default_rng(0)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    static = rng.uniform(-np.pi, np.pi, (3, 3, 3, 1))
    change = np.linspace(-0.3, 0.3, 7)  # zero at the middle volume
    phase = np.angle(np.exp(1j * (static + change))).astype(np.float32)
    nb.Nifti1Image(phase, affine).to_filename(tmp_path / 'phase.nii.gz')

    result = DeltaPhase(phase=str(tmp_path / 'phase.nii.gz')).run(cwd=tmp_path)

    img = nb.load(result.outputs.out_file)
    assert img.get_data_dtype() == np.float32
    assert np.allclose(img.affine, affine)
    assert np.allclose(img.get_fdata(), np.broadcast_to(change, img.shape), atol=1e-5)

    # The changes stay below pi/2, so no volume is near wrapping
    fraction = nb.load(result.outputs.wrap_fraction)
    assert fraction.shape == (3, 3, 3)
    assert fraction.get_data_dtype() == np.float32
    assert np.allclose(fraction.affine, affine)
    assert np.all(fraction.get_fdata() == 0)


def test_wrap_fraction():
    """The fraction counts the steady-state volumes with |delta| above the threshold."""
    from fmripost_phase.utils.complex import delta_phase, wrap_fraction

    # A slow drift of 6 rad over the run nears wrapping at the ends, relative to the middle
    drift = np.linspace(-3.0, 3.0, 9)
    phase = np.stack([np.zeros(9), drift])
    fraction = wrap_fraction(delta_phase(phase))
    assert fraction[0] == 0
    # |drift| > pi/2 in the first two and last two volumes
    assert np.isclose(fraction[1], 4 / 9)
    # Non-steady-state volumes are left out, unless every volume is one
    assert np.isclose(wrap_fraction(delta_phase(phase, skip_vols=2), skip_vols=2)[1], 2 / 7)
    assert np.isclose(wrap_fraction(delta_phase(phase), skip_vols=9)[1], 4 / 9)
    # Noise spread around the circle is flagged in most volumes
    noise = np.random.default_rng(0).uniform(-np.pi, np.pi, (1, 200))
    assert 0.3 < wrap_fraction(delta_phase(noise))[0] < 0.7


def test_phase_to_radians_joint_scale(tmp_path):
    """Every echo is converted with one scale, from the units of all the echoes."""
    import pytest

    from fmripost_phase.interfaces.complex import PhaseToRadians

    rng = np.random.default_rng(0)
    # 12-bit data, the second echo masked to a narrow range: a scale from each echo's
    # own extremes would stretch it, and change its phase relative to the first echo
    first = rng.integers(-4096, 4096, size=(4, 4, 4, 3)).astype(np.int16)
    second = (first // 4).astype(np.int16)
    paths = []
    for i_echo, data in enumerate((first, second), start=1):
        paths.append(str(tmp_path / f'echo-{i_echo}_phase.nii.gz'))
        nb.Nifti1Image(data, np.eye(4)).to_filename(paths[-1])

    result = PhaseToRadians(in_files=paths).run(cwd=tmp_path)
    assert len(result.outputs.out_files) == 2
    for path, data in zip(result.outputs.out_files, (first, second), strict=True):
        img = nb.load(path)
        assert img.get_data_dtype() == np.float32
        expected = np.angle(np.exp(1j * data * np.pi / 4096))
        out = img.get_fdata()
        assert np.all((out >= -np.pi) & (out < np.pi))
        np.testing.assert_allclose(np.exp(1j * out), np.exp(1j * expected), atol=1e-5)

    # Unsigned 12-bit integers cover the whole circle
    unsigned = rng.integers(0, 4096, size=(4, 4, 4, 3)).astype(np.uint16)
    nb.Nifti1Image(unsigned, np.eye(4)).to_filename(paths[0])
    nb.Nifti1Image(unsigned // 2, np.eye(4)).to_filename(paths[1])
    result = PhaseToRadians(in_files=paths).run(cwd=tmp_path)
    for path, data in zip(result.outputs.out_files, (unsigned, unsigned // 2), strict=True):
        expected = np.exp(1j * data * 2 * np.pi / 4096)
        np.testing.assert_allclose(np.exp(1j * nb.load(path).get_fdata()), expected, atol=1e-5)

    # 12-bit data stored as uint16, whose scale factor (from ds006185) rounds to just
    # past -4096
    stored = rng.integers(0, 65536, size=(4, 4, 4, 3)).astype(np.uint16)
    stored.flat[:2] = (0, 65535)
    img = nb.Nifti1Image(stored, np.eye(4))
    img.header.set_slope_inter(-0.12497138977050781, 4094)
    img.to_filename(paths[0])
    scaled = np.asanyarray(nb.load(paths[0]).dataobj)
    assert -4096.001 < scaled.min() < -4096
    result = PhaseToRadians(in_files=paths[:1]).run(cwd=tmp_path)
    out = nb.load(result.outputs.out_files[0]).get_fdata()
    np.testing.assert_allclose(np.exp(1j * out), np.exp(1j * scaled * np.pi / 4096), atol=1e-5)

    # Phase in units that cannot be told
    nb.Nifti1Image(first.astype(np.float32) * 2.5, np.eye(4)).to_filename(paths[0])
    with pytest.raises(ValueError, match='Cannot tell the units'):
        PhaseToRadians(in_files=paths).run(cwd=tmp_path)
