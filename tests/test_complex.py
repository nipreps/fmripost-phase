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
