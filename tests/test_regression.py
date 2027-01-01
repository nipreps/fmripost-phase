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
"""Tests for phase regression."""

import nibabel as nb
import numpy as np
import pytest
from nipype.interfaces.base import isdefined

from fmripost_phase.interfaces.regression import PhaseRegression
from fmripost_phase.utils.regression import (
    detrend,
    estimate_noise_cutoff,
    fit_odr,
    fit_ols,
    noise_std,
    phase_regression,
)

T_R = 0.8
N_VOLS = 300


def _series(seed=0, n_voxels=30):
    """Magnitude and phase that share a slow signal, with noise in both."""
    rng = np.random.default_rng(seed)
    times = T_R * np.arange(N_VOLS)
    shared = np.sin(2 * np.pi * 0.03 * times)
    breathing = np.sin(2 * np.pi * 0.3 * times)
    phase = (
        2
        + 0.2 * shared
        + 0.05 * breathing
        + 0.001 * times
        + rng.normal(0, 0.02, (n_voxels, N_VOLS))
    )
    magnitude = 1000 + 30 * shared + 0.1 * times + rng.normal(0, 3, (n_voxels, N_VOLS))
    return magnitude, phase, shared


@pytest.mark.filterwarnings('ignore::DeprecationWarning')
def test_fit_odr_matches_scipy():
    """The closed form gives the fit that scipy's iterations converge to."""
    odr = pytest.importorskip('scipy.odr')
    magnitude, phase, _ = _series(n_voxels=5)
    # One voxel with a negative relation, and one without any
    phase[1] *= -1
    phase[2] = np.random.default_rng(1).normal(0, 0.1, N_VOLS)
    magnitude, phase = detrend(magnitude, 1), detrend(phase, 1)
    phase_std = noise_std(phase, T_R, 0.35)
    magnitude_std = noise_std(magnitude, T_R, 0.35)
    fitted = fit_odr(phase, magnitude, phase_std, magnitude_std)

    for i_voxel in range(5):
        data = odr.RealData(
            phase[i_voxel],
            magnitude[i_voxel],
            sx=phase_std[i_voxel],
            sy=magnitude_std[i_voxel],
        )
        model = odr.Model(lambda beta, x: beta[0] * x + beta[1])
        start = [magnitude_std[i_voxel] / phase_std[i_voxel], 0.0]
        result = odr.ODR(data, model, beta0=start, maxit=600).run()
        np.testing.assert_allclose(fitted[i_voxel], result.y, atol=0.05)


def test_fit_ols_matches_lstsq():
    """Each voxel gets its own least-squares slope, also if it is negative."""
    magnitude, phase, _ = _series(n_voxels=3)
    phase[1] *= -1
    magnitude, phase = detrend(magnitude, 1), detrend(phase, 1)
    fitted = fit_ols(phase, magnitude)
    for i_voxel in range(3):
        slope = np.linalg.lstsq(phase[i_voxel, :, None], magnitude[i_voxel], rcond=None)[0]
        np.testing.assert_allclose(fitted[i_voxel], slope * phase[i_voxel])


def _unrelated_kept(magnitude, phase, shared, method):
    """Betas of the shared and an unrelated signal (of size 5) in the denoised magnitude."""
    unrelated = np.sin(2 * np.pi * 0.05 * T_R * np.arange(N_VOLS))
    magnitude = magnitude + 5 * unrelated
    noise, cutoff = phase_regression(magnitude, phase, T_R, method=method)
    design = np.stack([shared, unrelated], axis=1)
    denoised = detrend(magnitude - noise, 3)
    return np.linalg.lstsq(design, denoised.T, rcond=None)[0].mean(axis=1), cutoff


def test_phase_regression_ols():
    """Ordinary least squares removes the shared signal, and keeps the unrelated one.

    Noise in the phase leaves the share of the shared signal that it has in the variance
    of the phase.
    """
    magnitude, phase, shared = _series()
    betas, cutoff = _unrelated_kept(magnitude, phase, shared, 'ols')
    assert cutoff is None
    # Variance of the phase: 0.2**2 / 2 shared, 0.05**2 / 2 breathing and 0.02**2 noise
    other = 0.05**2 / 2 + 0.02**2
    assert betas[0] == pytest.approx(30 * other / (other + 0.2**2 / 2), abs=0.5)
    assert betas[1] == pytest.approx(5, abs=0.25)


@pytest.mark.parametrize('noise', [0.02, 1.0])
def test_phase_regression_ols_keeps_unrelated_magnitude(noise):
    """A phase without any relation to the magnitude removes almost nothing.

    Orthogonal distance regression removes most of the magnitude there.
    """
    magnitude, _, _ = _series()
    phase = np.random.default_rng(3).normal(0, noise, magnitude.shape)
    variance = detrend(magnitude, 3).var(-1)
    removed = {
        method: np.median(
            phase_regression(magnitude, phase, T_R, method=method)[0].var(-1) / variance
        )
        for method in ('ols', 'odr')
    }
    assert removed['ols'] < 0.02
    assert removed['odr'] > 0.9


def test_phase_regression_unknown_method():
    """Only the two methods are accepted."""
    magnitude, phase, _ = _series(n_voxels=2)
    with pytest.raises(ValueError, match='Unknown phase regression method'):
        phase_regression(magnitude, phase, T_R, method='tls')


def test_phase_regression_odr():
    """The shared signal is removed, with part of an unrelated one in the magnitude.

    The fitted points are projections on the line. With the same signal-to-noise ratio
    in both series, the line is at 45 degrees once they are divided by their noise,
    so half of the signal unrelated to the phase is in the fit.
    """
    magnitude, phase, shared = _series()
    betas, cutoff = _unrelated_kept(magnitude, phase, shared, 'odr')
    assert cutoff == pytest.approx(0.33)
    assert abs(betas[0]) < 1.5
    assert betas[1] == pytest.approx(2.5, abs=0.25)


@pytest.mark.parametrize('method', ['ols', 'odr'])
def test_phase_regression_invalid_voxels(method):
    """Voxels without signal or with invalid values are left out."""
    magnitude, phase, _ = _series(n_voxels=4)
    magnitude[0] = 0
    phase[1] = 0
    phase[2, 5] = np.nan
    noise, cutoff = phase_regression(magnitude, phase, T_R, method=method)
    assert cutoff is None if method == 'ols' else np.isfinite(cutoff)
    assert not noise[:3].any()
    assert noise[3].any()


@pytest.mark.parametrize(
    ('t_r', 'expected'),
    [
        (1.5, 0.3),  # At most 90% of the Nyquist frequency
        (2.0, 0.15),  # Respiration cannot be resolved
        (4.0, 0.1125),
    ],
)
def test_estimate_noise_cutoff_long_tr(t_r, expected):
    """Some frequencies are always left to estimate the noise from."""
    phase = np.sin(2 * np.pi * 0.3 * t_r * np.arange(N_VOLS))[None]
    cutoff = estimate_noise_cutoff(phase, t_r)
    assert cutoff == pytest.approx(expected)
    assert noise_std(phase, t_r, cutoff).shape == (1,)


@pytest.mark.parametrize('n_vols', [4, 5, 6, 7, 9, 12])
@pytest.mark.parametrize('t_r', [0.5, 1.0, 1.5, 1.7, 3.0])
def test_estimate_noise_cutoff_short_series(n_vols, t_r):
    """Short series have few frequencies, and at least one stays above the cutoff."""
    for freq in np.fft.rfftfreq(n_vols, t_r)[1:]:
        phase = np.cos(2 * np.pi * freq * t_r * np.arange(n_vols) + 0.3)[None]
        cutoff = estimate_noise_cutoff(phase, t_r)
        assert np.isfinite(noise_std(phase, t_r, cutoff)).all()


@pytest.mark.parametrize('invalid', ['nan', 'constant'])
def test_phase_regression_cutoff_from_valid_voxels(invalid):
    """Voxels left out of the fit do not count for the respiration peak."""
    magnitude, phase, _ = _series(n_voxels=14)
    # Most voxels have another peak in the phase, but no valid magnitude
    phase[5:] += np.sin(2 * np.pi * 0.45 * T_R * np.arange(N_VOLS))
    if invalid == 'nan':
        magnitude[5:, 3] = np.nan
    else:
        magnitude[5:] = 1234.5

    noise, cutoff = phase_regression(magnitude, phase, T_R, method='odr')
    expected, expected_cutoff = phase_regression(magnitude[:5], phase[:5], T_R, method='odr')
    assert cutoff == expected_cutoff == pytest.approx(0.33)
    np.testing.assert_array_equal(noise[:5], expected)
    assert not noise[5:].any()


def test_phase_regression_no_valid_voxels():
    """Nothing is removed if no voxel can be fitted."""
    magnitude, phase, _ = _series(n_voxels=3)
    noise, cutoff = phase_regression(magnitude, np.zeros_like(phase), T_R, method='odr')
    assert cutoff == 0.15
    assert not noise.any()
    assert not phase_regression(magnitude, np.zeros_like(phase), T_R, method='ols')[0].any()
    # The fits themselves also accept voxels without signal or noise
    assert not fit_ols(np.zeros_like(phase), magnitude).any()
    assert not fit_odr(phase, magnitude, np.zeros(3), np.ones(3)).any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('constant', ['phase', 'magnitude'])
@pytest.mark.parametrize('method', ['ols', 'odr'])
def test_phase_regression_constant_series(method, constant, dtype):
    """Series without variation are left out, whatever the rounding errors of detrending."""
    levels = np.array([0.1, 1.2345, 2.5, -3.1, 1234.5])[:, None]
    # A trend does not count as variation, as detrending removes it
    trend = levels * (1 + 0.01 * np.arange(N_VOLS))
    flat = np.concatenate([np.repeat(levels, N_VOLS, axis=1), trend])
    magnitude, phase, _ = _series(n_voxels=len(flat))
    if constant == 'phase':
        phase = flat
    else:
        magnitude = flat

    noise, _ = phase_regression(
        magnitude.astype(dtype),
        phase.astype(dtype),
        T_R,
        method=method,
    )
    assert not noise.any()


def test_noise_std_cutoff_above_nyquist():
    """A cutoff that leaves no noise is an error."""
    with pytest.raises(ValueError, match='leaves no frequencies'):
        noise_std(np.ones((1, 10)), 2.0, 0.25)


def test_detrend_too_short():
    """Too few volumes to fit are an error."""
    with pytest.raises(ValueError, match='too few'):
        detrend(np.ones((1, 3)), 1)


def _write(path, data):
    nb.Nifti1Image(data, np.eye(4)).to_filename(path)
    return str(path)


@pytest.mark.parametrize('method', ['ols', 'odr'])
def test_phase_regression_interface(tmp_path, monkeypatch, method):
    """The outputs add up to the magnitude, unchanged where nothing was fitted."""
    monkeypatch.chdir(tmp_path)
    magnitude, phase, _ = _series(n_voxels=8)
    magnitude = magnitude.reshape(2, 2, 2, N_VOLS).astype(np.float32)
    magnitude[..., :2] += 500
    mask = np.ones((2, 2, 2), dtype=np.uint8)
    mask[0, 0, 0] = 0
    interface = PhaseRegression(
        magnitude=_write(tmp_path / 'mag.nii.gz', magnitude),
        phase=_write(
            tmp_path / 'phase.nii.gz',
            phase.reshape(2, 2, 2, N_VOLS).astype(np.float32),
        ),
        mask=_write(tmp_path / 'mask.nii.gz', mask),
        method=method,
        TR=T_R,
        skip_vols=2,
    )
    outputs = interface.run().outputs
    if method == 'odr':
        assert outputs.noise_filter == pytest.approx(0.33, abs=0.01)
    else:
        assert not isdefined(outputs.noise_filter)

    denoised = nb.load(outputs.denoised).get_fdata()
    noise = nb.load(outputs.noise).get_fdata()
    np.testing.assert_allclose(denoised + noise, magnitude, atol=1e-3)
    assert not noise[..., :2].any()
    assert not noise[0, 0, 0].any()
    fitted = mask > 0
    assert (denoised[fitted][:, 2:].std(-1) < 0.5 * magnitude[fitted][:, 2:].std(-1)).all()
    # The mean is kept
    np.testing.assert_allclose(
        denoised[..., 2:].mean(-1),
        magnitude[..., 2:].mean(-1),
        rtol=1e-4,
    )

    if method == 'odr':
        interface.inputs.noise_filter = 0.2
        assert interface.run().outputs.noise_filter == 0.2


@pytest.mark.parametrize(
    ('phase_shape', 'mask', 'message'),
    [
        ((2, 2, 2, 19), np.ones((2, 2, 2)), 'same shape'),
        ((2, 2, 2, 20), np.ones((2, 2, 3)), 'not on the grid'),
        ((2, 2, 2, 20), np.zeros((2, 2, 2)), 'is empty'),
    ],
)
def test_phase_regression_interface_invalid(tmp_path, monkeypatch, phase_shape, mask, message):
    """Images on different grids, and an empty mask, are errors."""
    monkeypatch.chdir(tmp_path)
    interface = PhaseRegression(
        magnitude=_write(tmp_path / 'mag.nii.gz', np.ones((2, 2, 2, 20), dtype=np.float32)),
        phase=_write(tmp_path / 'phase.nii.gz', np.ones(phase_shape, dtype=np.float32)),
        mask=_write(tmp_path / 'mask.nii.gz', mask.astype(np.uint8)),
        TR=T_R,
    )
    with pytest.raises(ValueError, match=message):
        interface.run()
