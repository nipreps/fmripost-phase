"""Tests for the estimation of respiration from the phase data."""

import json

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from fmripost_phase.utils.respiration import estimate_respiration, slice_axis, slice_groups

T_R = 1.2
N_SLICES = 24
MB = 4
N_VOLS = 200
ECHO_TIME = 0.03
RATE = 30.0  # breaths per minute, above the Nyquist rate of the TR (25 per minute at 1.2 s)


def _simulate(rate=RATE, n_vols=N_VOLS, seed=0):
    """Magnitude and phase with a slice-timed field change from breathing."""
    rng = np.random.default_rng(seed)
    shape = (16, 16, N_SLICES)
    n_groups = N_SLICES // MB
    group_times = np.arange(n_groups) * T_R / n_groups
    # Interleaved order of the slice groups, repeated for each band
    order = np.r_[np.arange(0, n_groups, 2), np.arange(1, n_groups, 2)]
    slice_timing = np.tile(group_times[np.argsort(order)], MB)

    x, y, _ = np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing='ij')
    head = (x**2 + y**2) < 0.8
    magnitude = np.where(head, 1000.0, 5.0)[..., None] * np.ones(n_vols)
    magnitude = magnitude + rng.normal(0, 5, magnitude.shape)

    times = np.arange(n_vols)[None, :] * T_R + slice_timing[:, None]
    breathing = np.sin(2 * np.pi * rate / 60 * times)  # (slices, volumes)
    pattern = 0.5 + 0.5 * (y[..., 0] + 1)  # Hz, positive everywhere
    field = pattern[..., None, None] * breathing[None, None]
    phase = 2 * np.pi * ECHO_TIME * field + 0.3 * x[..., None]
    phase = phase + rng.normal(0, 0.05, phase.shape) / np.maximum(magnitude / 1000, 0.01)
    phase = np.angle(np.exp(1j * phase))
    return magnitude.astype(np.float32), phase.astype(np.float32), slice_timing


def test_slice_groups():
    taus, groups = slice_groups([0.0, 0.5, 0.0, 0.5], 4)
    assert list(groups) == [0, 1, 0, 1]
    assert list(taus) == [0.0, 0.5]

    with pytest.raises(ValueError, match='2 entries'):
        slice_groups([0.0, 0.5], 4)


def test_slice_axis():
    assert slice_axis('k') == (2, False)
    assert slice_axis('k-') == (2, True)
    assert slice_axis('i') == (0, False)


def test_estimate_respiration_recovers_rate():
    """Breathing above the TR's Nyquist rate is recovered from the slice groups."""
    magnitude, phase, slice_timing = _simulate()
    res = estimate_respiration(
        magnitude,
        phase,
        echo_time=ECHO_TIME,
        repetition_time=T_R,
        slice_timing=slice_timing,
        skip_vols=2,
        affine=np.eye(4),
    )
    metrics = res['metrics']
    assert metrics['BreathingRate'] == pytest.approx(RATE, abs=1.0)
    assert metrics['QCSplitR'] > 0.95
    assert metrics['QCPatternSign'] > 0.9
    assert metrics['Reliable']

    # One value per volume, with the skipped volumes left undefined
    assert res['volume_waveform'].shape == (N_VOLS,)
    assert np.isnan(res['volume_waveform'][:2]).all()
    assert np.isfinite(res['volume_waveform'][2:]).all()
    assert np.isfinite(res['volume_rv'][2:]).all()

    # The waveform follows the simulated breathing, up to a small lag
    truth = np.sin(2 * np.pi * RATE / 60 * res['time'])
    lags = np.arange(-10, 11)
    best = max(abs(np.corrcoef(np.roll(res['waveform'], lag), truth)[0, 1]) for lag in lags)
    assert best > 0.9


def test_estimate_respiration_flags_noise():
    """Without breathing, the waveform is flagged as unreliable."""
    magnitude, phase, slice_timing = _simulate()
    rng = np.random.default_rng(1)
    phase = np.angle(np.exp(1j * rng.normal(0, 0.05, phase.shape))).astype(np.float32)
    res = estimate_respiration(
        magnitude,
        phase,
        echo_time=ECHO_TIME,
        repetition_time=T_R,
        slice_timing=slice_timing,
        affine=np.eye(4),
    )
    assert not res['metrics']['Reliable']


def test_phase_respiration_interface(tmp_path):
    """The interface writes the confounds, the physio file and the figure."""
    from fmripost_phase.interfaces.respiration import PhaseRespiration

    magnitude, phase, slice_timing = _simulate(n_vols=120)
    nb.Nifti1Image(magnitude, np.eye(4)).to_filename(tmp_path / 'mag.nii.gz')
    nb.Nifti1Image(phase, np.eye(4)).to_filename(tmp_path / 'phase.nii.gz')

    res = PhaseRespiration(
        magnitude=str(tmp_path / 'mag.nii.gz'),
        phase=str(tmp_path / 'phase.nii.gz'),
        echo_time=ECHO_TIME,
        repetition_time=T_R,
        slice_timing=list(slice_timing),
        skip_vols=1,
    ).run(cwd=tmp_path)
    out = res.outputs

    confounds = pd.read_table(out.confounds_file)
    assert list(confounds.columns) == ['phase_resp', 'phase_resp_rv']
    assert len(confounds) == 120
    assert confounds.iloc[0].isna().all()
    assert confounds.iloc[1:].notna().all().all()
    assert set(out.confounds_metadata) == {'phase_resp', 'phase_resp_rv'}
    json.dumps(out.confounds_metadata)

    physio = pd.read_table(out.physio_file, header=None)
    assert physio.shape[1] == 1
    assert out.physio_metadata['Columns'] == ['respiratory']
    assert out.physio_metadata['SamplingFrequency'] == pytest.approx(len(set(slice_timing)) / T_R)
    json.dumps(out.physio_metadata)

    assert open(out.out_report).read().lstrip().startswith(('<?xml', '<svg'))
