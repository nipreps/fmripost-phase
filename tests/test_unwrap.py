"""Tests for phase unwrapping over time."""

import shutil

import nibabel as nb
import numpy as np
import pytest

from fmripost_phase.interfaces.unwrap import (
    StaticPhaseOffset,
    TemporalUnwrap,
    UnwrapOverTime,
)
from fmripost_phase.utils.unwrap import (
    EchoFit,
    phase_offset_change,
    temporal_unwrap,
    unwrap_echo_over_time,
)


def _phase_series(n_volumes=20, shape=(8, 8, 4), seed=0):
    """A smooth, unwrapped phase series with a small change over time, and its mask."""
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing='ij')
    # Spans several multiples of 2*pi, as real field inhomogeneities do
    static = 12 * x + 6 * y**2 - 4 * z
    drift = 0.3 * np.sin(np.linspace(0, 2 * np.pi, n_volumes))
    series = static[..., np.newaxis] + drift + rng.normal(scale=0.05, size=(*shape, n_volumes))
    mask = np.zeros(shape, dtype=bool)
    mask[1:-1, 1:-1, :] = True
    return series.astype(np.float32), mask


def test_temporal_unwrap_fixes_offsets():
    """Regions and whole volumes unwrapped 2*pi off are brought back in line."""
    series, mask = _phase_series()
    wrong = series.copy()
    # A whole volume off by -2*pi (a global offset of the spatial unwrapping)
    wrong[..., 5] -= 2 * np.pi
    # A small region of a volume off by 2*pi (small enough for the volume to still
    # correlate with the others)
    wrong[1:3, 1:3, :1, 11] += 2 * np.pi
    # A single voxel off by 2*pi, outside the mask
    wrong[0, 0, 0, 17] += 2 * np.pi

    fixed = temporal_unwrap(wrong, mask)
    assert fixed.dtype == np.float32
    np.testing.assert_allclose(fixed, series, atol=1e-4)


def test_temporal_unwrap_keeps_consistent_series():
    """A series that is consistent over time is left as it is."""
    series, mask = _phase_series()
    np.testing.assert_allclose(temporal_unwrap(series, mask), series, atol=1e-5)


def test_temporal_unwrap_only_averages_correlated_volumes():
    """Volumes that do not correlate with a volume do not enter its average."""
    series, mask = _phase_series(n_volumes=10)
    # Half of the volumes are of a different field (e.g., after a large movement), more
    # than pi away from the others in places: averaged with them, they would pull
    # voxels of the first half to the wrong multiple of 2*pi
    rng = np.random.default_rng(1)
    series[..., 5:] = -series[..., 5:] + rng.normal(scale=0.05, size=series[..., 5:].shape)
    np.testing.assert_allclose(temporal_unwrap(series, mask), series, atol=1e-5)


def test_temporal_unwrap_constant_volume():
    """A constant volume correlates with no other volume, and is left as it is."""
    series, mask = _phase_series(n_volumes=6)
    series[..., 2] = 0
    fixed = temporal_unwrap(series, mask)
    assert np.isfinite(fixed).all()
    np.testing.assert_allclose(fixed, series, atol=1e-5)


def test_temporal_unwrap_mask_shape():
    series, mask = _phase_series()
    with pytest.raises(ValueError, match='does not match'):
        temporal_unwrap(series, mask[:-1])


def test_temporal_unwrap_interface(tmp_path):
    """The interface reads the series and mask, and writes the corrected float32 series."""
    series, mask = _phase_series()
    wrong = series.copy()
    wrong[..., 3] += 2 * np.pi
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    in_file = tmp_path / 'unwrapped.nii.gz'
    mask_file = tmp_path / 'mask.nii.gz'
    nb.Nifti1Image(wrong, affine).to_filename(in_file)
    nb.Nifti1Image(mask.astype(np.uint8), affine).to_filename(mask_file)

    result = TemporalUnwrap(in_file=str(in_file), mask_file=str(mask_file)).run(
        cwd=str(tmp_path),
    )
    out_img = nb.load(result.outputs.out_file)
    assert out_img.get_data_dtype() == np.float32
    np.testing.assert_allclose(out_img.affine, affine)
    np.testing.assert_allclose(out_img.get_fdata(), series, atol=1e-4)


def test_temporal_unwrap_interface_grid(tmp_path):
    """The mask must be on the grid of the series."""
    series, mask = _phase_series()
    in_file = tmp_path / 'unwrapped.nii.gz'
    mask_file = tmp_path / 'mask.nii.gz'
    nb.Nifti1Image(series, np.eye(4)).to_filename(in_file)
    nb.Nifti1Image(mask[:-1].astype(np.uint8), np.eye(4)).to_filename(mask_file)

    with pytest.raises(ValueError, match='not on the grid'):
        TemporalUnwrap(in_file=str(in_file), mask_file=str(mask_file)).run(cwd=str(tmp_path))


@pytest.mark.skipif(
    shutil.which('wk-unwrap-phase') is None,
    reason='warpkit (wk-unwrap-phase) is not installed',
)
@pytest.mark.parametrize('masked', [False, True])
def test_init_unwrap_wf_multi_echo_runs_warpkit(tmp_path, monkeypatch, masked):
    """The multi-echo unwrapping stage runs warpkit and returns each echo unwrapped.

    With masked data and a weak field, the phase spans less than 2*pi, and must not be
    stretched to that range.
    """
    from types import SimpleNamespace

    from fmripost_phase import config
    from fmripost_phase.workflows.base import init_unwrap_wf

    # Set by config.nipype.init() in a real run
    monkeypatch.setattr(config.nipype, 'omp_nthreads', 2)

    shape, n_volumes = (24, 24, 12), 3
    echo_times = (0.015, 0.030, 0.045)
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing='ij')
    head = x**2 + y**2 + (z / 0.8) ** 2 < 0.7
    # A smooth field (Hz) that wraps the phase several times by the last echo
    field = 40 * x + 25 * y**2 - 15 * z
    if masked:
        # Within +/-4 Hz, so the phase does not wrap in any echo
        field = 4 * x

    rng = np.random.default_rng(0)

    echoes, magnitude_files, phase_files, true_phases = [], [], [], []
    for i_echo, te in enumerate(echo_times, start=1):
        true_phase = 2 * np.pi * field * te
        magnitude = np.where(head, 1000.0 * np.exp(-te / 0.05), 0.0 if masked else 20.0)
        magnitude = np.repeat(magnitude[..., np.newaxis], n_volumes, axis=-1)
        # Noise outside the head covers the whole circle, as in real data
        noise = rng.uniform(-np.pi, np.pi, size=(*shape, n_volumes))
        if masked:
            noise[:] = 0

        phase = np.where(head[..., np.newaxis], true_phase[..., np.newaxis], noise)
        phase = np.angle(np.exp(1j * phase))
        for kind, data, files in (
            ('magnitude', magnitude, magnitude_files),
            ('phase', phase, phase_files),
        ):
            files.append(str(tmp_path / f'echo-{i_echo}_{kind}.nii'))
            nb.Nifti1Image(data.astype(np.float32), np.eye(4)).to_filename(files[-1])

        true_phases.append(true_phase)
        echoes.append(
            SimpleNamespace(
                bold_file=f'echo-{i_echo}_bold.nii.gz',
                metadata={'EchoTime': te, 'RepetitionTime': 1.0},
                mem_gb={'filesize': 0.01},
            )
        )

    unwrap_wf = init_unwrap_wf(echoes)
    unwrap_wf.base_dir = str(tmp_path / 'work')
    unwrap_wf.inputs.inputnode.magnitude_boldref = magnitude_files
    unwrap_wf.inputs.inputnode.phase_boldref = phase_files
    unwrap_wf.run()

    out_dir = tmp_path / 'work' / 'unwrap_wf' / 'unwrap_time_boldref'
    # Away from the edge of the head, where the phase is smooth
    core = x**2 + y**2 + (z / 0.8) ** 2 < 0.4
    for i_echo, true_phase in enumerate(true_phases, start=1):
        unwrapped = nb.load(out_dir / f'unwrapped_time_echo-{i_echo:02d}.nii').get_fdata()
        assert unwrapped.shape == (*shape, n_volumes)
        for i_volume in range(n_volumes):
            # Unwrapped up to one global multiple of 2*pi, in echo order
            residual = unwrapped[..., i_volume][core] - true_phase[core]
            offset = 2 * np.pi * np.round(np.median(residual) / (2 * np.pi))
            np.testing.assert_allclose(residual - offset, 0, atol=0.1)


def _offset_series(n_volumes=40, shape=(6, 6, 4), seed=0):
    """Two noisy echoes, unwrapped with an offset estimated in every volume, as warpkit does.

    Returns the wrapped phase and the unwrapped phase of each echo, the true phase of
    each echo without its static offset, and the echo times.
    """
    rng = np.random.default_rng(seed)
    echo_times = [0.014, 0.039]
    x, y, _ = np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing='ij')
    field = (15 * x)[..., np.newaxis] + 0.5 * np.sin(np.arange(n_volumes) / 4)
    # Near pi in places, so that the offset itself wraps
    offset = (2.5 + y)[..., np.newaxis]
    true = [2 * np.pi * field * te + rng.normal(scale=0.05, size=field.shape) for te in echo_times]
    phase = [np.angle(np.exp(1j * (series + offset))) for series in true]

    slope = (true[1] - true[0]) / (echo_times[1] - echo_times[0])
    unwrapped = [slope * te for te in echo_times]
    return phase, unwrapped, true, echo_times


def test_phase_offset_change_restores_noise():
    """Without the changes of the offset, the echoes keep their own noise only."""
    phase, unwrapped, true, echo_times = _offset_series()
    mask = np.ones(phase[0].shape)
    # The offset of each volume makes the echoes proportional to each other
    np.testing.assert_allclose(unwrapped[1], unwrapped[0] * echo_times[1] / echo_times[0])

    change = phase_offset_change(phase[0], unwrapped[0], mask)
    assert change.dtype == np.float32
    for before, expected in zip(unwrapped, true, strict=True):
        # The mean of the offset over time also holds the mean of the noise
        residual = before + change - expected
        residual -= residual.mean(axis=-1, keepdims=True)
        np.testing.assert_allclose(residual, 0, atol=1e-4)


def test_phase_offset_change_mask():
    """Volumes that were not unwrapped stay 0, and do not enter the mean offset."""
    phase, unwrapped, _, _ = _offset_series()
    mask = np.ones(phase[0].shape, dtype=np.int8)
    mask[0, 0, 0] = 0
    mask[1, 1, 1, :5] = 0
    masked = np.where(mask, unwrapped[0], 0)
    change = phase_offset_change(phase[0], masked, mask)
    assert (change[mask == 0] == 0).all()
    expected = phase_offset_change(phase[0][1, 1, 1, 5:], unwrapped[0][1, 1, 1, 5:], np.ones(35))
    np.testing.assert_allclose(change[1, 1, 1, 5:], expected, atol=1e-5)

    with pytest.raises(ValueError, match='same shape'):
        phase_offset_change(phase[0], unwrapped[0], mask[..., :-1])


def test_phase_offset_change_has_no_jumps():
    """A noisy offset that crosses the opposite of its mean adds no jumps of 2*pi."""
    rng = np.random.default_rng(0)
    # Smooth over time, while the offset estimated in each volume is not
    raw = np.sin(np.arange(200) / 10) + rng.normal(scale=0.05, size=(50, 200))
    offset = rng.normal(scale=2, size=raw.shape)
    unwrapped = raw - offset
    change = phase_offset_change(np.angle(np.exp(1j * raw)), unwrapped, np.ones(raw.shape))
    # Wrapped on their own, some of the changes are a turn apart
    wrapped = np.angle(np.exp(1j * change))
    assert (np.abs(np.diff(unwrapped + wrapped, axis=-1)) > np.pi).any()

    corrected = unwrapped + change
    assert np.abs(np.diff(corrected, axis=-1)).max() < np.pi
    residual = corrected - raw
    np.testing.assert_allclose(residual - residual[:, :1], 0, atol=1e-4)


def test_phase_offset_change_typical_volume():
    """A different first volume does not move the others away from their neighbors."""
    raw = np.zeros((1, 20))
    unwrapped = np.zeros((1, 20))
    unwrapped[0, 0] = 4 * np.pi
    change = phase_offset_change(raw, unwrapped, np.ones(raw.shape))
    np.testing.assert_allclose(change[0, 1:], 0, atol=1e-5)
    np.testing.assert_allclose(change[0, 0], -4 * np.pi, atol=1e-5)


@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_phase_offset_change_invalid_volumes(value):
    """Invalid volumes are not corrected, and do not change the others."""
    phase, unwrapped, _, _ = _offset_series()
    mask = np.ones(phase[0].shape)
    keep = np.ones(phase[0].shape[-1], dtype=bool)
    keep[[0, 7]] = False
    invalid = phase[0].copy()
    invalid[2, 3, 1, ~keep] = value
    change = phase_offset_change(invalid, unwrapped[0], mask)
    assert np.isfinite(change).all()
    assert (change[2, 3, 1, ~keep] == 0).all()
    expected = phase_offset_change(
        phase[0][2, 3, 1, keep],
        unwrapped[0][2, 3, 1, keep],
        np.ones(keep.sum()),
    )
    np.testing.assert_allclose(change[2, 3, 1, keep], expected, atol=1e-5)

    # Nothing valid at all
    invalid[2, 3, 1] = value
    assert (phase_offset_change(invalid, unwrapped[0], mask)[2, 3, 1] == 0).all()


def test_static_phase_offset_interface(tmp_path):
    """The offset comes from the shortest echo time, and every echo is corrected."""
    phase, unwrapped, true, echo_times = _offset_series()
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    files = {'phase': [], 'unwrapped': []}
    # The echo with the shortest echo time is given last
    for kind, series in (('phase', phase[::-1]), ('unwrapped', unwrapped[::-1])):
        for i_echo, data in enumerate(series):
            files[kind].append(str(tmp_path / f'{kind}{i_echo}.nii'))
            nb.Nifti1Image(data.astype(np.float32), affine).to_filename(files[kind][-1])

    mask_file = str(tmp_path / 'masks.nii')
    nb.Nifti1Image(np.ones(phase[0].shape, dtype=np.int8), affine).to_filename(mask_file)
    interface = StaticPhaseOffset(
        **files,
        mask_file=mask_file,
        echo_times=echo_times[::-1],
    )
    result = interface.run(cwd=str(tmp_path))
    for out_file, expected in zip(result.outputs.out_files, true[::-1], strict=True):
        out_img = nb.load(out_file)
        assert out_img.get_data_dtype() == np.float32
        np.testing.assert_allclose(out_img.affine, affine)
        residual = out_img.get_fdata() - expected
        residual -= residual.mean(axis=-1, keepdims=True)
        np.testing.assert_allclose(residual, 0, atol=1e-4)

    interface.inputs.echo_times = [0.01, 0.02, 0.03]
    with pytest.raises(ValueError, match='3 echo times'):
        interface.run(cwd=str(tmp_path))

    interface.inputs.echo_times = echo_times
    nb.Nifti1Image(np.ones((6, 6, 4, 3), dtype=np.int8), affine).to_filename(mask_file)
    with pytest.raises(ValueError, match='not on the grid'):
        interface.run(cwd=str(tmp_path))


ECHO_TIMES = (0.014, 0.039, 0.064)


def _field_series(noise=0.05, n_voxels=60, n_volumes=120, seed=0):
    """Phase of three echoes with a slow change of the field, and a sudden one (movement).

    Returns the true phase of each echo, and the volume of the movement.
    """
    rng = np.random.default_rng(seed)
    times = np.arange(n_volumes)
    movement = 70
    # The movement changes the last echo by 4 rad, more than pi, and the first by 0.9 rad
    field = 2 * np.sin(times / 15) + 10 * (times >= movement)
    series = []
    for i_echo, te in enumerate(ECHO_TIMES):
        level = 2 * np.pi * rng.integers(-1, 2, (n_voxels, 1)) + 0.3 * i_echo
        error = rng.normal(0, noise, (n_voxels, n_volumes))
        series.append((level + 2 * np.pi * te * field + error).astype(np.float32))

    return series, movement


def _unwrap_echoes(series, mask):
    fit, unwrapped = EchoFit(), []
    for i_echo, (phase, te) in enumerate(zip(series, ECHO_TIMES, strict=True)):
        change = fit.predict(te) if i_echo else None
        unwrapped.append(unwrap_echo_over_time(phase, mask, change))
        fit.add(unwrapped[-1], mask, np.full(phase.shape, 100.0), te)

    return unwrapped


def test_unwrap_echo_over_time_restores_series():
    """Errors of 2*pi in some volumes are corrected, and real changes above pi are kept."""
    series, movement = _field_series()
    rng = np.random.default_rng(1)
    wrong = [
        phase + 2 * np.pi * rng.integers(-1, 2, phase.shape) * (rng.random(phase.shape) < 0.3)
        for phase in series
    ]
    mask = np.ones(series[0].shape, dtype=np.int8)
    fixed = _unwrap_echoes(wrong, mask)
    for result, expected in zip(fixed, series, strict=True):
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, expected, atol=1e-4)

    # The change between two volumes alone would hide the movement in the last echo
    assert (np.diff(fixed[-1])[:, movement - 1] > np.pi).all()
    assert (np.diff(unwrap_echo_over_time(wrong[-1], mask))[:, movement - 1] < 0).all()


def test_unwrap_echo_over_time_noisy_later_echo():
    """A noisy later echo follows the shorter ones, and does not drift."""
    series, _ = _field_series(noise=0.05)
    rng = np.random.default_rng(2)
    clean = series[-1]
    series[-1] = clean + rng.normal(0, 0.9, clean.shape)
    mask = np.ones(clean.shape)
    wrapped = [np.angle(np.exp(1j * phase)) for phase in series]
    together = _unwrap_echoes(wrapped, mask)[-1]
    alone = unwrap_echo_over_time(wrapped[-1], mask)

    def wrong_volumes(phase):
        n_wraps = np.round((phase - series[-1]) / (2 * np.pi))
        return np.mean(n_wraps != np.median(n_wraps, axis=-1, keepdims=True))

    assert wrong_volumes(together) < 0.01
    assert wrong_volumes(alone) > 0.2


def test_unwrap_echo_over_time_uses_volume_before_where_safer():
    """Where the shorter echoes predict a change badly, a clean echo is still unwrapped."""
    series, _ = _field_series()
    # A steady change of the phase that the prediction lacks
    expected = np.linspace(0, 12, 120)[None] + series[-1] * 0
    wrapped = np.angle(np.exp(1j * expected))
    result = unwrap_echo_over_time(wrapped, np.ones(wrapped.shape), np.zeros(wrapped.shape))
    n_wraps = (result - expected) / (2 * np.pi)
    np.testing.assert_allclose(n_wraps, np.round(n_wraps[:, :1]).repeat(120, 1), atol=1e-5)


def test_unwrap_echo_over_time_mask():
    """Volumes outside the mask are kept, and do not break the series around them."""
    series, _ = _field_series()
    mask = np.ones(series[0].shape, dtype=np.int8)
    mask[0] = 0
    mask[1, :4] = 0
    mask[2, 40:45] = 0
    mask[3, -1] = 0
    masked = [np.where(mask, phase, 0).astype(np.float32) for phase in series]
    for result, expected in zip(_unwrap_echoes(masked, mask), masked, strict=True):
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result, expected, atol=1e-4)

    with pytest.raises(ValueError, match='differ in shape'):
        unwrap_echo_over_time(series[0], mask[:, 1:])


def test_echo_fit_no_signal():
    """Voxels without magnitude predict no change."""
    fit = EchoFit()
    phase = np.array([[1.0, 2.0], [1.0, 2.0]])
    fit.add(phase, np.ones((2, 2)), np.array([[0.0, 0.0], [5.0, 5.0]]), 0.01)
    np.testing.assert_allclose(fit.predict(0.02), [[0, 0], [-1, 1]], atol=1e-6)


def test_echo_fit_magnitude_mask():
    """The magnitude of the volumes outside the mask does not weight the echoes."""
    mask = np.array([[1, 1, 0]])
    magnitude = np.array([[10.0, 10.0, 0.0]])
    predictions = []
    for outside in (0, 1e6):
        fit = EchoFit()
        fit.add(np.array([[0.0, 1.0, 0.0]]), mask, magnitude + [0, 0, outside], 0.01)
        fit.add(np.array([[0.0, 3.0, 0.0]]), mask, magnitude, 0.02)
        predictions.append(fit.predict(0.03))

    np.testing.assert_allclose(*predictions)


def test_unwrap_echo_over_time_keeps_predicted_jump():
    """A jump that the shorter echoes predict is kept, even if they also vary slowly."""
    times = np.arange(200)
    series = (4.0 * (times >= 100))[None]
    change = series + 0.4 * np.sin(0.3 * times)
    wrapped = np.angle(np.exp(1j * series))
    result = unwrap_echo_over_time(wrapped, np.ones(series.shape), change)
    np.testing.assert_allclose(np.diff(result), np.diff(series), atol=1e-5)


@pytest.mark.parametrize('jump', [0, 4, 5])
def test_unwrap_echo_over_time_keeps_jump_of_noisy_prediction(jump):
    """A real change above pi is kept if the prediction is noisier than the echo itself."""
    rng = np.random.default_rng(0)
    clean = np.zeros((50, 240))
    clean[:, 120:] = jump
    series = clean + rng.normal(0, 0.15, clean.shape)
    predicted = clean + rng.normal(0, 0.5, clean.shape)
    wrapped = np.angle(np.exp(1j * series))
    result = unwrap_echo_over_time(wrapped, np.ones(clean.shape), predicted)
    np.testing.assert_allclose(np.diff(result), np.diff(series), atol=1e-4)


@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_unwrap_over_time_invalid_volume(value):
    """An invalid value stays in its volume, also in the prediction for later echoes."""
    series, _ = _field_series()
    mask = np.ones(series[0].shape)
    rng = np.random.default_rng(3)
    wrong = [s + 2 * np.pi * (rng.random(s.shape) < 0.1) for s in series]
    wrong[0][0, 7] = value
    fixed = _unwrap_echoes(wrong, mask)
    assert not np.isfinite(fixed[0][0, 7])
    valid = np.ones(series[0].shape, dtype=bool)
    valid[0, 7] = False
    for result, expected in zip(fixed, series, strict=True):
        np.testing.assert_allclose(result[valid], expected[valid], atol=1e-4)


def test_unwrap_over_time_interface(tmp_path):
    """The echoes are used by echo time, and returned in the order they were given."""
    series, _ = _field_series()
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    shape = (5, 4, 3, 120)

    def write(name, data):
        path = str(tmp_path / name)
        nb.Nifti1Image(data, affine).to_filename(path)
        return path

    order = [2, 0, 1]
    phase, magnitude = [], []
    for i_echo in order:
        wrong = series[i_echo].copy()
        wrong[:, 30:33] += 2 * np.pi
        phase.append(write(f'phase{i_echo}.nii', wrong.reshape(shape)))
        magnitude.append(write(f'mag{i_echo}.nii', np.full(shape, 100, dtype=np.float32)))

    mask = np.ones(shape, dtype=np.int8)
    # A slice that was never unwrapped is left as it is
    mask[:, :, 2] = 0
    interface = UnwrapOverTime(
        phase=phase,
        magnitude=magnitude,
        mask_file=write('masks.nii', mask),
        echo_times=[ECHO_TIMES[i_echo] for i_echo in order],
    )
    out_files = interface.run(cwd=str(tmp_path)).outputs.out_files
    for in_file, out_file, i_echo in zip(phase, out_files, order, strict=True):
        out_img = nb.load(out_file)
        assert out_img.get_data_dtype() == np.float32
        np.testing.assert_allclose(out_img.affine, affine)
        result = out_img.get_fdata()
        expected = series[i_echo].reshape(shape)
        np.testing.assert_allclose(result[:, :, :2], expected[:, :, :2], atol=1e-4)
        np.testing.assert_array_equal(result[:, :, 2], nb.load(in_file).get_fdata()[:, :, 2])

    interface.inputs.mask_file = write('masks.nii', mask[..., 1:])
    with pytest.raises(ValueError, match='not on the grid'):
        interface.run(cwd=str(tmp_path))

    interface.inputs.echo_times = [0.01, 0.02]
    with pytest.raises(ValueError, match='2 echo times'):
        interface.run(cwd=str(tmp_path))
