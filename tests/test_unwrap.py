"""Tests for phase unwrapping over time."""

import shutil

import nibabel as nb
import numpy as np
import pytest

from fmripost_phase.interfaces.unwrap import StaticPhaseOffset, TemporalUnwrap
from fmripost_phase.utils.unwrap import phase_offset_change, temporal_unwrap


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

    out_dir = tmp_path / 'work' / 'unwrap_wf' / 'static_offset_boldref'
    # Away from the edge of the head, where the phase is smooth
    core = x**2 + y**2 + (z / 0.8) ** 2 < 0.4
    for i_echo, true_phase in enumerate(true_phases, start=1):
        unwrapped = nb.load(out_dir / f'unwrapped_echo-{i_echo:02d}.nii').get_fdata()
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
