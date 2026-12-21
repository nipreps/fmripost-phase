"""Tests for phase unwrapping over time."""

import shutil

import nibabel as nb
import numpy as np
import pytest

from fmripost_phase.interfaces.unwrap import TemporalUnwrap
from fmripost_phase.utils.unwrap import narrow_phase_ranges, temporal_unwrap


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


def test_narrow_phase_ranges(tmp_path):
    """Phase series whose first volume does not span 2*pi are reported, in order."""
    rng = np.random.default_rng(0)
    full = rng.uniform(-np.pi, np.pi, size=(10, 10, 10, 3)).astype(np.float32)
    # Only the first volume counts, as in warpkit
    narrow = full.copy()
    narrow[..., 0] /= 2
    later = full.copy()
    later[..., 1:] /= 2
    paths = []
    for name, data in (('full', full), ('narrow', narrow), ('later', later)):
        paths.append(str(tmp_path / f'{name}.nii'))
        nb.Nifti1Image(data, np.eye(4)).to_filename(paths[-1])

    result = narrow_phase_ranges(paths)
    assert [path for path, _ in result] == [paths[1]]
    assert result[0][1] == pytest.approx(np.pi, abs=0.01)
    assert narrow_phase_ranges(paths, min_fraction=0.4) == []


@pytest.mark.skipif(
    shutil.which('wk-unwrap-phase') is None,
    reason='warpkit (wk-unwrap-phase) is not installed',
)
def test_init_unwrap_wf_multi_echo_runs_warpkit(tmp_path, monkeypatch):
    """The multi-echo unwrapping stage runs warpkit and returns each echo unwrapped."""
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
    rng = np.random.default_rng(0)

    echoes, magnitude_files, phase_files, true_phases = [], [], [], []
    for i_echo, te in enumerate(echo_times, start=1):
        true_phase = 2 * np.pi * field * te
        magnitude = np.where(head, 1000.0 * np.exp(-te / 0.05), 20.0)
        magnitude = np.repeat(magnitude[..., np.newaxis], n_volumes, axis=-1)
        # Noise outside the head covers the whole circle, as in real data
        noise = rng.uniform(-np.pi, np.pi, size=(*shape, n_volumes))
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

    out_dir = tmp_path / 'work' / 'unwrap_wf' / 'unwrap_phase_boldref'
    # Away from the edge of the head, where the phase is smooth
    core = x**2 + y**2 + (z / 0.8) ** 2 < 0.4
    for i_echo, true_phase in enumerate(true_phases, start=1):
        unwrapped = nb.load(out_dir / f'warpkit_unwrapped_echo-{i_echo:02d}.nii').get_fdata()
        assert unwrapped.shape == (*shape, n_volumes)
        for i_volume in range(n_volumes):
            # Unwrapped up to one global multiple of 2*pi, in echo order
            residual = unwrapped[..., i_volume][core] - true_phase[core]
            offset = 2 * np.pi * np.round(np.median(residual) / (2 * np.pi))
            np.testing.assert_allclose(residual - offset, 0, atol=0.1)
