"""Tests for the quality control of the phase."""

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from fmripost_phase.interfaces.qc import PhaseQC, PhaseQCPlot
from fmripost_phase.utils import qc

ECHO_TIME = 0.03
SHAPE = (12, 12, 6)
N_VOLUMES = 60


def _wrap(phase):
    return np.angle(np.exp(1j * phase))


def _series(skip_vols=2):
    """An unwrapped phase and a magnitude with known noise, drift, and one bad volume."""
    rng = np.random.default_rng(0)
    x = np.linspace(-1, 1, SHAPE[0])[:, None, None, None]
    time = np.arange(N_VOLUMES) - skip_vols
    # 2 Hz over the steady-state volumes
    drift = 2 * np.pi * ECHO_TIME * 2 * time / (N_VOLUMES - skip_vols - 1)
    phase = 6 * x + drift + rng.normal(scale=0.02, size=(*SHAPE, N_VOLUMES))
    magnitude = 1000 + rng.normal(scale=20, size=phase.shape)
    # A field change in one volume, in the phase only
    phase[..., 30] += 0.5
    # The non-steady-state volumes must not count
    phase[..., :skip_vols] += 20
    magnitude[..., :skip_vols] += 5000
    return phase, magnitude


@pytest.fixture
def qc_inputs(tmp_path):
    """Write the series, a brain mask and a reference, and return their paths."""
    phase, magnitude = _series()
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[1:-1, 1:-1, 1:-1] = 1
    # One voxel that was unwrapped 2 pi off in every volume
    phase_unwrapped = phase.copy()
    phase_unwrapped[6, 6, 3] += 2 * np.pi
    # and one volume off by 2 pi everywhere
    phase_unwrapped[..., 40] += 2 * np.pi
    files = {}
    for name, data in (
        ('phase', _wrap(phase)),
        ('phase_unwrapped', phase_unwrapped),
        ('magnitude', magnitude),
        ('mask_file', mask),
        ('boldref', magnitude.mean(axis=-1)),
    ):
        files[name] = str(tmp_path / f'{name}.nii.gz')
        dtype = np.uint8 if name == 'mask_file' else np.float32
        nb.Nifti1Image(data.astype(dtype), np.diag([3, 3, 3, 1])).to_filename(files[name])

    return files


def _run_qc(qc_inputs, tmp_path, **kwargs):
    inputs = {name: path for name, path in qc_inputs.items() if name != 'boldref'}
    interface = PhaseQC(**{**inputs, 'echo_time': ECHO_TIME, 'skip_vols': 2, **kwargs})
    return interface.run(cwd=str(tmp_path)).outputs


def test_neighbor_jumps_ignores_voxels_outside_the_mask():
    """A jump across the edge of the mask does not count."""
    volume = np.zeros((4, 3, 3))
    volume[2:] = 5
    mask = np.ones(volume.shape, dtype=bool)
    assert np.array_equal(
        qc.neighbor_jumps(volume, mask).any(axis=(1, 2)),
        [False, True, True, False],
    )
    mask[2:] = False
    assert not qc.neighbor_jumps(volume, mask).any()


def test_phase_derivative_variance_noise():
    """The variance grows with noise, up to that of uniform phase differences."""
    rng = np.random.default_rng(0)
    shape = (40, 40, 5)
    smooth = qc.phase_derivative_variance(rng.normal(scale=0.05, size=shape))
    noise = qc.phase_derivative_variance(rng.uniform(-np.pi, np.pi, size=shape))
    assert np.median(smooth) < 0.2 < np.median(noise)


def test_outlier_fraction_false_positives():
    """Outliers are rare in Gaussian noise."""
    noise = np.random.default_rng(0).normal(size=(20000, 200))
    assert qc.outlier_fraction(noise).max() < 0.002
    assert np.array_equal(qc.outlier_fraction(np.zeros((5, 10))), np.zeros(10))
    assert np.array_equal(qc.outlier_fraction(np.zeros((0, 10))), np.zeros(10))


def test_phase_qc(qc_inputs, tmp_path):
    """The metrics recover the noise, drift, and errors of simulated data."""
    outputs = _run_qc(qc_inputs, tmp_path)
    mask = nb.load(qc_inputs['mask_file']).get_fdata() > 0
    maps = {
        name: nb.load(getattr(outputs, name)).get_fdata()
        for name in (
            'magnitude_tsnr',
            'phase_tsnr',
            'phase_variance',
            'wrap_density',
            'unwrap_errors',
            'field_drift',
        )
    }
    for name, data in maps.items():
        assert data.shape == SHAPE, name
        assert np.isfinite(data).all(), name
        assert not data[~mask].any(), name

    assert np.median(maps['magnitude_tsnr'][mask]) == pytest.approx(50, rel=0.1)
    # The volume with the field change adds to the noise: sqrt(0.02**2 + 0.5**2 / 58)
    assert np.median(maps['phase_tsnr'][mask]) == pytest.approx(1 / 0.0686, rel=0.1)
    assert np.median(maps['field_drift'][mask]) == pytest.approx(2, abs=0.1)
    assert maps['phase_variance'][mask].max() < 0.2
    assert maps['wrap_density'][mask].max() > 0.5

    # The voxel 2 pi off and its neighbors, in every volume; the others when the volume
    # off by 2 pi begins and ends
    assert maps['unwrap_errors'][6, 6, 3] == 1
    assert maps['unwrap_errors'][7, 6, 3] == 1
    assert maps['unwrap_errors'][3, 3, 3] == pytest.approx(2 / 58)

    volumes = pd.read_csv(outputs.volumes_file, sep='\t')
    assert len(volumes) == N_VOLUMES
    assert volumes.iloc[:2].isna().all(axis=None)
    assert volumes.iloc[2:].notna().all(axis=None)
    assert volumes['phase_outliers'][30] > 0.95
    assert volumes['phase_outliers'].drop(30).max() < 0.05
    assert volumes['magnitude_outliers'].max() < 0.05
    assert volumes['unwrap_errors'][[40, 41]].tolist() == [1, 1]
    assert volumes['unwrap_errors'][20] == pytest.approx(7 / mask.sum())
    assert volumes['field_change'][59] - volumes['field_change'][2] == pytest.approx(2, abs=0.1)


def test_phase_qc_all_volumes_skipped(qc_inputs, tmp_path):
    """If every volume is non-steady-state, all of them are used."""
    outputs = _run_qc(qc_inputs, tmp_path, skip_vols=N_VOLUMES)
    assert pd.read_csv(outputs.volumes_file, sep='\t').notna().all(axis=None)


def test_phase_qc_grid(qc_inputs, tmp_path):
    """A mask on another grid is an error."""
    mask_file = tmp_path / 'small.nii.gz'
    nb.Nifti1Image(np.ones((3, 3, 3), dtype=np.uint8), np.eye(4)).to_filename(mask_file)
    with pytest.raises(ValueError, match='does not match'):
        _run_qc(qc_inputs, tmp_path, mask_file=str(mask_file))


@pytest.mark.parametrize('confounds', [False, True])
@pytest.mark.parametrize('empty_mask', [False, True])
def test_phase_qc_plot(qc_inputs, tmp_path, confounds, empty_mask):
    """The four figures are written, with or without FD, even if the mask is empty."""
    if empty_mask:
        nb.Nifti1Image(np.zeros(SHAPE, dtype=np.uint8), np.diag([3, 3, 3, 1])).to_filename(
            qc_inputs['mask_file']
        )

    outputs = _run_qc(qc_inputs, tmp_path)
    maps = {name: value for name, value in outputs.get().items() if isinstance(value, str)}
    plot = PhaseQCPlot(
        boldref=qc_inputs['boldref'],
        mask_file=qc_inputs['mask_file'],
        **maps,
    )
    if confounds:
        confounds_file = tmp_path / 'confounds.tsv'
        pd.DataFrame({'framewise_displacement': [np.nan] + [0.1] * (N_VOLUMES - 1)}).to_csv(
            confounds_file,
            sep='\t',
            index=False,
            na_rep='n/a',
        )
        plot.inputs.confounds_file = str(confounds_file)

    figures = plot.run(cwd=str(tmp_path)).outputs.get()
    assert set(figures) == {'tsnr_report', 'unwrap_report', 'drift_report', 'outliers_report'}
    for name, path in figures.items():
        with open(path) as fobj:
            assert '<svg' in fobj.read(), name


def test_init_echo_postproc_wf_phase_qc():
    """The quality control takes the wrapped and unwrapped phase, and names its figures."""
    from fmripost_phase.utils.docs import mock_config

    from .test_base import _bold_file, _echo_wf

    with mock_config():
        bold_file = _bold_file()
        echo_wf = _echo_wf(bold_file)

    qc_wf = echo_wf.get_node('phase_qc_wf')
    edges = echo_wf._graph.get_edge_data(echo_wf.get_node('inputnode'), qc_wf)['connect']
    assert set(edges) == {
        ('magnitude_boldref', 'inputnode.magnitude'),
        ('phase_boldref', 'inputnode.phase'),
        ('phase_unwrapped', 'inputnode.phase_unwrapped'),
        ('bold_mask', 'inputnode.bold_mask'),
        ('boldref', 'inputnode.boldref'),
        ('confounds', 'inputnode.confounds'),
    }
    for desc in ('tsnr', 'unwrapping', 'fieldDrift', 'phaseOutliers'):
        ds_report = qc_wf.get_node(f'ds_report_{desc}')
        assert ds_report.inputs.datatype == 'figures', desc
        assert ds_report.inputs.source_file == [bold_file], desc
