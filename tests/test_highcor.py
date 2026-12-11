"""Tests for the HighCor interface (Curtis & Menon, 2014)."""

import nibabel as nb
import numpy as np
import pandas as pd
from bids.utils import listify

from fmripost_phase.interfaces.highcor import HighCor, magnitude_phase_correlation


def test_magnitude_phase_correlation_unwraps_and_detrends():
    """Wraps and a linear phase drift do not hide a shared signal."""
    rng = np.random.default_rng(0)
    t = np.arange(200) * 1.5
    shared = np.sin(2 * np.pi * t / 15)
    magnitude = 1000 + 5 * shared + rng.normal(0, 0.5, t.size)
    phase = np.angle(np.exp(1j * (0.3 * shared + 0.2 * t)))  # wraps many times
    r = magnitude_phase_correlation(magnitude[None], phase[None], 1.5)
    assert r[0] > 0.9

    # A constant series gives 0, not NaN
    assert magnitude_phase_correlation(np.ones((1, 200)), phase[None], 1.5)[0] == 0


def test_highcor_selects_correlated_voxels(tmp_path):
    """The selected voxels are those with correlated magnitude and phase,
    not those with the noisiest phase."""
    rng = np.random.default_rng(1)
    shape, n_vols, t_r = (10, 10, 10), 150, 2.0
    t = np.arange(n_vols) * t_r
    confound = np.sin(2 * np.pi * t / 12) + 0.5 * np.sin(2 * np.pi * t / 5)
    magnitude = 1000 + rng.normal(0, 1, (*shape, n_vols))
    phase = rng.normal(0, 0.05, (*shape, n_vols))

    coupled = np.zeros(shape, dtype=bool)
    coupled[2:4, 2:4, 2:7] = True  # 20 voxels, 2% of 1000
    magnitude[coupled] += 3 * confound
    phase[coupled] += 0.1 * confound

    noisy_phase = np.zeros(shape, dtype=bool)
    noisy_phase[6:9, 6:9, 6:9] = True  # high phase variance, uncorrelated with magnitude
    phase[noisy_phase] += rng.normal(0, 1.0, (noisy_phase.sum(), n_vols))

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nb.Nifti1Image(magnitude.astype(np.float32), affine).to_filename(tmp_path / 'mag.nii.gz')
    nb.Nifti1Image(phase.astype(np.float32), affine).to_filename(tmp_path / 'phase.nii.gz')
    nb.Nifti1Image(np.ones(shape, dtype=np.uint8), affine).to_filename(tmp_path / 'mask.nii.gz')

    res = HighCor(
        realigned_file=str(tmp_path / 'mag.nii.gz'),
        phase_file=str(tmp_path / 'phase.nii.gz'),
        mask_files=[str(tmp_path / 'mask.nii.gz')],
        repetition_time=t_r,
        pre_filter='cosine',
        save_pre_filter=True,
        save_metadata=True,
        variance_threshold=0.8,
        ignore_initial_volumes=2,
        components_file='highcor.tsv',
        header_prefix='h_comp_cor_',
    ).run(cwd=tmp_path)
    out = res.outputs

    # nipype returns a single-element output list as a string
    selected = np.asanyarray(nb.load(listify(out.high_variance_masks)[0]).dataobj).astype(bool)
    assert selected.sum() == coupled.sum()
    assert (selected == coupled).all()
    assert not (selected & noisy_phase).any()

    r = nb.load(out.correlation_file).get_fdata()
    assert r[coupled].min() > 0.5
    assert np.abs(r[~coupled]).max() < 0.5

    components = pd.read_table(out.components_file)
    assert len(components) == n_vols
    assert (components.iloc[:2] == 0).all().all()
    assert components.columns[0] == 'h_comp_cor_00'
    first = components['h_comp_cor_00'].to_numpy()[2:]
    assert abs(np.corrcoef(first, confound[2:])[0, 1]) > 0.9

    metadata = pd.read_table(out.metadata_file)
    assert metadata['retained'].astype(bool).sum() == components.shape[1]


def _run_highcor(tmp_path, **kwargs):
    """Run HighCor on the coupled-voxel data of the test above, written to tmp_path."""
    return HighCor(
        realigned_file=str(tmp_path / 'mag.nii.gz'),
        phase_file=str(tmp_path / 'phase.nii.gz'),
        mask_files=[str(tmp_path / 'mask.nii.gz')],
        repetition_time=2.0,
        pre_filter='cosine',
        save_pre_filter=True,
        save_metadata=True,
        components_file='highcor.tsv',
        header_prefix='h_comp_cor_',
        **kwargs,
    ).run(cwd=tmp_path)


def test_highcor_component_cap(tmp_path):
    """With a variance threshold, at most max_components are kept; 'all' keeps all."""
    test_highcor_selects_correlated_voxels(tmp_path)

    # The 20 selected voxels need many components for 99% of the variance
    uncapped = _run_highcor(tmp_path, variance_threshold=0.99, max_components=0).outputs
    n_uncapped = pd.read_table(uncapped.components_file).shape[1]
    assert n_uncapped > 3

    capped = _run_highcor(tmp_path, variance_threshold=0.99, max_components=3).outputs
    components = pd.read_table(capped.components_file)
    assert list(components.columns) == ['h_comp_cor_00', 'h_comp_cor_01', 'h_comp_cor_02']
    metadata = pd.read_table(capped.metadata_file)
    assert metadata['retained'].tolist() == [True] * 3 + [False] * (len(metadata) - 3)
    assert metadata['component'].tolist()[:4] == [*components.columns, 'dropped0']
    assert metadata['component'].is_unique

    # num_components ('all', as with --return-all-components) is not capped
    every = _run_highcor(tmp_path, num_components='all', max_components=3).outputs
    assert pd.read_table(every.components_file).shape[1] == 20
