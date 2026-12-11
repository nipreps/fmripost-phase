"""Tests for thermal denoising with svht_denoise."""

import shutil

import nibabel as nb
import numpy as np
import pytest

from fmripost_phase.interfaces.denoising import SVHTDenoise


def test_svht_cmdline(tmp_path):
    """The real and imaginary parts are denoised without the variance-stabilizing transform."""
    in_file = tmp_path / 'real.nii.gz'
    nb.Nifti1Image(np.zeros((2, 2, 2, 3), dtype=np.float32), np.eye(4)).to_filename(in_file)
    cmdline = SVHTDenoise(in_file=str(in_file), vst=False, nthreads=2).cmdline
    assert cmdline.startswith(f'svht_denoise {in_file} ')
    assert ' -vst n' in cmdline
    assert ' -nthreads 2' in cmdline
    assert '-noise ' in cmdline
    assert '-rank ' in cmdline


@pytest.mark.skipif(shutil.which('svht_denoise') is None, reason='svht_denoise not found')
def test_svht_wf_keeps_the_phase_changes(tmp_path):
    """Denoising the real and imaginary parts reduces noise in the magnitude and phase,
    and keeps the phase changes over time (which svht_denoise -phase would remove)."""
    from fmripost_phase.workflows.denoising import init_svht_wf

    rng = np.random.default_rng(0)
    shape, n_vols = (16, 16, 12), 40
    t = np.arange(n_vols)
    x = np.linspace(-1, 1, shape[0])[:, None, None]
    # Smooth background phase that wraps, plus a phase change over time in half the voxels
    background = 6 * x + np.zeros(shape)
    dynamic = np.zeros((*shape, n_vols))
    dynamic[: shape[0] // 2] = 0.3 * np.sin(2 * np.pi * t / 10)
    true_mag = 1000 + 100 * np.sin(2 * np.pi * t / 7) * np.ones((*shape, 1))
    true_phase = background[..., None] + dynamic
    true_complex = true_mag * np.exp(1j * true_phase)
    noisy = true_complex + rng.normal(0, 60, true_complex.shape) * (1 + 1j)

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    mag_file, phase_file = tmp_path / 'mag.nii.gz', tmp_path / 'phase.nii.gz'
    nb.Nifti1Image(np.abs(noisy).astype(np.float32), affine).to_filename(mag_file)
    nb.Nifti1Image(np.angle(noisy).astype(np.float32), affine).to_filename(phase_file)

    wf = init_svht_wf(mem_gb=1.0)
    wf.base_dir = str(tmp_path / 'work')
    wf.inputs.inputnode.magnitude = str(mag_file)
    wf.inputs.inputnode.phase = str(phase_file)
    # Write the report into the work directory, not a derivatives folder
    wf.remove_nodes([wf.get_node('ds_report_noise')])
    wf.run()
    to_polar = tmp_path / 'work' / 'svht_wf' / 'to_polar'
    magnitude = nb.load(to_polar / 'magnitude.nii.gz').get_fdata()
    denoised = magnitude * np.exp(1j * nb.load(to_polar / 'phase.nii.gz').get_fdata())
    assert (tmp_path / 'work' / 'svht_wf' / 'plot_noise' / 'thermal_noise.svg').exists()

    error_before = np.abs(noisy - true_complex).mean()
    error_after = np.abs(denoised - true_complex).mean()
    assert error_after < 0.6 * error_before

    # The phase change over time survives, relative to the first volume
    change = np.angle(denoised * np.conj(denoised[..., :1]))
    true_change = dynamic - dynamic[..., :1]
    inner = (slice(2, 6), slice(2, 14), slice(2, 10))
    r = np.corrcoef(change[inner].mean(axis=(0, 1, 2)), true_change[inner].mean(axis=(0, 1, 2)))
    assert r[0, 1] > 0.95
