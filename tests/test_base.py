# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2024 The NiPreps Developers <nipreps@gmail.com>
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
"""Tests for fmripost_phase.workflows."""

import json

import nibabel as nb
import numpy as np
import pytest

from fmripost_phase import config
from fmripost_phase.utils.docs import mock_config
from fmripost_phase.workflows.base import (
    collect_bold_files,
    init_fmripost_phase_wf,
    init_single_run_wf,
)


def _reset_layout():
    config.execution.bids_database_dir = None
    config.execution._layout = None
    config.execution.init()


def _write_multi_echo_raw(raw_dir, echoes=(1, 2, 3), parts=('mag', 'phase')):
    """Write a raw dataset with one multi-echo run of magnitude and phase data."""
    func_dir = raw_dir / 'sub-01' / 'func'
    func_dir.mkdir(parents=True)
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    img = nb.Nifti1Image(np.zeros((2, 2, 2, 10), dtype=np.int16), np.eye(4))
    for echo in echoes:
        for part in parts:
            stem = f'sub-01_task-rest_echo-{echo}_part-{part}_bold'
            img.to_filename(func_dir / f'{stem}.nii.gz')
            (func_dir / f'{stem}.json').write_text(
                json.dumps({'RepetitionTime': 2.0, 'EchoTime': 0.015 * echo}),
            )

    return func_dir


def test_init_fmripost_phase_wf():
    """Build the whole workflow from raw phase data and fMRIPrep derivatives."""
    with mock_config():
        workflow = init_fmripost_phase_wf()

        assert workflow.get_node('sub_01_wf') is not None
        assert workflow.get_node('sub_01_wf.ds_report_summary') is not None

        run_wf = 'sub_01_wf.single_run_task_rest_part_mag_wf'
        for node in (
            'unwrap_phase_boldref',
            'calc_jolt',
            'ds_confounds',
            'ds_jolt_anat',
            'ds_laplacian_std',
        ):
            assert workflow.get_node(f'{run_wf}.{node}') is not None, node

        # The unwrapped phase is used internally, but not written out (--unwrap is disabled)
        for node in ('unwrap_phase', 'ds_unwrapped_boldref', 'ds_unwrapped_anat'):
            assert workflow.get_node(f'{run_wf}.{node}') is None, node


def test_collect_bold_files_multi_echo(tmp_path):
    """Each echo of a multi-echo run is postprocessed on its own."""
    with mock_config():
        func_dir = _write_multi_echo_raw(tmp_path / 'raw')
        config.execution.bids_dir = tmp_path / 'raw'
        _reset_layout()

        bold_files = collect_bold_files('01')['bold']
        assert bold_files == [
            str(func_dir / f'sub-01_task-rest_echo-{echo}_part-mag_bold.nii.gz')
            for echo in (1, 2, 3)
        ]

        # A filter on the echo selects one echo of each run
        config.execution.bids_filters = {'echo': 1}
        bold_files = collect_bold_files('01')['bold']
        assert bold_files == [str(func_dir / 'sub-01_task-rest_echo-1_part-mag_bold.nii.gz')]


def test_init_single_run_wf_multi_echo(tmp_path):
    """An echo's run workflow uses that echo's phase and the run's fMRIPrep derivatives."""
    with mock_config():
        func_dir = _write_multi_echo_raw(tmp_path / 'raw')
        config.execution.bids_dir = tmp_path / 'raw'
        _reset_layout()

        bold_file = str(func_dir / 'sub-01_task-rest_echo-2_part-mag_bold.nii.gz')
        run_wf = init_single_run_wf(bold_file)

        assert run_wf.name == 'single_run_task_rest_echo_2_part_mag_wf'
        inputnode = run_wf.get_node('inputnode')
        assert inputnode.inputs.phase_raw == str(
            func_dir / 'sub-01_task-rest_echo-2_part-phase_bold.nii.gz'
        )
        assert inputnode.inputs.hmc.endswith('_desc-hmc_xfm.txt')


def test_init_single_run_wf_requires_phase(tmp_path):
    """A run without phase data cannot be postprocessed."""
    with mock_config():
        func_dir = _write_multi_echo_raw(tmp_path / 'raw', echoes=(1,), parts=('mag',))
        config.execution.bids_dir = tmp_path / 'raw'
        _reset_layout()

        with pytest.raises(ValueError, match='No phase data found'):
            init_single_run_wf(str(func_dir / 'sub-01_task-rest_echo-1_part-mag_bold.nii.gz'))


def _write_fieldmap(deriv_dir, coeffs=True, raw_sources=None):
    """Add an fMRIPrep fieldmap that was applied to the skeleton's run."""
    import shutil

    func_dir = deriv_dir / 'sub-01' / 'func'
    fmap_dir = deriv_dir / 'sub-01' / 'fmap'
    fmap_dir.mkdir()
    (func_dir / 'sub-01_task-rest_from-boldref_to-auto00000_mode-image_xfm.txt').write_text('')
    mask = func_dir / 'sub-01_task-rest_desc-brain_mask.nii.gz'
    descs = ['preproc', 'magnitude', *(['coeff'] if coeffs else [])]
    for desc in descs:
        shutil.copy(mask, fmap_dir / f'sub-01_fmapid-auto00000_desc-{desc}_fieldmap.nii.gz')

    if raw_sources is not None:
        (fmap_dir / 'sub-01_fmapid-auto00000_desc-preproc_fieldmap.json').write_text(
            json.dumps({'RawSources': raw_sources}),
        )


def _resampling_nodes(run_wf, name):
    """The nodes of one of the run's resampling workflows."""
    return set(run_wf.get_node(name).list_node_names())


def test_init_single_run_wf_fieldmap():
    """fMRIPrep's fieldmap corrects distortions outside of the BOLD reference space only."""
    with mock_config():
        _write_fieldmap(config.execution.derivatives['fmriprep'])
        _reset_layout()

        bold_file = str(
            config.execution.bids_dir / 'sub-01' / 'func' / 'sub-01_task-rest_part-mag_bold.nii.gz'
        )
        run_wf = init_single_run_wf(bold_file)

        # Distortion correction for the derivatives in T1w and standard spaces,
        # but without the Jacobian: the phase-derived maps are not intensities
        for name in ('jolt_anat_wf', 'jolt_std_wf'):
            nodes = _resampling_nodes(run_wf, name)
            assert 'fmap_recon' in nodes, name
            assert 'fmap_grad' not in nodes, name

        # None in the BOLD reference space, where the magnitude and phase must stay aligned
        for name in ('real_boldref_wf', 'imaginary_boldref_wf', 'jolt_boldref_wf'):
            assert 'fmap_recon' not in _resampling_nodes(run_wf, name), name

        assert 'fieldmap auto00000' in run_wf.__desc__


def test_init_single_run_wf_fieldmap_jacobian(monkeypatch):
    """Only magnitude-derived series are modulated by the Jacobian, as fMRIPrep would."""
    from fmripost_phase.workflows import base

    monkeypatch.setattr(
        base,
        '_find_fieldmap',
        lambda *args, **kwargs: {'id': 'auto00000', 'coeffs': ['coeff.nii.gz'], 'jacobian': True},
    )
    with mock_config():
        config.workflow.regression_method = 'odr'
        bold_file = str(
            config.execution.bids_dir / 'sub-01' / 'func' / 'sub-01_task-rest_part-mag_bold.nii.gz'
        )
        run_wf = init_single_run_wf(bold_file)

        assert 'fmap_grad' in _resampling_nodes(run_wf, 'phaseDenoised_anat_wf')
        assert 'fmap_grad' not in _resampling_nodes(run_wf, 'jolt_anat_wf')
        # The magnitude in the BOLD reference space is not corrected, to match the phase
        assert 'fmap_recon' not in _resampling_nodes(run_wf, 'mag_boldref_wf')


def test_init_single_run_wf_ignore_fieldmaps():
    """--ignore fieldmaps skips distortion correction."""
    with mock_config():
        _write_fieldmap(config.execution.derivatives['fmriprep'])
        config.workflow.ignore = ['fieldmaps']
        _reset_layout()

        bold_file = str(
            config.execution.bids_dir / 'sub-01' / 'func' / 'sub-01_task-rest_part-mag_bold.nii.gz'
        )
        run_wf = init_single_run_wf(bold_file)
        assert 'fmap_recon' not in _resampling_nodes(run_wf, 'jolt_anat_wf')


def test_init_single_run_wf_fieldmap_missing():
    """A fieldmap that fMRIPrep applied must be found, or distortions would be left in."""
    with mock_config():
        _write_fieldmap(config.execution.derivatives['fmriprep'], coeffs=False)
        _reset_layout()

        bold_file = str(
            config.execution.bids_dir / 'sub-01' / 'func' / 'sub-01_task-rest_part-mag_bold.nii.gz'
        )
        with pytest.raises(ValueError, match='--ignore fieldmaps'):
            init_single_run_wf(bold_file)


@pytest.mark.parametrize(
    ('raw_sources', 'jacobian'),
    [
        (['bids:raw:sub-01/fmap/sub-01_dir-AP_epi.nii.gz', 'sub-01_dir-PA_epi.nii.gz'], True),
        (['sub-01/fmap/sub-01_phasediff.nii.gz', 'sub-01/fmap/sub-01_magnitude1.nii.gz'], False),
        (['sub-01/func/sub-01_task-rest_bold.nii.gz'], False),
        (None, False),
    ],
)
def test_find_fieldmap_jacobian(raw_sources, jacobian):
    """As in fMRIPrep, the Jacobian is only used by default for PEPOLAR fieldmaps.

    The method is read from the fieldmap's RawSources, without the raw fieldmap files,
    which are not needed (and may not be downloaded) to postprocess the BOLD data.
    """
    from fmripost_phase.workflows.base import _find_fieldmap

    with mock_config():
        deriv_dir = config.execution.derivatives['fmriprep']
        _write_fieldmap(deriv_dir, raw_sources=raw_sources)
        xfm = 'sub-01_task-rest_from-boldref_to-auto00000_mode-image_xfm.txt'
        boldref2fmap = str(deriv_dir / 'sub-01' / 'func' / xfm)
        fieldmap = _find_fieldmap(boldref2fmap, subject='01', session=None)
        assert fieldmap['id'] == 'auto00000'
        assert fieldmap['coeffs'][0].endswith('_desc-coeff_fieldmap.nii.gz')
        assert fieldmap['jacobian'] is jacobian

        config.workflow.ignore = ['fmap-jacobian']
        assert _find_fieldmap(boldref2fmap, subject='01', session=None)['jacobian'] is False
