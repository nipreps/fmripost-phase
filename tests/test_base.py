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
