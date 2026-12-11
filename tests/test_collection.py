# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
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
"""Tests for the selection of BOLD runs and of their derivatives."""

import json

import pytest

from fmripost_phase import config
from fmripost_phase.utils.bids import collect_raw_phase, collect_std2anat
from fmripost_phase.workflows.base import bold_filters


@pytest.fixture
def filter_config(monkeypatch):
    """Restore the filter settings of ``config.execution`` after each test."""
    for attr in ('bids_filters', 'task_id'):
        monkeypatch.setattr(config.execution, attr, None)

    return config.execution


def test_bold_filters_subject(filter_config):
    filter_config.bids_filters = {'session': '1'}
    assert bold_filters('01') == {'session': '1', 'subject': '01'}
    # The filters in the configuration are not modified
    assert filter_config.bids_filters == {'session': '1'}


def test_bold_filters_task_id(filter_config):
    """--task-id selects the task, also without a filter file."""
    filter_config.task_id = 'rest'
    assert bold_filters('01') == {'subject': '01', 'task': 'rest'}


def test_bold_filters_task_id_overrides_filter_file(filter_config):
    filter_config.bids_filters = {'task': 'nback', 'run': 1}
    filter_config.task_id = 'rest'
    assert bold_filters('01') == {'task': 'rest', 'run': 1, 'subject': '01'}
    assert filter_config.bids_filters == {'task': 'nback', 'run': 1}


def test_bold_filters_independent_subjects(filter_config):
    """The subject of one call does not leak into the filters of the next."""
    filter_config.bids_filters = {'task': 'rest'}
    assert bold_filters('01')['subject'] == '01'
    assert bold_filters('02')['subject'] == '02'
    assert 'subject' not in filter_config.bids_filters


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('')
    return path


def _dataset(root, **description):
    root.mkdir(parents=True)
    (root / 'dataset_description.json').write_text(
        json.dumps({'Name': root.name, 'BIDSVersion': '1.10.0', **description}),
    )
    return root


def test_collect_raw_phase(tmp_path):
    """The phase of a magnitude series has the same run and echo, and no other entity."""
    from bids.layout import BIDSLayout

    raw_dir = _dataset(tmp_path / 'raw')
    func_dir = raw_dir / 'sub-01' / 'func'
    for stem in (
        'sub-01_task-rest_echo-1_part-{part}_bold',
        'sub-01_task-rest_echo-2_part-{part}_bold',
        'sub-01_task-rest_acq-mb_echo-1_part-{part}_bold',
    ):
        for part in ('mag', 'phase'):
            _touch(func_dir / f'{stem.format(part=part)}.nii.gz')

    layout = BIDSLayout(raw_dir, validate=False)
    magnitude = func_dir / 'sub-01_task-rest_echo-2_part-mag_bold.nii.gz'
    assert collect_raw_phase(layout, magnitude) == str(
        func_dir / 'sub-01_task-rest_echo-2_part-phase_bold.nii.gz'
    )

    (func_dir / 'sub-01_task-rest_echo-2_part-phase_bold.nii.gz').unlink()
    layout = BIDSLayout(raw_dir, validate=False)
    with pytest.raises(ValueError, match='No phase data found'):
        collect_raw_phase(layout, magnitude)


@pytest.mark.parametrize('session', [None, '1'])
def test_collect_std2anat(tmp_path, session):
    """The carpet plot transform is found in the run's session or at the subject level."""
    fmriprep_dir = _dataset(
        tmp_path / 'fmriprep',
        DatasetType='derivative',
        GeneratedBy=[{'Name': 'fMRIPrep'}],
    )
    anat_dir = fmriprep_dir / 'sub-01' / 'anat'
    xfm = _touch(anat_dir / 'sub-01_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5')
    _touch(anat_dir / 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5')
    entities = {'subject': '01', 'session': session}
    assert collect_std2anat([fmriprep_dir], entities) == str(xfm)
    assert collect_std2anat([fmriprep_dir], {'subject': '02', 'session': session}) is None
