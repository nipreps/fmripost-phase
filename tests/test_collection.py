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
from fmripost_phase.utils.bids import collect_derivatives, run_entities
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


def test_run_entities():
    entities = run_entities(
        'sub-01/ses-1/func/sub-01_ses-1_task-rest_run-2_space-MNI152NLin6Asym_'
        'res-2_desc-preproc_bold.nii.gz'
    )
    assert entities == {
        'subject': '01',
        'session': '1',
        'task': 'rest',
        'acquisition': None,
        'ceagent': None,
        'reconstruction': None,
        'direction': None,
        'run': 2,
    }


def test_run_entities_subject_from_filters():
    entities = run_entities('sub-01_task-rest_acq-mb_bold.nii.gz', {'subject': '01', 'run': 1})
    assert entities['subject'] == '01'
    assert entities['acquisition'] == 'mb'
    # Only the subject comes from the filters
    assert entities['run'] is None


def test_run_entities_no_subject():
    with pytest.raises(ValueError, match='Cannot determine the subject'):
        run_entities('task-rest_bold.nii.gz')


def _layout(root):
    """Index a derivatives dataset as fMRIPost-Phase does for its input dataset."""
    from bids.layout import BIDSLayout

    return BIDSLayout(root, config=['bids', 'derivatives'], validate=False)


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('')
    return path


@pytest.fixture
def fmriprep_dir(tmp_path):
    """An fMRIPrep derivatives dataset with two subjects and runs differing by acquisition."""
    root = tmp_path / 'fmriprep'
    root.mkdir()
    (root / 'dataset_description.json').write_text(
        json.dumps(
            {
                'Name': 'fMRIPrep',
                'BIDSVersion': '1.9.0',
                'DatasetType': 'derivative',
                'GeneratedBy': [{'Name': 'fMRIPrep'}],
            },
        ),
    )
    for sub in ('01', '02'):
        _touch(root / f'sub-{sub}' / 'anat' / f'sub-{sub}_desc-preproc_T1w.nii.gz')
        for acq in ('', '_acq-mb'):
            confounds = f'sub-{sub}_task-rest{acq}_desc-confounds_timeseries.tsv'
            _touch(root / f'sub-{sub}' / 'func' / confounds)

    return root


def test_collect_derivatives_no_run_leakage(fmriprep_dir):
    """A run's derivatives do not include those of a run that only adds an entity."""
    found = collect_derivatives(
        raw_dataset=None,
        derivatives_dataset=_layout(fmriprep_dir),
        entities=run_entities(
            fmriprep_dir / 'sub-01' / 'func' / 'sub-01_task-rest_space-MNI152NLin6Asym_res-2_'
            'desc-preproc_bold.nii.gz'
        ),
        fieldmap_id=None,
        allow_multiple=False,
    )
    assert found['bold_confounds'].endswith('sub-01_task-rest_desc-confounds_timeseries.tsv')


def test_collect_derivatives_anat_subject(fmriprep_dir):
    """Anatomical derivatives come from the run's subject only."""
    found = collect_derivatives(
        raw_dataset=None,
        derivatives_dataset=_layout(fmriprep_dir),
        entities=run_entities(
            fmriprep_dir / 'sub-02' / 'func' / 'sub-02_task-rest_space-MNI152NLin6Asym_res-2_'
            'desc-preproc_bold.nii.gz'
        ),
        fieldmap_id=None,
        allow_multiple=False,
    )
    assert found['anat_preproc'].endswith('sub-02_desc-preproc_T1w.nii.gz')
