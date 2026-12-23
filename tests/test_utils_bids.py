"""Tests for fmripost_phase.utils.bids."""

import json

import pytest

from fmripost_phase.utils.bids import (
    write_derivative_description,
)


def _make_fmriprep_derivatives(root):
    """Write a minimal fMRIPrep-like derivatives dataset with empty files."""
    root.mkdir(parents=True)
    (root / 'dataset_description.json').write_text(
        json.dumps(
            {
                'Name': 'fMRIPrep',
                'BIDSVersion': '1.9.0',
                'DatasetType': 'derivative',
                'GeneratedBy': [{'Name': 'fMRIPrep'}],
            }
        )
    )
    files = [
        'sub-01/anat/sub-01_desc-preproc_T1w.nii.gz',
        'sub-01/anat/sub-01_desc-brain_mask.nii.gz',
        'sub-01/anat/sub-01_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5',
        'sub-01/func/sub-01_task-rest_desc-brain_mask.nii.gz',
        'sub-01/func/sub-01_task-rest_desc-hmc_boldref.nii.gz',
        'sub-01/func/sub-01_task-rest_desc-coreg_boldref.nii.gz',
        'sub-01/func/sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz',
        'sub-01/func/sub-01_task-rest_desc-confounds_timeseries.tsv',
        'sub-01/func/sub-01_task-rest_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt',
        'sub-01/func/sub-01_task-rest_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',
    ]
    _touch(root, files)
    return root


def _touch(root, files):
    for fname in files:
        path = root / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def test_write_derivative_description_dataset_links(tmp_path):
    """GeneratedBy entries of linked derivatives are carried over."""
    deriv_dir = _make_fmriprep_derivatives(tmp_path / 'fmriprep')
    (deriv_dir / 'dataset_description.json').write_text(
        json.dumps(
            {
                'Name': 'fMRIPrep',
                'BIDSVersion': '1.10.0',
                'DatasetType': 'derivative',
                'GeneratedBy': [{'Name': 'fMRIPrep', 'Version': '25.0.0'}],
            },
        ),
    )
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    out_dir = tmp_path / 'out'
    out_dir.mkdir()

    write_derivative_description(
        raw_dir,
        out_dir,
        dataset_links={'raw': str(raw_dir), 'fmriprep': str(deriv_dir)},
    )

    desc = json.loads((out_dir / 'dataset_description.json').read_text())
    names = [entry['Name'] for entry in desc['GeneratedBy']]
    assert names == ['fMRIPost-Phase', 'nipost', 'fMRIPrep']


def test_confounds_keep_echo(tmp_path):
    """Each echo's confounds file keeps the echo entity, as each echo has its own."""
    from pathlib import Path

    from fmripost_phase.interfaces.bids import DerivativesDataSink

    in_file = tmp_path / 'confounds.tsv'
    in_file.write_text('a\n1\n')
    sink = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        source_file=str(
            tmp_path / 'sub-01' / 'func' / 'sub-01_task-rest_echo-2_part-mag_bold.nii.gz',
        ),
        in_file=str(in_file),
        desc='confounds',
        suffix='timeseries',
        extension='.tsv',
    )
    out_file = sink.run().outputs.out_file
    assert Path(out_file).name == (
        'sub-01_task-rest_echo-2_part-mag_desc-confounds_timeseries.tsv'
    )


@pytest.mark.parametrize(
    ('variable', 'value', 'container'),
    [
        (
            'FMRIPOST_PHASE_DOCKER_TAG',
            '1.0.0',
            {'Type': 'docker', 'Tag': 'nipreps/fmripost-phase:1.0.0'},
        ),
        (
            'FMRIPOST_PHASE_SINGULARITY_URL',
            'docker://image',
            {'Type': 'singularity', 'URI': 'docker://image'},
        ),
    ],
)
def test_write_derivative_description_container(
    tmp_path,
    monkeypatch,
    variable,
    value,
    container,
):
    """The container is described from the environment, and nipost is listed."""
    (tmp_path / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    out_dir = tmp_path / 'out'
    out_dir.mkdir()
    monkeypatch.setenv(variable, value)

    write_derivative_description(tmp_path, out_dir)

    desc = json.loads((out_dir / 'dataset_description.json').read_text())
    assert desc['GeneratedBy'][0]['Container'] == container
    assert [entry['Name'] for entry in desc['GeneratedBy']] == ['fMRIPost-Phase', 'nipost']
