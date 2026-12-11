"""Tests for fmripost_phase.utils.bids."""

import json

import pytest

from fmripost_phase.utils.bids import (
    check_output_spaces,
    collect_derivatives,
    write_derivative_description,
)
from fmripost_phase.utils.utils import update_dict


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


def _spaces(*names):
    from niworkflows.utils.spaces import Reference, SpatialReferences

    spaces = SpatialReferences([Reference.from_string(name)[0] for name in names])
    spaces.checkpoint()
    return spaces


def test_collect_derivatives_from_path(tmp_path):
    """Build the layout from a path, using the io_spec config.

    The io_spec entities are registered alongside PyBIDS's built-in configs,
    so any entity they share (e.g., segmentation in PyBIDS >= 0.22) must not
    be registered twice.
    """
    deriv_dir = _make_fmriprep_derivatives(tmp_path / 'fmriprep')

    derivs = collect_derivatives(
        raw_dataset=None,
        derivatives_dataset=deriv_dir,
        entities={'subject': '01', 'task': 'rest'},
        fieldmap_id=None,
    )

    func_dir = deriv_dir / 'sub-01' / 'func'
    anat_dir = deriv_dir / 'sub-01' / 'anat'
    # The native-space mask, not the one in a standard space
    assert derivs['bold_mask_native'] == str(func_dir / 'sub-01_task-rest_desc-brain_mask.nii.gz')
    # The head-motion correction reference, on the same grid as the mask
    assert derivs['bold_boldref'] == str(func_dir / 'sub-01_task-rest_desc-hmc_boldref.nii.gz')
    assert derivs['bold_confounds'] == str(
        func_dir / 'sub-01_task-rest_desc-confounds_timeseries.tsv'
    )
    assert derivs['bold_hmc'] == str(
        func_dir / 'sub-01_task-rest_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt'
    )
    assert derivs['boldref2anat'] == str(
        func_dir / 'sub-01_task-rest_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt'
    )
    assert derivs['anat_preproc'] == str(anat_dir / 'sub-01_desc-preproc_T1w.nii.gz')
    assert derivs['anat_mask'] == str(anat_dir / 'sub-01_desc-brain_mask.nii.gz')
    assert derivs['mni2009c2anat_xfm'] == str(
        anat_dir / 'sub-01_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5'
    )


@pytest.mark.parametrize(
    'fmap_xfm',
    [
        # fMRIPrep < 25
        'sub-01_task-rest_from-boldref_to-auto00000_mode-image_xfm.txt',
        # Current fMRIPrep
        'sub-01_task-rest_from-run_to-auto00000_mode-image_desc-fmap_xfm.txt',
    ],
)
def test_collect_derivatives_fmap_xfm(tmp_path, fmap_xfm):
    """Find the run's field-map transform without knowing the field map's ID."""
    deriv_dir = _make_fmriprep_derivatives(tmp_path / 'fmriprep')
    func_dir = deriv_dir / 'sub-01' / 'func'
    _touch(func_dir, [fmap_xfm])

    derivs = collect_derivatives(
        raw_dataset=None,
        derivatives_dataset=deriv_dir,
        entities={'subject': '01', 'task': 'rest'},
        fieldmap_id=None,
    )

    assert derivs['boldref2fmap'] == str(func_dir / fmap_xfm)


def test_check_output_spaces_across_datasets(tmp_path):
    """Transforms to the output spaces may come from another derivatives dataset."""
    spaces = _spaces('MNI152NLin6Asym:res-2', 'MNI152NLin2009cAsym')
    func_dir = _make_fmriprep_derivatives(tmp_path / 'fmriprep')
    anat_dir = tmp_path / 'smriprep'
    anat_dir.mkdir()
    (anat_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'smriprep', 'BIDSVersion': '1.10.0', 'DatasetType': 'derivative'}),
    )
    xfm = anat_dir / 'sub-01' / 'anat' / 'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5'
    _touch(anat_dir, [xfm.relative_to(anat_dir)])

    kwargs = {
        'raw_dataset': None,
        'entities': {'subject': '01', 'task': 'rest'},
        'fieldmap_id': None,
        'spaces': spaces,
    }
    func_derivs = collect_derivatives(derivatives_dataset=func_dir, **kwargs)
    assert func_derivs['outputspaces'] == [
        'MNI152NLin6Asym',
        'MNI152NLin2009cAsym',
    ]
    assert func_derivs['anat2outputspaces_xfm'] == [None, None]
    with pytest.raises(ValueError, match='requested spaces not found: MNI152NLin6Asym'):
        check_output_spaces(func_derivs)

    derivs = update_dict(func_derivs, collect_derivatives(derivatives_dataset=anat_dir, **kwargs))
    assert derivs['anat2outputspaces_xfm'] == [str(xfm), None]
    with pytest.raises(ValueError, match='requested spaces not found: MNI152NLin2009cAsym'):
        check_output_spaces(derivs)


def test_collect_derivatives_raw_multi_echo(tmp_path):
    """The magnitude and phase of each echo of a raw multi-echo run are collected."""
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    stems = [f'sub-01/func/sub-01_task-rest_echo-{i}_part-' for i in (1, 2, 3)]
    _touch(
        raw_dir,
        [
            *[f'{stem}mag_bold.nii.gz' for stem in stems],
            *[f'{stem}phase_bold.nii.gz' for stem in stems],
            'sub-01/func/sub-01_task-other_part-mag_bold.nii.gz',
        ],
    )

    derivs = collect_derivatives(
        raw_dataset=raw_dir,
        derivatives_dataset=None,
        entities={'subject': '01', 'task': 'rest'},
        fieldmap_id=None,
    )
    assert derivs['bold_magnitude_raw'] == [str(raw_dir / f'{s}mag_bold.nii.gz') for s in stems]
    assert derivs['bold_phase_raw'] == [str(raw_dir / f'{s}phase_bold.nii.gz') for s in stems]

    # One echo is one file
    derivs = collect_derivatives(
        raw_dataset=raw_dir,
        derivatives_dataset=None,
        entities={'subject': '01', 'task': 'rest', 'echo': 2},
        fieldmap_id=None,
    )
    assert derivs['bold_phase_raw'] == str(raw_dir / f'{stems[1]}phase_bold.nii.gz')

    with pytest.raises(ValueError, match='Multiple files found'):
        collect_derivatives(
            raw_dataset=raw_dir,
            derivatives_dataset=None,
            entities={'subject': '01'},
            fieldmap_id=None,
        )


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
    assert names == ['fMRIPost-Phase', 'fMRIPrep']
