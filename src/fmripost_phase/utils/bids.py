# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2021 The NiPreps Developers <nipreps@gmail.com>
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
"""Utilities to handle BIDS inputs.

The fMRIPrep derivatives of a run are collected by the modules shared by the fMRIPost
pipelines (:mod:`~fmripost_phase.utils.collect`). This module finds what only
fMRIPost-Phase needs: the raw phase data of a run, and the transform fMRIPrep's carpet
plot segmentation is warped with.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from bids.layout import parse_file_entities
from bids.utils import listify

#: The template of the carpet plot segmentation, as in fMRIPrep
CARPET_TEMPLATE = 'MNI152NLin2009cAsym'


def collect_raw_phase(layout, bold_file: str | Path) -> str:
    """Find the raw phase series that goes with a raw magnitude series.

    The phase must have every entity of the magnitude, other than ``part``, and no other:
    the run-identifying entities and the echo.

    Parameters
    ----------
    layout : :obj:`~bids.layout.BIDSLayout`
        Layout of the raw dataset.
    bold_file
        Raw magnitude series (``part-mag``).

    Raises
    ------
    ValueError
        If there is no phase series for ``bold_file``, or more than one.
    """
    from fmripost_phase.utils.collect import run_entities

    query = {
        **run_entities(bold_file),
        'echo': parse_file_entities(str(bold_file)).get('echo'),
        'datatype': 'func',
        'part': 'phase',
        'suffix': 'bold',
        'extension': ['.nii.gz', '.nii'],
    }
    found = layout.get(return_type='file', **query)
    if not found:
        raise ValueError(f'No phase data found for {bold_file}.')

    if len(found) > 1:
        raise ValueError(f'More than one phase series found for {bold_file}: {found}')

    return found[0]


def collect_std2anat(
    fmriprep_dirs: Sequence[str | Path],
    entities: dict,
    template: str = CARPET_TEMPLATE,
) -> str | None:
    """Find fMRIPrep's transform from a template to the anatomical reference of a run.

    It is searched in the run's session and at the subject level of every dataset.

    Parameters
    ----------
    fmriprep_dirs
        fMRIPrep derivatives datasets.
    entities
        Run-identifying entities (see :func:`~fmripost_phase.utils.collect.run_entities`).
    template
        The template the transform comes from.

    Returns
    -------
    The transform, or ``None`` if no dataset has it.

    Raises
    ------
    ValueError
        If the datasets have different transforms.
    """
    from nipost.bids import collect_derivatives, load_spec

    session = entities.get('session')
    query_entities = {
        'subject': entities['subject'],
        'session': [session, None] if session else None,
    }
    found = set()
    for fmriprep_dir in fmriprep_dirs:
        transforms = collect_derivatives(
            Path(fmriprep_dir),
            spec={'transforms': load_spec('anat')['transforms']},
            entities=query_entities,
            params={'space': [template]},
        )['transforms']
        if reverse := transforms.get(template, {}).get('reverse'):
            found.add(reverse)

    if len(found) > 1:
        raise ValueError(f'Conflicting {template}-to-anatomical transforms: {sorted(found)}')

    return found.pop() if found else None


def extract_entities(file_list: str | list[str]) -> dict:
    """Return a dictionary of common entities given a list of files.

    Parameters
    ----------
    file_list : str | list[str]
        File path or list of file paths.

    Returns
    -------
    entities : dict
        Dictionary of entities.

    Examples
    --------
    >>> extract_entities("sub-01/anat/sub-01_T1w.nii.gz")
    {'subject': '01', 'suffix': 'T1w', 'datatype': 'anat', 'extension': '.nii.gz'}
    >>> extract_entities(["sub-01/anat/sub-01_T1w.nii.gz"] * 2)
    {'subject': '01', 'suffix': 'T1w', 'datatype': 'anat', 'extension': '.nii.gz'}
    >>> extract_entities(["sub-01/anat/sub-01_run-1_T1w.nii.gz",
    ...                   "sub-01/anat/sub-01_run-2_T1w.nii.gz"])
    {'subject': '01', 'run': [1, 2], 'suffix': 'T1w', 'datatype': 'anat', 'extension': '.nii.gz'}

    """
    entities = defaultdict(list)
    for e, v in [
        ev_pair for f in listify(file_list) for ev_pair in parse_file_entities(f).items()
    ]:
        entities[e].append(v)

    def _unique(inlist):
        inlist = sorted(set(inlist))
        if len(inlist) == 1:
            return inlist[0]
        return inlist

    return {k: _unique(v) for k, v in entities.items()}


def write_bidsignore(deriv_dir):
    bids_ignore = (
        '*.html',
        'logs/',
        'figures/',  # Reports
        '*_xfm.*',  # Unspecified transform files
        '*.surf.gii',  # Unspecified structural outputs
        # Unspecified functional outputs
        '*_boldref.nii.gz',
        '*_bold.func.gii',
        '*_mixing.tsv',
        '*_timeseries.tsv',
    )
    ignore_file = Path(deriv_dir) / '.bidsignore'

    ignore_file.write_text('\n'.join(bids_ignore) + '\n')


def bids_uri(path, dataset_links):
    """Express a file path as a BIDS URI relative to one of the dataset links.

    The most specific (longest) dataset root that contains the file is used.
    Files outside every linked dataset are returned as plain paths.

    >>> bids_uri('/data/raw/sub-01/func/sub-01_bold.nii.gz', {'input': '/data/raw'})
    'bids:input:sub-01/func/sub-01_bold.nii.gz'
    >>> bids_uri('/elsewhere/file.txt', {'input': '/data/raw'})
    '/elsewhere/file.txt'
    """
    path = Path(path).absolute()
    roots = sorted(
        ((name, Path(root).absolute()) for name, root in (dataset_links or {}).items()),
        key=lambda item: len(str(item[1])),
        reverse=True,
    )
    for name, root in roots:
        if path.is_relative_to(root):
            return f'bids:{name}:{path.relative_to(root).as_posix()}'

    return str(path)


def write_derivative_description(input_dir, output_dir, dataset_links=None):
    """Write dataset_description.json file for derivatives.

    Parameters
    ----------
    input_dir : :obj:`str`
        Path to the primary input dataset being ingested.
        This may be a raw BIDS dataset (in the case of raw+derivatives workflows)
        or a preprocessing derivatives dataset (in the case of derivatives-only workflows).
    output_dir : :obj:`str`
        Path to the output fMRIPost-Phase dataset.
    dataset_links : :obj:`dict`, optional
        Dictionary of dataset links to include in the dataset description.
    """
    import json
    import os

    from packaging.version import Version

    from fmripost_phase import __version__

    DOWNLOAD_URL = f'https://github.com/nipreps/fmripost_phase/archive/{__version__}.tar.gz'

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    orig_dset_description = os.path.join(input_dir, 'dataset_description.json')
    if not os.path.isfile(orig_dset_description):
        raise FileNotFoundError(f'Dataset description does not exist: {orig_dset_description}')

    with open(orig_dset_description) as fobj:
        desc = json.load(fobj)

    # Update dataset description
    desc['Name'] = 'fMRIPost-Phase Postprocessing Outputs'
    desc['BIDSVersion'] = '1.9.0dev'
    desc['DatasetType'] = 'derivative'
    desc['HowToAcknowledge'] = 'Include the generated boilerplate in the methods section.'

    # Start with GeneratedBy from the primary input dataset's dataset_description.json
    desc['GeneratedBy'] = desc.get('GeneratedBy', [])

    # Add GeneratedBy from derivatives' dataset_description.jsons
    dataset_links = dict(dataset_links or {})
    for name, link in dataset_links.items():
        if name not in ('templateflow', 'input'):
            dataset_desc = Path(link) / 'dataset_description.json'
            if dataset_desc.is_file():
                with open(dataset_desc) as fobj:
                    dataset_desc_dict = json.load(fobj)

                if 'GeneratedBy' in dataset_desc_dict:
                    desc['GeneratedBy'].insert(0, dataset_desc_dict['GeneratedBy'][0])

    # Add GeneratedBy from fMRIPost-Phase
    desc['GeneratedBy'].insert(
        0,
        {
            'Name': 'fMRIPost-Phase',
            'Version': __version__,
            'CodeURL': DOWNLOAD_URL,
        },
    )

    # Keys that can only be set by environment
    if 'FMRIPOST_PHASE_DOCKER_TAG' in os.environ:
        desc['GeneratedBy'][0]['Container'] = {
            'Type': 'docker',
            'Tag': f'nipreps/fmripost-phase:{os.environ["FMRIPOST_PHASE_DOCKER_TAG"]}',
        }

    if 'FMRIPOST_PHASE_SINGULARITY_URL' in os.environ:
        desc['GeneratedBy'][0]['Container'] = {
            'Type': 'singularity',
            'URI': os.getenv('FMRIPOST_PHASE_SINGULARITY_URL'),
        }

    # Replace local templateflow path with URL
    dataset_links = dataset_links.copy()
    dataset_links['templateflow'] = 'https://github.com/templateflow/templateflow'

    # Add DatasetLinks
    desc['DatasetLinks'] = desc.get('DatasetLinks', {})
    for k, v in dataset_links.items():
        if k in desc['DatasetLinks'].keys() and str(desc['DatasetLinks'][k]) != str(v):
            print(f'"{k}" is already a dataset link. Overwriting.')

        desc['DatasetLinks'][k] = str(v)

    out_desc = Path(output_dir / 'dataset_description.json')
    if out_desc.is_file():
        old_desc = json.loads(out_desc.read_text())
        old_version = old_desc['GeneratedBy'][0]['Version']
        if Version(__version__).public != Version(old_version).public:
            print(f'Previous output generated by version {old_version} found.')
    else:
        out_desc.write_text(json.dumps(desc, indent=4))


# Issues that should not stop a run. These are the codes of the legacy validator's
# ignore list that the BIDS validator still reports.
VALIDATOR_IGNORE = (
    'BVAL_MULTIPLE_ROWS',
    'BVEC_NUMBER_ROWS',
    'BVEC_ROW_LENGTH',
    'B_FILE',
    'DWI_MISSING_BVAL',
    'DWI_MISSING_BVEC',
    'EVENTS_TSV_MISSING',
    'MALFORMED_BVAL',
    'MALFORMED_BVEC',
    'MISSING_SESSION',
    'PARTICIPANT_ID_MISMATCH',
    'PHENOTYPE_SUBJECTS_MISSING',
    'STIMULUS_FILE_MISSING',
    'SUSPICIOUSLY_LONG_EVENT_DESIGN',
    'SUSPICIOUSLY_SHORT_EVENT_DESIGN',
    'TSV_EQUAL_ROWS',
    'UNUSED_STIMULUS',
    'VOLUME_COUNT_MISMATCH',
    'WRONG_NEW_LINE',
)


def validate_input_dir(exec_env, bids_dir, participant_label):
    """Check the raw BIDS dataset with the BIDS validator (``bids-validator-deno``).

    Only the data of the selected participants are checked. The validator cannot leave
    files out, so it checks a view of the dataset (a temporary directory of symbolic
    links) without the other participants. Issues that should not stop a run are
    ignored (see :data:`VALIDATOR_IGNORE`).

    Parameters
    ----------
    exec_env : :obj:`str`
        The execution environment (e.g., ``'docker'``), for the error messages.
    bids_dir : :obj:`str` or :obj:`os.PathLike`
        The raw BIDS dataset.
    participant_label : :obj:`list` of :obj:`str` or None
        The participants to check, with or without the ``sub-`` prefix. All of them if
        empty or None.

    Raises
    ------
    RuntimeError
        If a selected participant has no data.
    subprocess.CalledProcessError
        If the validator finds errors.
    """
    import subprocess
    import sys
    import tempfile

    bids_dir = Path(bids_dir).absolute()
    ignore = [{'code': code} for code in VALIDATOR_IGNORE]
    ignore += [{'location': '/dataset_description.json'}, {'location': '/participants.tsv'}]

    left_out = set()
    if participant_label:
        all_subs = {s.name[4:] for s in bids_dir.glob('sub-*')}
        selected_subs = {s[4:] if s.startswith('sub-') else s for s in participant_label}
        bad_labels = selected_subs.difference(all_subs)
        if bad_labels:
            error_msg = (
                'Data for requested participant(s) label(s) not found. Could '
                'not find data for participant(s): %s. Please verify the requested '
                'participant labels.'
            )
            if exec_env == 'docker':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the docker container. Please make sure all '
                    'volumes are mounted properly (see https://docs.docker.com/'
                    'engine/reference/commandline/run/#mount-volume--v---read-only)'
                )

            if exec_env == 'singularity':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the singularity container. Please make sure '
                    'all paths are mapped properly (see https://www.sylabs.io/'
                    'guides/3.0/user-guide/bind_paths_and_mounts.html)'
                )

            raise RuntimeError(error_msg % ','.join(sorted(bad_labels)))

        left_out = all_subs.difference(selected_subs)

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset = bids_dir
        if left_out:
            dataset = Path(tmpdir) / bids_dir.name
            dataset.mkdir()
            for entry in bids_dir.iterdir():
                if entry.name.startswith('sub-') and entry.name[4:] in left_out:
                    continue

                (dataset / entry.name).symlink_to(entry)

            # Top-level sidecars may only apply to the data of participants left out
            ignore += [
                {'code': 'SIDECAR_WITHOUT_DATAFILE', 'location': f'/{sidecar.name}'}
                for sidecar in bids_dir.glob('*.json')
            ]

        config_file = Path(tmpdir) / 'validator_config.json'
        config_file.write_text(json.dumps({'ignore': ignore}))
        try:
            subprocess.check_call(  # noqa: S603
                ['bids-validator-deno', str(dataset), '--config', str(config_file)],  # noqa: S607
            )
        except FileNotFoundError:
            print('bids-validator-deno does not appear to be installed', file=sys.stderr)


def check_pipeline_version(pipeline_name, cvers, data_desc):
    """Compare the current version with the one that wrote earlier output.

    Adapted from fMRIPrep's ``fmriprep.utils.bids.check_pipeline_version``.

    Parameters
    ----------
    pipeline_name : :obj:`str`
        Name of the pipeline, as written in ``GeneratedBy``.
    cvers : :obj:`str`
        Current pipeline version.
    data_desc : :obj:`str` or :obj:`os.PathLike`
        Path to the earlier output's ``dataset_description.json``.

    Returns
    -------
    message : :obj:`str` or :obj:`None`
        A warning if the public versions differ, otherwise ``None``.
        The earlier version is read from the ``GeneratedBy`` entry named
        ``pipeline_name``, or else from the deprecated ``PipelineDescription``.
    """
    from packaging.version import Version

    data_desc = Path(data_desc)
    if not data_desc.exists():
        return None

    desc = json.loads(data_desc.read_text())
    generators = {
        generator['Name']: generator.get('Version', '0+unknown')
        for generator in desc.get('GeneratedBy', [])
    }
    dvers = generators.get(pipeline_name)
    if dvers is None:
        # Very old style
        dvers = desc.get('PipelineDescription', {}).get('Version', '0+unknown')

    if Version(cvers).public != Version(dvers).public:
        return f'Previous output generated by version {dvers} found.'

    return None
