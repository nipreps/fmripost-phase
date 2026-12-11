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
"""Utilities to handle BIDS inputs."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from bids.layout import BIDSLayout, Config, parse_file_entities
from bids.utils import listify
from niworkflows.utils.spaces import SpatialReferences

from fmripost_phase.data import load as load_data

#: The entities that identify a BOLD run
RUN_ENTITIES = (
    'subject',
    'session',
    'task',
    'acquisition',
    'ceagent',
    'reconstruction',
    'direction',
    'run',
)

#: Transforms that belong to the anatomical data, shared by all runs of a subject
ANAT_TRANSFORMS = ('anat2outputspaces_xfm', 'mni2009c2anat_xfm')


def drop_echo(bold_file: str | Path) -> str:
    """Return ``bold_file`` without its ``echo`` entity.

    fMRIPrep combines the echoes of a multi-echo run into one series, whose
    derivatives carry no ``echo`` entity. This name stands for the combined run.

    Examples
    --------
    >>> drop_echo('sub-01/func/sub-01_task-rest_echo-2_part-mag_bold.nii.gz')
    'sub-01/func/sub-01_task-rest_part-mag_bold.nii.gz'
    >>> drop_echo('sub-01/func/sub-01_task-rest_bold.nii.gz')
    'sub-01/func/sub-01_task-rest_bold.nii.gz'
    """
    path = Path(bold_file)
    return str(path.with_name(re.sub(r'_echo-[a-zA-Z0-9]+(?=_)', '', path.name)))


def run_entities(bold_file: str | Path, filters: dict | None = None) -> dict:
    """Return the entities that identify the run of ``bold_file``.

    Every entity of :data:`RUN_ENTITIES` is returned. Those absent from the file
    name are ``None``, which PyBIDS queries read as "absent", so that queries for
    the run's derivatives do not match runs that differ only by having one of them
    (e.g., ``task-rest_acq-mb`` for ``task-rest``).
    Other entities of the file name (e.g., ``space`` or ``desc``) are left out,
    so they do not leak into queries for other kinds of derivatives.

    ``filters`` only supply the subject, when it cannot be parsed from the path:
    the file name identifies the run.

    Examples
    --------
    >>> entities = run_entities(
    ...     'sub-01/ses-1/func/sub-01_ses-1_task-rest_run-2_space-MNI152NLin6Asym_'
    ...     'res-2_desc-preproc_bold.nii.gz'
    ... )
    >>> {key: value for key, value in entities.items() if value is not None}
    {'subject': '01', 'session': '1', 'task': 'rest', 'run': 2}
    >>> [key for key, value in entities.items() if value is None]
    ['acquisition', 'ceagent', 'reconstruction', 'direction']

    The file name wins over ``filters``:

    >>> entities = run_entities(
    ...     'sub-01_task-rest_acq-mb_bold.nii.gz',
    ...     {'subject': '01', 'acquisition': 'other', 'run': 1},
    ... )
    >>> {key: value for key, value in entities.items() if value is not None}
    {'subject': '01', 'task': 'rest', 'acquisition': 'mb'}

    """
    parsed = parse_file_entities(str(bold_file))
    entities = {key: parsed.get(key) for key in RUN_ENTITIES}
    if entities['subject'] is None:
        # PyBIDS only parses the subject after a path separator (sub-<label>/...)
        entities['subject'] = (filters or {}).get('subject')

    if entities['subject'] is None:
        raise ValueError(f'Cannot determine the subject of {bold_file}')

    return entities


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


def _select(key, items, allow_multiple, anat=False):
    """Pick the result of a query, raising if a run-level query is ambiguous."""
    if not items:
        return None

    if not allow_multiple and len(items) > 1 and anat:
        # Anatomical derivatives may have several matches (e.g., T1w and T2w),
        # but we just grab the first one
        return items[0]

    if not allow_multiple and len(items) > 1:
        raise ValueError(f'Multiple files found for {key}: {items}')

    return items[0] if len(items) == 1 else items


def collect_derivatives(
    raw_dataset: Path | BIDSLayout | None,
    derivatives_dataset: Path | BIDSLayout | None,
    entities: dict | None,
    fieldmap_id: str | None,
    spec: dict | None = None,
    patterns: list[str] | None = None,
    allow_multiple: bool = False,
    spaces: SpatialReferences | None = None,
) -> dict:
    """Gather existing derivatives and raw phase data, and compose a cache.

    Parameters
    ----------
    raw_dataset : Path | BIDSLayout | None
        Path to the raw dataset or a BIDSLayout instance.
        The raw magnitude and phase data (and their noRF scans) are collected from it.
    derivatives_dataset : Path | BIDSLayout
        Path to the derivatives dataset or a BIDSLayout instance.
    entities : dict
        Dictionary of entities to use for filtering.
        Derivatives of a multi-echo run have no ``echo`` entity, so pass the entities
        of the run (see :func:`run_entities`) for derivatives,
        and add the ``echo`` entity to select one echo of the raw data.
    fieldmap_id : str | None
        Fieldmap ID to use for filtering. If None, the run's transform to any
        field map is collected (fMRIPrep writes at most one per run).
    spec : dict | None
        Specification dictionary.
    patterns : list[str] | None
        List of patterns to use for filtering.
    allow_multiple : bool
        Allow multiple files to be returned for a given query.
    spaces : SpatialReferences | None
        Spatial references to select for. The anatomical transforms to the standard
        spaces among them are collected under ``anat2outputspaces_xfm``,
        in the order of ``spaces.cached.get_spaces(nonstandard=False, dim=(3,))``.

    Returns
    -------
    derivs_cache : dict
        Dictionary with keys corresponding to the derivatives and values
        corresponding to the file paths.
    """
    if not entities:
        entities = {}

    _spec = None
    if spec is None or patterns is None:
        _spec = json.loads(load_data.readable('io_spec.json').read_text())

        if spec is None:
            spec = _spec['queries']

        if patterns is None:
            patterns = _spec['default_path_patterns']

        _spec.pop('queries')

        # Newer PyBIDS releases define some of our custom entities (e.g., segmentation)
        # in their built-in configs, and registering an entity twice fails while indexing.
        builtin_entities = {
            name
            for config_name in ('bids', 'derivatives')
            for name in Config.load(config_name).entities
        }
        _spec['entities'] = [
            entity for entity in _spec['entities'] if entity['name'] not in builtin_entities
        ]

    config = ['bids', 'derivatives']
    if _spec:
        config = ['bids', 'derivatives', _spec]

    # Derivatives of a multi-echo run have no echo entity
    deriv_entities = {k: v for k, v in entities.items() if k != 'echo'}
    # Anatomical derivatives may be at the session or subject level,
    # but only from the run's subject
    anat_entities = {
        'subject': entities.get('subject'),
        'session': [entities.get('session'), None],
    }

    # Search for derivatives data
    derivs_cache = defaultdict(list, {})
    if derivatives_dataset is not None:
        layout = derivatives_dataset
        if isinstance(layout, Path):
            layout = BIDSLayout(
                layout,
                config=config,
                validate=False,
            )

        for k, q in spec['derivatives'].items():
            # Combine entities with query. Query values override file entities.
            anat = k.startswith('anat')
            query = {**(anat_entities if anat else deriv_entities), **q}
            item = layout.get(return_type='filename', **query)
            derivs_cache[k] = _select(k, item, allow_multiple, anat=anat)

        for k, q in spec['transforms'].items():
            if k == 'anat2outputspaces_xfm':
                # Collected per output space below
                continue

            if k in ANAT_TRANSFORMS:
                query = {**anat_entities, **q}
            else:
                query = {**deriv_entities, **q}

            if k == 'boldref2fmap' and fieldmap_id is not None:
                query['to'] = fieldmap_id

            item = layout.get(return_type='filename', **query)
            if k == 'boldref2fmap' and fieldmap_id is None:
                # Without the field map's ID, the query also matches coregistration
                # transforms that have no desc entity (e.g., from-boldref_to-T1w)
                anat_targets = listify(spec['transforms']['boldref2anat']['to'])
                item = [f for f in item if parse_file_entities(f).get('to') not in anat_targets]

            derivs_cache[k] = _select(k, item, allow_multiple, anat=k in ANAT_TRANSFORMS)

        # Search for transforms to the requested standard output spaces
        if spaces is not None:
            std_spaces = spaces.cached.get_spaces(nonstandard=False, dim=(3,))
            anat2outputspaces_xfm = []
            for space in std_spaces:
                anat2space_query = {
                    **anat_entities,
                    **spec['transforms']['anat2outputspaces_xfm'],
                    'to': space,
                }
                item = layout.get(return_type='filename', **anat2space_query)
                anat2outputspaces_xfm.append(item[0] if item else None)

            derivs_cache['outputspaces'] = std_spaces
            derivs_cache['anat2outputspaces_xfm'] = anat2outputspaces_xfm

    # Search for raw BOLD data
    if raw_dataset is not None:
        if isinstance(raw_dataset, Path):
            raw_layout = BIDSLayout(raw_dataset, config=['bids'], validate=False)
        else:
            raw_layout = raw_dataset

        for k, q in spec['raw'].items():
            # Combine entities with query. Query values override file entities.
            query = {**entities, **q}
            item = raw_layout.get(return_type='filename', **query)
            if not item:
                derivs_cache[k] = None
            elif not allow_multiple and len({drop_echo(f) for f in item}) > 1:
                # The echoes of one multi-echo run are collected together
                raise ValueError(f'Multiple files found for {k}: {item}')
            else:
                derivs_cache[k] = item[0] if len(item) == 1 else item

    return derivs_cache


def check_output_spaces(derivs_cache: dict) -> None:
    """Check that a transform to each requested standard output space was found.

    Parameters
    ----------
    derivs_cache : dict
        Derivatives collected by :func:`collect_derivatives`,
        merged across derivatives datasets.

    Raises
    ------
    ValueError
        If some requested standard space has no anatomical transform to it.

    Examples
    --------
    >>> check_output_spaces(
    ...     {
    ...         'outputspaces': ['MNI152NLin6Asym', 'MNI152NLin2009cAsym'],
    ...         'anat2outputspaces_xfm': ['xfm1.h5', 'xfm2.h5'],
    ...     },
    ... )
    >>> check_output_spaces(
    ...     {
    ...         'outputspaces': ['MNI152NLin6Asym', 'MNI152NLin2009cAsym'],
    ...         'anat2outputspaces_xfm': ['xfm1.h5', None],
    ...     },
    ... )
    Traceback (most recent call last):
    ...
    ValueError: Transforms to the following requested spaces not found: MNI152NLin2009cAsym.
    """
    spaces = derivs_cache.get('outputspaces') or []
    xfms = derivs_cache.get('anat2outputspaces_xfm') or [None] * len(spaces)
    missing = [space for space, xfm in zip(spaces, xfms, strict=True) if not xfm]
    if missing:
        raise ValueError(
            f'Transforms to the following requested spaces not found: {", ".join(missing)}.'
        )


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


def validate_input_dir(exec_env, bids_dir, participant_label, need_T1w=True):
    # Ignore issues and warnings that should not influence FMRIPREP
    import subprocess
    import sys
    import tempfile

    validator_config_dict = {
        'ignore': [
            'EVENTS_COLUMN_ONSET',
            'EVENTS_COLUMN_DURATION',
            'TSV_EQUAL_ROWS',
            'TSV_EMPTY_CELL',
            'TSV_IMPROPER_NA',
            'VOLUME_COUNT_MISMATCH',
            'BVAL_MULTIPLE_ROWS',
            'BVEC_NUMBER_ROWS',
            'DWI_MISSING_BVAL',
            'INCONSISTENT_SUBJECTS',
            'INCONSISTENT_PARAMETERS',
            'BVEC_ROW_LENGTH',
            'B_FILE',
            'PARTICIPANT_ID_COLUMN',
            'PARTICIPANT_ID_MISMATCH',
            'TASK_NAME_MUST_DEFINE',
            'PHENOTYPE_SUBJECTS_MISSING',
            'STIMULUS_FILE_MISSING',
            'DWI_MISSING_BVEC',
            'EVENTS_TSV_MISSING',
            'TSV_IMPROPER_NA',
            'ACQTIME_FMT',
            'Participants age 89 or higher',
            'DATASET_DESCRIPTION_JSON_MISSING',
            'FILENAME_COLUMN',
            'WRONG_NEW_LINE',
            'MISSING_TSV_COLUMN_CHANNELS',
            'MISSING_TSV_COLUMN_IEEG_CHANNELS',
            'MISSING_TSV_COLUMN_IEEG_ELECTRODES',
            'UNUSED_STIMULUS',
            'CHANNELS_COLUMN_SFREQ',
            'CHANNELS_COLUMN_LOWCUT',
            'CHANNELS_COLUMN_HIGHCUT',
            'CHANNELS_COLUMN_NOTCH',
            'CUSTOM_COLUMN_WITHOUT_DESCRIPTION',
            'ACQTIME_FMT',
            'SUSPICIOUSLY_LONG_EVENT_DESIGN',
            'SUSPICIOUSLY_SHORT_EVENT_DESIGN',
            'MALFORMED_BVEC',
            'MALFORMED_BVAL',
            'MISSING_TSV_COLUMN_EEG_ELECTRODES',
            'MISSING_SESSION',
        ],
        'error': ['NO_T1W'] if need_T1w else [],
        'ignoredFiles': ['/dataset_description.json', '/participants.tsv'],
    }
    # Limit validation only to data from requested participants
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
            raise RuntimeError(error_msg % ','.join(bad_labels))

        ignored_subs = all_subs.difference(selected_subs)
        if ignored_subs:
            for sub in ignored_subs:
                validator_config_dict['ignoredFiles'].append(f'/sub-{sub}/**')
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.json') as temp:
        temp.write(json.dumps(validator_config_dict))
        temp.flush()
        try:
            subprocess.check_call(['bids-validator', str(bids_dir), '-c', temp.name])  # noqa: S607
        except FileNotFoundError:
            print('bids-validator does not appear to be installed', file=sys.stderr)
