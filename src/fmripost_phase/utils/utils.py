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
"""Utility functions for fMRIPost-phase."""

import logging

LGR = logging.getLogger(__name__)


def _get_wf_name(bold_fname, prefix):
    """Derive the workflow name for supplied BOLD file.

    >>> _get_wf_name("/completely/made/up/path/sub-01_task-nback_bold.nii.gz", "phase")
    'phase_task_nback_wf'
    >>> _get_wf_name(
    ...     "/completely/made/up/path/sub-01_task-nback_run-01_echo-1_bold.nii.gz",
    ...     "preproc",
    ... )
    'preproc_task_nback_run_01_echo_1_wf'

    """
    from nipype.utils.filemanip import split_filename

    fname = split_filename(bold_fname)[1]
    fname_nosub = '_'.join(fname.split('_')[1:-1])
    return f'{prefix}_{fname_nosub.replace("-", "_")}_wf'


def clean_datasinks(workflow):
    """Overwrite ``out_path_base`` of DataSinks and put reportlets in ``figures``."""
    for node in workflow.list_node_names():
        if node.split('.')[-1].startswith('ds_'):
            workflow.get_node(node).interface.out_path_base = ''

        if node.split('.')[-1].startswith('ds_report_'):
            workflow.get_node(node).interface.datatype = 'figures'

    return workflow


def update_dict(orig_dict, new_dict):
    """Update dictionary with values from another dictionary.

    Values in ``new_dict`` replace those in ``orig_dict``, except for None,
    which never replaces a value. Lists of the same length (e.g., one file per
    output space) are merged item by item, by the same rule.

    Parameters
    ----------
    orig_dict : dict
        Original dictionary.
    new_dict : dict
        Dictionary with new values.

    Returns
    -------
    updated_dict : dict
        Updated dictionary.

    Examples
    --------
    >>> update_dict({'a': 'a1.nii', 'b': 'b1.nii'}, {'a': 'a2.nii', 'b': None, 'c': 'c2.nii'})
    Updating a from a1.nii to a2.nii
    {'a': 'a2.nii', 'b': 'b1.nii', 'c': 'c2.nii'}
    >>> update_dict({'spaces': ['bold.nii', None]}, {'spaces': [None, 'xfm.h5']})
    {'spaces': ['bold.nii', 'xfm.h5']}
    """
    updated_dict = orig_dict.copy()
    for key, value in new_dict.items():
        if value is None:
            continue

        orig_value = orig_dict.get(key)
        if (
            isinstance(orig_value, list)
            and isinstance(value, list)
            and len(orig_value) == len(value)
        ):
            updated_dict[key] = [
                orig_item if new_item is None else new_item
                for orig_item, new_item in zip(orig_value, value, strict=True)
            ]
            continue

        if orig_value is not None:
            print(f'Updating {key} from {orig_value} to {value}')

        updated_dict[key] = value

    return updated_dict
