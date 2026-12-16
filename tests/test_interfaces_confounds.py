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
"""Tests for fmripost_phase.interfaces.confounds."""

import pandas as pd

from fmripost_phase.interfaces.confounds import FilterDropped


def test_filter_dropped(tmp_path):
    """Only rows whose ``retained`` column is true are kept."""
    in_file = tmp_path / 'metadata.tsv'
    pd.DataFrame(
        {
            'component': ['c00', 'c01', 'c02'],
            'retained': [True, False, True],
            'mask': ['CSF', 'n/a', 'WM'],
        }
    ).to_csv(in_file, sep='\t', index=False)

    result = FilterDropped(in_file=str(in_file)).run(cwd=str(tmp_path))

    out = pd.read_csv(result.outputs.out_file, sep='\t')
    assert result.outputs.out_file.endswith('metadata_filtered.tsv')
    assert out['component'].tolist() == ['c00', 'c02']
    assert out['retained'].all()
