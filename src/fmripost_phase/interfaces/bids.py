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
"""BIDS-related interfaces for fMRIPost-Phase."""

from json import loads

from fmripost.interfaces.bids import DerivativesDataSink as _FMRIPostDataSink

from fmripost_phase.data import load as load_data

#: fMRIPost-Phase's entities and path patterns
fmripost_phase_spec = loads(load_data('io_spec.json').read_text())


class DerivativesDataSink(
    _FMRIPostDataSink,
    entities=fmripost_phase_spec['entities'],
    patterns=fmripost_phase_spec['default_path_patterns'],
):
    """Store derivative files.

    A child class of fMRIPost's DerivativesDataSink, which names surface and CIFTI
    outputs as fMRIPrep does, using fMRIPost-Phase's entities and path patterns.
    The surface or CIFTI density may be given as ``den`` or ``density``.
    """
