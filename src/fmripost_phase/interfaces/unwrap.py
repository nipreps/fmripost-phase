# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2026 The NiPreps Developers <nipreps@gmail.com>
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
"""Interfaces for phase unwrapping over time."""

import os

import nibabel as nb
import numpy as np
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    traits,
)


class _TemporalUnwrapInputSpec(BaseInterfaceInputSpec):
    in_file = File(
        exists=True,
        mandatory=True,
        desc='Phase series unwrapped in space, volume by volume, in radians',
    )
    mask_file = File(
        exists=True,
        mandatory=True,
        desc='Brain mask on the grid of the series, over which the volumes are correlated',
    )
    threshold = traits.Range(
        low=-1.0,
        high=1.0,
        value=0.98,
        usedefault=True,
        desc='Minimum correlation for a volume to enter the average of another',
    )


class _TemporalUnwrapOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Phase series unwrapped in space and time, in radians')


class TemporalUnwrap(SimpleInterface):
    """Unwrap a spatially unwrapped phase series over time, as *warpkit* does.

    See :func:`~fmripost_phase.utils.unwrap.temporal_unwrap`.
    """

    input_spec = _TemporalUnwrapInputSpec
    output_spec = _TemporalUnwrapOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.utils.unwrap import temporal_unwrap

        phase_img = nb.load(self.inputs.in_file)
        mask_img = nb.load(self.inputs.mask_file)
        if phase_img.ndim != 4:
            raise ValueError(f'{self.inputs.in_file} is not a 4D series.')

        if mask_img.shape[:3] != phase_img.shape[:3]:
            raise ValueError(
                f'The mask {self.inputs.mask_file} (shape {mask_img.shape}) is not on the '
                f'grid of {self.inputs.in_file} (shape {phase_img.shape}).'
            )

        mask = np.asanyarray(mask_img.dataobj).reshape(mask_img.shape[:3]) > 0
        corrected = temporal_unwrap(
            phase_img.get_fdata(dtype=np.float32),
            mask,
            threshold=self.inputs.threshold,
        )

        out_img = nb.Nifti1Image(corrected, phase_img.affine, phase_img.header)
        out_img.set_data_dtype(np.float32)
        out_img.header.set_slope_inter(1, 0)
        self._results['out_file'] = os.path.join(runtime.cwd, 'unwrapped_temporal.nii.gz')
        out_img.to_filename(self._results['out_file'])
        return runtime
