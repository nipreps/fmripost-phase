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
"""Interfaces for phase regression."""

import os

import nibabel as nb
import numpy as np
from nipype import logging
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)

LOGGER = logging.getLogger('nipype.interface')


class _PhaseRegressionInputSpec(BaseInterfaceInputSpec):
    magnitude = File(exists=True, mandatory=True, desc='Magnitude series')
    phase = File(exists=True, mandatory=True, desc='Unwrapped phase series, in radians')
    mask = File(exists=True, mandatory=True, desc='Brain mask on the grid of the series')
    TR = traits.Float(mandatory=True, desc='Repetition time, in seconds')
    method = traits.Enum(
        'ols',
        'odr',
        usedefault=True,
        desc='Ordinary least squares, or orthogonal distance regression',
    )
    noise_filter = traits.Float(
        desc=(
            'Frequency (Hz) above which the series are considered noise, only used by "odr". '
            'By default, it is estimated from the respiration peak of the phase'
        ),
    )
    skip_vols = traits.Int(
        0,
        usedefault=True,
        desc='Non-steady-state volumes at the start of the series, left out of the fit',
    )


class _PhaseRegressionOutputSpec(TraitedSpec):
    denoised = File(exists=True, desc='Magnitude series without the phase-related signal')
    noise = File(exists=True, desc='Phase-related signal of the magnitude')
    noise_filter = traits.Float(desc='Frequency (Hz) above which noise was estimated, with "odr"')


class PhaseRegression(SimpleInterface):
    """Regress the phase out of the magnitude, in each voxel.

    The magnitude keeps its mean and slow trends, and is the sum of the two outputs.
    It is unchanged outside the mask and in the non-steady-state volumes.
    See :func:`~fmripost_phase.utils.regression.phase_regression`.
    """

    input_spec = _PhaseRegressionInputSpec
    output_spec = _PhaseRegressionOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.interfaces.complex import _float_image
        from fmripost_phase.utils.regression import phase_regression

        mag_img = nb.load(self.inputs.magnitude)
        phase_img = nb.load(self.inputs.phase)
        mask_img = nb.load(self.inputs.mask)
        if mag_img.ndim != 4 or phase_img.shape != mag_img.shape:
            raise ValueError(
                f'The magnitude {mag_img.shape} and phase {phase_img.shape} are not 4D '
                'series of the same shape.'
            )

        if mask_img.shape[:3] != mag_img.shape[:3]:
            raise ValueError(
                f'The mask {mask_img.shape} is not on the grid of the series {mag_img.shape}.'
            )

        mask = np.asanyarray(mask_img.dataobj).reshape(mag_img.shape[:3]) > 0
        if not mask.any():
            raise ValueError(f'The mask {self.inputs.mask} is empty.')

        skip_vols = self.inputs.skip_vols
        cutoff = self.inputs.noise_filter if isdefined(self.inputs.noise_filter) else None
        magnitude = mag_img.get_fdata(dtype=np.float32, caching='unchanged')
        phase = phase_img.get_fdata(dtype=np.float32, caching='unchanged')[mask]
        fitted, cutoff = phase_regression(
            magnitude[mask][:, skip_vols:],
            phase[:, skip_vols:],
            t_r=self.inputs.TR,
            method=self.inputs.method,
            cutoff=cutoff,
        )
        if cutoff is not None:
            LOGGER.info('Phase regression: noise was estimated above %.3f Hz.', cutoff)
            self._results['noise_filter'] = float(cutoff)

        noise = np.zeros(mag_img.shape, dtype=np.float32)
        noise[mask, skip_vols:] = fitted

        for name, data in (('denoised', magnitude - noise), ('noise', noise)):
            self._results[name] = os.path.join(runtime.cwd, f'{name}.nii.gz')
            _float_image(data, mag_img).to_filename(self._results[name])

        return runtime
