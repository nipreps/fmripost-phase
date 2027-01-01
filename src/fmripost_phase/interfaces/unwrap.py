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
"""Interfaces for the unwrapped phase."""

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


class _StaticPhaseOffsetInputSpec(BaseInterfaceInputSpec):
    phase = traits.List(
        File(exists=True),
        mandatory=True,
        minlen=2,
        desc='Phase series of each echo before unwrapping, in radians',
    )
    unwrapped = traits.List(
        File(exists=True),
        mandatory=True,
        minlen=2,
        desc='Phase series of each echo, unwrapped by warpkit, in radians',
    )
    mask_file = File(
        exists=True,
        mandatory=True,
        desc='Voxels that warpkit unwrapped in each volume (4D)',
    )
    echo_times = traits.List(
        traits.Float,
        mandatory=True,
        minlen=2,
        desc='Echo time of each echo',
    )


class _StaticPhaseOffsetOutputSpec(TraitedSpec):
    out_files = traits.List(
        File(exists=True),
        desc='Unwrapped phase of each echo, without a static phase offset only',
    )


class StaticPhaseOffset(SimpleInterface):
    """Add the changes over time of the phase offset *warpkit* removed back to each echo.

    See :func:`~fmripost_phase.utils.unwrap.phase_offset_change`.
    """

    input_spec = _StaticPhaseOffsetInputSpec
    output_spec = _StaticPhaseOffsetOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.utils.unwrap import phase_offset_change

        n_echoes = len(self.inputs.echo_times)
        if not len(self.inputs.phase) == len(self.inputs.unwrapped) == n_echoes:
            raise ValueError(
                f'{len(self.inputs.phase)} phase series, {len(self.inputs.unwrapped)} '
                f'unwrapped series and {n_echoes} echo times were given.'
            )

        # warpkit estimates the offset from the echoes with the shortest echo times
        shortest = int(np.argmin(self.inputs.echo_times))
        phase_img = nb.load(self.inputs.phase[shortest])
        mask_img = nb.load(self.inputs.mask_file)
        unwrapped_imgs = [nb.load(path) for path in self.inputs.unwrapped]
        for img in (mask_img, *unwrapped_imgs):
            if img.shape != phase_img.shape:
                raise ValueError(
                    f'{img.get_filename()} (shape {img.shape}) is not on the grid of '
                    f'{phase_img.get_filename()} (shape {phase_img.shape}).'
                )

        # Slice by slice, to limit the memory of the intermediate arrays
        phase = phase_img.get_fdata(dtype=np.float32, caching='unchanged')
        first_echo = np.asanyarray(unwrapped_imgs[shortest].dataobj)
        mask = np.asanyarray(mask_img.dataobj)
        change = np.empty(phase.shape, dtype=np.float32)
        for k in range(phase.shape[2]):
            change[:, :, k] = phase_offset_change(
                phase[:, :, k],
                first_echo[:, :, k],
                mask[:, :, k],
            )

        del phase, first_echo, mask

        self._results['out_files'] = []
        for i_echo, img in enumerate(unwrapped_imgs, start=1):
            corrected = img.get_fdata(dtype=np.float32, caching='unchanged') + change
            out_img = nb.Nifti1Image(corrected, img.affine, img.header)
            out_img.set_data_dtype(np.float32)
            out_img.header.set_slope_inter(1, 0)
            out_file = os.path.join(runtime.cwd, f'unwrapped_echo-{i_echo:02d}.nii')
            out_img.to_filename(out_file)
            self._results['out_files'].append(out_file)

        return runtime


class _UnwrapOverTimeInputSpec(BaseInterfaceInputSpec):
    phase = traits.List(
        File(exists=True),
        mandatory=True,
        minlen=2,
        desc='Phase series of each echo, unwrapped in space, in radians',
    )
    magnitude = traits.List(
        File(exists=True),
        mandatory=True,
        minlen=2,
        desc='Magnitude series of each echo, which weight the echoes',
    )
    mask_file = File(
        exists=True,
        mandatory=True,
        desc='Voxels that were unwrapped in each volume (4D)',
    )
    echo_times = traits.List(
        traits.Float,
        mandatory=True,
        minlen=2,
        desc='Echo time of each echo',
    )


class _UnwrapOverTimeOutputSpec(TraitedSpec):
    out_files = traits.List(
        File(exists=True),
        desc='Phase series of each echo, unwrapped in space and time, in radians',
    )


class UnwrapOverTime(SimpleInterface):
    """Unwrap the echoes of a run over time, from the shortest echo time to the longest.

    Each echo is unwrapped with the changes over time that the shorter ones predict.
    See :func:`~fmripost_phase.utils.unwrap.unwrap_echo_over_time`.
    """

    input_spec = _UnwrapOverTimeInputSpec
    output_spec = _UnwrapOverTimeOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.utils.unwrap import EchoFit, unwrap_echo_over_time

        echo_times = self.inputs.echo_times
        n_echoes = len(echo_times)
        if not len(self.inputs.phase) == len(self.inputs.magnitude) == n_echoes:
            raise ValueError(
                f'{len(self.inputs.phase)} phase series, {len(self.inputs.magnitude)} '
                f'magnitude series and {n_echoes} echo times were given.'
            )

        mask_img = nb.load(self.inputs.mask_file)
        for path in (*self.inputs.phase, *self.inputs.magnitude):
            shape = nb.load(path).shape
            if shape != mask_img.shape:
                raise ValueError(
                    f'{path} (shape {shape}) is not on the grid of '
                    f'{self.inputs.mask_file} (shape {mask_img.shape}).'
                )

        mask = np.asanyarray(mask_img.dataobj) > 0
        # Slice by slice, to limit the memory of the intermediate arrays
        slices = [
            (slice(None), slice(None), k) for k in range(mask.shape[2]) if mask[:, :, k].any()
        ]
        voxels = [mask[index].any(axis=-1) for index in slices]
        fits = [EchoFit() for _ in slices]
        out_files = [None] * n_echoes
        for rank, i_echo in enumerate(np.argsort(echo_times, kind='stable')):
            echo_time = echo_times[i_echo]
            magnitude_img = nb.load(self.inputs.magnitude[i_echo])
            magnitude = np.asanyarray(magnitude_img.dataobj, dtype=np.float32)
            img = nb.load(self.inputs.phase[i_echo])
            phase = img.get_fdata(dtype=np.float32, caching='unchanged')
            for index, inside, fit in zip(slices, voxels, fits, strict=True):
                in_mask = mask[index][inside]
                unwrapped = unwrap_echo_over_time(
                    phase[index][inside],
                    in_mask,
                    change=fit.predict(echo_time) if rank else None,
                )
                fit.add(unwrapped, in_mask, magnitude[index][inside], echo_time)
                phase[index][inside] = unwrapped

            out_img = nb.Nifti1Image(phase, img.affine, img.header)
            out_img.set_data_dtype(np.float32)
            out_img.header.set_slope_inter(1, 0)
            out_file = os.path.join(runtime.cwd, f'unwrapped_time_echo-{i_echo + 1:02d}.nii')
            out_img.to_filename(out_file)
            out_files[i_echo] = out_file

        self._results['out_files'] = out_files
        return runtime
