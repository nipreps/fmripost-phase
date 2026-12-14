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
"""Interfaces for quantitative susceptibility mapping (QSM)."""

import os

import nibabel as nb
import numpy as np
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)


class _VSHARPInputSpec(BaseInterfaceInputSpec):
    in_file = File(
        exists=True,
        mandatory=True,
        desc='Total field map, 3D or 4D (volumes on the last axis)',
    )
    mask_file = File(exists=True, mandatory=True, desc='3D brain mask')
    dimensions = traits.Enum(
        '3d',
        '2d',
        usedefault=True,
        desc='3D V-SHARP with spheres, or 2D V-SHARP with discs in each slice',
    )
    slice_encoding_direction = traits.Enum(
        'k',
        'k-',
        'j',
        'j-',
        'i',
        'i-',
        usedefault=True,
        desc='Slice-encoding direction (BIDS SliceEncodingDirection), for 2D V-SHARP',
    )
    radii = traits.List(
        traits.Float,
        desc='Kernel radii, in mm (default: from max_radius down, in voxel steps)',
    )
    max_radius = traits.Float(
        20.0,
        usedefault=True,
        desc='Largest kernel radius, in mm, when radii is not given',
    )
    threshold = traits.Range(
        0.0,
        1.0,
        value=0.05,
        exclude_low=True,
        exclude_high=True,
        usedefault=True,
        desc='Truncation threshold of the deconvolution, between 0 and 1 (exclusive)',
    )


class _VSHARPOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Local field map, in the units of the input')
    out_mask = File(exists=True, desc='Eroded mask, where the local field is defined')


class VSHARP(SimpleInterface):
    """Remove the background field with V-SHARP, in 3D or slice by slice in 2D.

    See :func:`fmripost_phase.utils.qsm.vsharp`. The field map should be in the
    acquisition (unresampled) space, so that its slices are the acquired slices.
    """

    input_spec = _VSHARPInputSpec
    output_spec = _VSHARPOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.utils.qsm import default_radii, vsharp

        field_img = nb.load(self.inputs.in_file)
        mask_img = nb.load(self.inputs.mask_file)
        if not np.allclose(field_img.affine, mask_img.affine, atol=1e-3):
            raise ValueError('The field map and the mask are not in the same space.')

        voxel_size = np.asarray(field_img.header.get_zooms()[:3], dtype=float)
        slice_axis = None
        if self.inputs.dimensions == '2d':
            slice_axis = 'ijk'.index(self.inputs.slice_encoding_direction[0])

        kernel_axes = [ax for ax in range(3) if ax != slice_axis]
        if isdefined(self.inputs.radii) and self.inputs.radii:
            radii = list(self.inputs.radii)
        else:
            radii = default_radii(voxel_size[kernel_axes], max_radius=self.inputs.max_radius)

        local_field, out_mask = vsharp(
            field_img.get_fdata(dtype=np.float32),
            np.asanyarray(mask_img.dataobj),
            voxel_size,
            radii=radii,
            threshold=self.inputs.threshold,
            slice_axis=slice_axis,
        )

        self._results['out_file'] = os.path.abspath('local_field.nii.gz')
        out_img = nb.Nifti1Image(
            local_field.astype(np.float32),
            field_img.affine,
            field_img.header,
        )
        out_img.set_data_dtype(np.float32)
        out_img.header.set_slope_inter(1, 0)
        out_img.to_filename(self._results['out_file'])

        self._results['out_mask'] = os.path.abspath('local_field_mask.nii.gz')
        mask_out = nb.Nifti1Image(out_mask.astype(np.uint8), mask_img.affine, mask_img.header)
        mask_out.set_data_dtype(np.uint8)
        mask_out.header.set_slope_inter(1, 0)
        mask_out.to_filename(self._results['out_mask'])
        return runtime
