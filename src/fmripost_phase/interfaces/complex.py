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
"""Interfaces for working with complex-valued data."""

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


def _float_image(data, reference):
    """Make a float32 image of ``data``, with the affine and header of ``reference``."""
    img = nb.Nifti1Image(data.astype(np.float32), reference.affine, reference.header)
    img.set_data_dtype(np.float32)
    img.header.set_slope_inter(1, 0)
    return img


class _CartesianToPolarInputSpec(BaseInterfaceInputSpec):
    real = File(exists=True, desc='Real-valued image')
    imaginary = File(exists=True, desc='Imaginary-valued image')


class _CartesianToPolarOutputSpec(TraitedSpec):
    magnitude = File(exists=True, desc='Magnitude image')
    phase = File(exists=True, desc='Phase image')


class CartesianToPolar(SimpleInterface):
    """Convert Cartesian (real and imaginary) images into polar (magnitude and phase) images."""

    input_spec = _CartesianToPolarInputSpec
    output_spec = _CartesianToPolarOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.utils.complex import to_mag, to_phase

        self._results['magnitude'] = os.path.abspath('magnitude.nii.gz')
        self._results['phase'] = os.path.abspath('phase.nii.gz')
        real_img = nb.load(self.inputs.real)
        real_data = real_img.get_fdata(dtype=np.float32)
        imaginary_img = nb.load(self.inputs.imaginary)
        imaginary_data = imaginary_img.get_fdata(dtype=np.float32)

        magnitude_data = to_mag(real_data, imaginary_data)
        phase_data = to_phase(real_data, imaginary_data)
        # Written as float32, whatever the input data type (e.g., int16 magnitude)
        magnitude_img = _float_image(magnitude_data, real_img)
        phase_img = _float_image(phase_data, real_img)
        magnitude_img.to_filename(self._results['magnitude'])
        phase_img.to_filename(self._results['phase'])
        return runtime


class _PolarToCartesianInputSpec(BaseInterfaceInputSpec):
    magnitude = File(exists=True, mandatory=True, desc='Magnitude image')
    phase = File(exists=True, mandatory=True, desc='Phase image')


class _PolarToCartesianOutputSpec(TraitedSpec):
    real = File(exists=True, desc='Real-valued image')
    imaginary = File(exists=True, desc='Imaginary-valued image')


class PolarToCartesian(SimpleInterface):
    """Convert polar (magnitude and phase) images into Cartesian (real and imaginary) images."""

    input_spec = _PolarToCartesianInputSpec
    output_spec = _PolarToCartesianOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.utils.complex import to_imag, to_real

        self._results['real'] = os.path.abspath('real.nii.gz')
        self._results['imaginary'] = os.path.abspath('imaginary.nii.gz')
        magnitude_img = nb.load(self.inputs.magnitude)
        magnitude_data = magnitude_img.get_fdata(dtype=np.float32)
        phase_img = nb.load(self.inputs.phase)
        phase_data = phase_img.get_fdata(dtype=np.float32)

        real_data = to_real(magnitude_data, phase_data)
        imaginary_data = to_imag(magnitude_data, phase_data)
        # Written as float32, whatever the input data type (e.g., int16 magnitude)
        real_img = _float_image(real_data, magnitude_img)
        imaginary_img = _float_image(imaginary_data, magnitude_img)
        real_img.to_filename(self._results['real'])
        imaginary_img.to_filename(self._results['imaginary'])
        return runtime


class _DeltaPhaseInputSpec(BaseInterfaceInputSpec):
    phase = File(exists=True, mandatory=True, desc='Phase series, in radians')
    skip_vols = traits.Int(
        0,
        usedefault=True,
        desc=(
            'Number of initial non-steady-state volumes, left out when choosing '
            'the middle (reference) volume'
        ),
    )


class _DeltaPhaseOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Phase change relative to the middle volume, in radians')
    wrap_fraction = File(
        exists=True,
        desc='Fraction of the steady-state volumes with a phase change above pi/2',
    )


class DeltaPhase(SimpleInterface):
    """Compute the temporal phase change (delta phi) of a series, by complex division.

    Also writes the fraction of the steady-state volumes of each voxel whose phase
    change is near wrapping. See :func:`~fmripost_phase.utils.complex.delta_phase`
    and :func:`~fmripost_phase.utils.complex.wrap_fraction`.
    """

    input_spec = _DeltaPhaseInputSpec
    output_spec = _DeltaPhaseOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.utils.complex import delta_phase, wrap_fraction

        phase_img = nb.load(self.inputs.phase)
        delta_data = delta_phase(
            phase_img.get_fdata(dtype=np.float32),
            skip_vols=self.inputs.skip_vols,
        )
        self._results['out_file'] = os.path.abspath('delta_phase.nii.gz')
        _float_image(delta_data, phase_img).to_filename(self._results['out_file'])

        fraction_img = _float_image(
            wrap_fraction(delta_data, skip_vols=self.inputs.skip_vols),
            phase_img,
        )
        fraction_img.header.set_xyzt_units(xyz=phase_img.header.get_xyzt_units()[0])
        self._results['wrap_fraction'] = os.path.abspath('delta_phase_wrap.nii.gz')
        fraction_img.to_filename(self._results['wrap_fraction'])
        return runtime


class _Scale2RadiansInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='Phase image in arbitrary units')
    scale = traits.Enum(
        'pi',
        '2pi',
        desc='Whether to scale between -pi to pi (pi) or 0 to 2*pi (2pi)',
    )


class _Scale2RadiansOutputSpec(TraitedSpec):
    out_file = File(desc='Phase image in radians (-pi to pi or 0 to 2*pi)')


class Scale2Radians(SimpleInterface):
    """Convert a phase map given in a.u. (e.g., 0-4096) to radians (-pi to pi or 0 to 2*pi)."""

    input_spec = _Scale2RadiansInputSpec
    output_spec = _Scale2RadiansOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np

        im = nb.load(self.inputs.in_file)
        data = im.get_fdata(caching='unchanged')
        hdr = im.header.copy()

        # Rescale to [0, 2*pi]
        data = (data - data.min()) * (2 * np.pi / (data.max() - data.min()))
        if self.inputs.scale == 'pi':
            # Rescale to [-pi, pi]
            data = data - np.pi

            # Round to float32 and clip
            data = np.clip(np.float32(data), -np.pi, np.pi)
        else:
            # Round to float32 and clip
            data = np.clip(np.float32(data), 0, 2 * np.pi)

        hdr.set_data_dtype(np.float32)
        hdr.set_xyzt_units('mm')

        self._results['out_file'] = os.path.abspath(os.path.join(runtime.cwd, 'radians.nii.gz'))
        nb.Nifti1Image(data, None, hdr).to_filename(self._results['out_file'])
        return runtime
