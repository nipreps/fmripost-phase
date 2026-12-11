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
"""LayNii is a C++ library for layer fMRI processing and analysis."""

import os

from nipype.interfaces.base import (
    CommandLine,
    CommandLineInputSpec,
    File,
    TraitedSpec,
    isdefined,
    traits,
)
from nipype.utils.filemanip import split_filename


class _LayNiiPhaseCommand(CommandLine):
    """Write LayNii's outputs in the working directory and report them.

    Without ``-output``, LayNii writes next to its input, in another node's directory.
    LayNii names each output after the basename, plus a suffix such as ``_phase_jolt``,
    keeping the basename's extension.
    """

    _suffix = None

    def _basename(self):
        if isdefined(self.inputs.output):
            return os.path.abspath(self.inputs.output)

        _, stem, _ = split_filename(self.inputs.in_file)
        return os.path.abspath(f'{stem}.nii.gz')

    def _gen_filename(self, name):
        if name == 'output':
            return self._basename()

        return None

    def _list_outputs(self):
        outputs = self._outputs().get()
        path, stem, ext = split_filename(self._basename())
        outputs['out_file'] = os.path.join(path, f'{stem}{self._output_suffix()}{ext or ".nii"}')
        return outputs

    def _output_suffix(self):
        return self._suffix


class _LayNiiPhaseJoltInputSpec(CommandLineInputSpec):
    """Input specification for LN2_PHASE_JOLT."""

    in_file = File(
        exists=True,
        position=0,
        argstr='-input %s',
        mandatory=True,
        desc=(
            'Nifti image that will be used to compute gradients. '
            'This can be a 4D nifti. '
            'In 4D case, 3D gradients will be computed for each volume.'
        ),
    )
    int13 = traits.Bool(
        False,
        argstr='-int13',
        mandatory=False,
        usedefault=True,
        desc=(
            'Cast the input range from [-4096 4096] to [0 2*pi]. '
            'This option is often needed with Siemens phase images as they '
            'commonly appear to be uint12 range with scl_slope = 2, and '
            'scl_inter = -4096 in the header. '
            'Meaning that the intended range is int13, '
            'even though the data type is uint16 and only int12 portion '
            'is used to store the phase values.'
        ),
    )
    phase_jump = traits.Bool(
        False,
        argstr='-phase_jump',
        mandatory=False,
        usedefault=True,
        desc='Output L1 norm of the 1st spatial derivative.',
    )
    twod = traits.Bool(
        False,
        argstr='-2D',
        mandatory=False,
        usedefault=True,
        desc='Do not compute along z. Experimental.',
    )
    output = traits.Str(
        argstr='-output %s',
        genfile=True,
        desc='Output basename for all outputs.',
    )
    debug = traits.Bool(
        False,
        argstr='-debug',
        mandatory=False,
        usedefault=True,
        desc='Save extra intermediate outputs.',
    )


class _LayNiiPhaseJoltOutputSpec(TraitedSpec):
    """Output specification for LN2_PHASE_JOLT."""

    out_file = File(exists=True)


class LayNiiPhaseJolt(_LayNiiPhaseCommand):
    """L1 norm of phase image second spatial derivatives.

    Uses 1-jump voxel neighbors for computations.
    """

    input_spec = _LayNiiPhaseJoltInputSpec
    output_spec = _LayNiiPhaseJoltOutputSpec

    _cmd = 'LN2_PHASE_JOLT'

    def _output_suffix(self):
        return '_phase_jump' if self.inputs.phase_jump else '_phase_jolt'


class _LayNiiPhaseLaplacianInputSpec(CommandLineInputSpec):
    """Input specification for LN2_PHASE_LAPLACIAN."""

    in_file = File(
        exists=True,
        position=0,
        argstr='-input %s',
        mandatory=True,
        desc=(
            'Nifti image that will be used to compute gradients. '
            'This can be a 4D nifti. '
            'In 4D case, 3D gradients will be computed for each volume.'
        ),
    )
    int13 = traits.Bool(
        False,
        argstr='-int13',
        mandatory=False,
        usedefault=True,
        desc=(
            'Cast the input range from [-4096 4096] to [0 2*pi]. '
            'This option is often needed with Siemens phase images as they '
            'commonly appear to be uint12 range with scl_slope = 2, and '
            'scl_inter = -4096 in the header. '
            'Meaning that the intended range is int13, '
            'even though the data type is uint16 and only int12 portion '
            'is used to store the phase values.'
        ),
    )
    twod = traits.Bool(
        False,
        argstr='-2D',
        mandatory=False,
        usedefault=True,
        desc='Do not compute along z. Experimental.',
    )
    output = traits.Str(
        argstr='-output %s',
        genfile=True,
        desc='Output basename for all outputs.',
    )
    debug = traits.Bool(
        False,
        argstr='-debug',
        mandatory=False,
        usedefault=True,
        desc='Save extra intermediate outputs.',
    )


class _LayNiiPhaseLaplacianOutputSpec(TraitedSpec):
    """Output specification for LN2_PHASE_LAPLACIAN."""

    out_file = File(exists=True)


class LayNiiPhaseLaplacian(_LayNiiPhaseCommand):
    """Laplacian of phase image."""

    input_spec = _LayNiiPhaseLaplacianInputSpec
    output_spec = _LayNiiPhaseLaplacianOutputSpec

    _cmd = 'LN2_PHASE_LAPLACIAN'
    _suffix = '_phase_laplacian'
