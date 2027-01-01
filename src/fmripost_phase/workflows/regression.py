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
"""Workflows for phase regression."""

from fmripost_phase import config


def init_phase_regression_wf(name_source, metadata, skip_vols=0, mem_gb=1):
    """Build a workflow that denoises a BOLD series using phase regression.

    The magnitude and unwrapped phase are detrended, and the phase is fitted to the
    magnitude in each voxel with ordinary least squares or orthogonal distance regression
    (``config.workflow.regression_method``). The latter follows
    https://github.com/brettliem/phaseprep and
    https://github.com/idevicente/Phase-based_denoising_pipeline.
    See :func:`~fmripost_phase.utils.regression.phase_regression`.

    Parameters
    ----------
    name_source : str
        Path to the raw magnitude BOLD series file.
    metadata : dict
        Metadata dictionary from BIDS JSON file.
    skip_vols : int
        Number of non-steady-state volumes at the start of the series.
        They are left out of the fit, and unchanged in the denoised series.
    mem_gb : float
        Estimated memory of the regression, in GB.

    Inputs
    ------
    magnitude : str
        Path to the magnitude BOLD series file after minimal preprocessing, in boldref space.
    phase : str
        Path to the unwrapped phase BOLD series file, in radians, in boldref space.
        It is used as given: a round trip through real and imaginary parts would
        wrap it again.
    bold_mask : str
        Path to the brain mask of the magnitude BOLD series in boldref space.

    Outputs
    -------
    denoised_magnitude : str
        Path to the magnitude BOLD series without the phase-related signal.
        It keeps its mean and slow trends.
    phase : str
        Path to the phase-related signal that was removed, in the units of the magnitude.
    """
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_phase.interfaces.regression import PhaseRegression
    from fmripost_phase.utils.utils import _get_wf_name

    workflow = Workflow(name=_get_wf_name(name_source, 'phase_regression'))

    inputnode = pe.Node(
        niu.IdentityInterface(fields=['magnitude', 'phase', 'bold_mask']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['denoised_magnitude', 'phase']),
        name='outputnode',
    )

    fit_phase = pe.Node(
        PhaseRegression(
            method=config.workflow.regression_method,
            TR=metadata['RepetitionTime'],
            skip_vols=skip_vols,
        ),
        name='fit_phase',
        mem_gb=mem_gb,
    )
    if config.workflow.noise_filter is not None:
        fit_phase.inputs.noise_filter = config.workflow.noise_filter

    workflow.connect([
        (inputnode, fit_phase, [
            ('magnitude', 'magnitude'),
            ('phase', 'phase'),
            ('bold_mask', 'mask'),
        ]),
        (fit_phase, outputnode, [
            ('denoised', 'denoised_magnitude'),
            ('noise', 'phase'),
        ]),
    ])  # fmt:skip

    return workflow
