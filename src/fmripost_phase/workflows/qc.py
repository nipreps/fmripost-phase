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
"""Workflow for the quality control of the phase data."""


def init_phase_qc_wf(*, echo_time, skip_vols, mem_gb, name='phase_qc_wf'):
    """Compute quality metrics of the phase of one echo, and draw them for the report.

    The metrics are described in :class:`~fmripost_phase.interfaces.qc.PhaseQC`. They are
    only meant for visual inspection: they are not used as confounds.

    Parameters
    ----------
    echo_time : :obj:`float`
        Echo time, in seconds.
    skip_vols : :obj:`int`
        Number of non-steady-state volumes, which are left out.
    mem_gb : :obj:`float`
        Size of the series, as 8-byte floats, in GB.

    Inputs
    ------
    magnitude, phase, phase_unwrapped
        The series of the echo in the BOLD reference space. The phase is in radians.
    bold_mask
        Brain mask in the BOLD reference space.
    boldref
        BOLD reference.
    confounds
        fMRIPrep's confounds, for the framewise displacement (optional).
    """
    from fmripost.workflows.runs import estimate_datasink_mem_gb
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_phase.interfaces.bids import DerivativesDataSink
    from fmripost_phase.interfaces.qc import PhaseQC, PhaseQCPlot
    from fmripost_phase.workflows.runs import clean_datasinks

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'magnitude',
                'phase',
                'phase_unwrapped',
                'bold_mask',
                'boldref',
                'confounds',
            ],
        ),
        name='inputnode',
    )
    phase_qc = pe.Node(
        PhaseQC(echo_time=echo_time, skip_vols=skip_vols),
        name='phase_qc',
        mem_gb=mem_gb * 3,
    )
    qc_plot = pe.Node(PhaseQCPlot(), name='qc_plot')
    workflow.connect([
        (inputnode, phase_qc, [
            ('magnitude', 'magnitude'),
            ('phase', 'phase'),
            ('phase_unwrapped', 'phase_unwrapped'),
            ('bold_mask', 'mask_file'),
        ]),
        (inputnode, qc_plot, [
            ('boldref', 'boldref'),
            ('bold_mask', 'mask_file'),
            ('confounds', 'confounds_file'),
        ]),
        (phase_qc, qc_plot, [
            ('magnitude_tsnr', 'magnitude_tsnr'),
            ('phase_tsnr', 'phase_tsnr'),
            ('phase_variance', 'phase_variance'),
            ('wrap_density', 'wrap_density'),
            ('unwrap_errors', 'unwrap_errors'),
            ('field_drift', 'field_drift'),
            ('volumes_file', 'volumes_file'),
        ]),
    ])  # fmt:skip

    for desc, field in (
        ('tsnr', 'tsnr_report'),
        ('unwrapping', 'unwrap_report'),
        ('fieldDrift', 'drift_report'),
        ('phaseOutliers', 'outliers_report'),
    ):
        ds_report = pe.Node(
            DerivativesDataSink(desc=desc, datatype='figures'),
            name=f'ds_report_{desc}',
            mem_gb=estimate_datasink_mem_gb(),
        )
        workflow.connect([(qc_plot, ds_report, [(field, 'in_file')])])

    return clean_datasinks(workflow)
