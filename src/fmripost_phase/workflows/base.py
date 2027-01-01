# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2023 The NiPreps Developers <nipreps@gmail.com>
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
"""
fMRIPost phase workflows
^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_fmripost_phase_wf
.. autofunction:: init_single_subject_wf
.. autofunction:: init_run_wf
.. autofunction:: collect_echo_inputs
.. autoclass:: EchoInputs
.. autofunction:: init_load_wf
.. autofunction:: init_thermal_denoise_wf
.. autofunction:: init_to_boldref_wf
.. autofunction:: init_unwrap_wf
.. autofunction:: init_postproc_wf
.. autofunction:: init_echo_postproc_wf
.. autofunction:: init_magnitude_stc_wf
.. autofunction:: init_boldref_warp_wf

"""

import sys
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any

import yaml
from fmripost.workflows.runs import estimate_datasink_mem_gb, output_shape
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from packaging.version import Version

from fmripost_phase import config
from fmripost_phase.utils.qsm import VEIN_BACKGROUND_SIGMA, VEIN_THRESHOLD
from fmripost_phase.utils.utils import _get_wf_name
from fmripost_phase.workflows.runs import bold_filters, clean_datasinks, get_nss

#: Descriptions of the methods of ``--regression-method``
REGRESSION_METHODS = {
    'ols': 'ordinary least squares',
    'odr': 'orthogonal distance regression',
}

__all__ = [
    'POSTPROC_FIELDS',
    'EchoInputs',
    'bold_filters',
    'clean_datasinks',
    'collect_bold_files',
    'collect_echo_inputs',
    'get_nss',
    'init_boldref_warp_wf',
    'init_echo_postproc_wf',
    'init_fmripost_phase_wf',
    'init_load_wf',
    'init_magnitude_stc_wf',
    'init_postproc_wf',
    'init_run_wf',
    'init_single_subject_wf',
    'init_thermal_denoise_wf',
    'init_to_boldref_wf',
    'init_unwrap_wf',
]


def init_fmripost_phase_wf():
    """Build *fMRIPost-Phase*'s pipeline.

    This workflow organizes the execution of fMRIPost-Phase,
    with a sub-workflow for each subject.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_phase.utils.docs import mock_config
            from fmripost_phase.workflows.base import init_fmripost_phase_wf

            with mock_config():
                wf = init_fmripost_phase_wf()

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    ver = Version(config.environment.version)

    fmripost_phase_wf = Workflow(name=f'fmripost_phase_{ver.major}_{ver.minor}_wf')
    fmripost_phase_wf.base_dir = config.execution.work_dir

    for subject_id in config.execution.participant_label:
        single_subject_wf = init_single_subject_wf(subject_id)

        single_subject_wf.config['execution']['crashdump_dir'] = str(
            config.execution.output_dir / f'sub-{subject_id}' / 'log' / config.execution.run_uuid
        )
        for node in single_subject_wf._get_all_nodes():
            node.config = deepcopy(single_subject_wf.config)

        fmripost_phase_wf.add_nodes([single_subject_wf])

        # Dump a copy of the config file into the log directory
        log_dir = (
            config.execution.output_dir / f'sub-{subject_id}' / 'log' / config.execution.run_uuid
        )
        log_dir.mkdir(exist_ok=True, parents=True)
        config.to_filename(log_dir / 'fmripost_phase.toml')

    return fmripost_phase_wf


def init_single_subject_wf(subject_id: str):
    """Organize the postprocessing pipeline for a single subject.

    It collects and reports information about the subject,
    and prepares sub-workflows to postprocess each BOLD series.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_phase.utils.docs import mock_config
            from fmripost_phase.workflows.base import init_single_subject_wf

            with mock_config():
                wf = init_single_subject_wf('01')

    Parameters
    ----------
    subject_id : :obj:`str`
        Subject label for this single-subject workflow.

    Notes
    -----
    1.  Load fMRIPost-Phase config file.
    2.  Collect the raw magnitude and phase BOLD data, which are required.
        ``bids_dir`` is a raw BIDS dataset and preprocessing derivatives
        are provided through ``--derivatives``.
    3.  Loop over runs. The echoes of a run go through a chain of stages, each of
        which processes every echo, on its own or together (:func:`init_run_wf`).
    4.  Collect each run's fMRIPrep derivatives.
    5.  Run phase processing steps.
    6.  Resample phase derivatives to the requested output spaces.

    """
    from fmripost.utils.collect import drop_echo
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.bids import BIDSInfo
    from niworkflows.interfaces.nilearn import NILEARN_VERSION

    from fmripost_phase.interfaces.bids import DerivativesDataSink
    from fmripost_phase.interfaces.reportlets import AboutSummary, SubjectSummary

    spaces = config.workflow.spaces

    workflow = Workflow(name=f'sub_{subject_id}_wf')
    workflow.__desc__ = f"""
Results included in this manuscript come from postprocessing
performed using *fMRIPost-Phase* {config.environment.version},
which is based on *Nipype* {config.environment.nipype_version}
(@nipype1; @nipype2; RRID:SCR_002502).

"""
    workflow.__postdesc__ = f"""

Many internal operations of *fMRIPost-Phase* use
*Nilearn* {NILEARN_VERSION} [@nilearn, RRID:SCR_001362].
For more details of the pipeline, see [the section corresponding
to workflows in *fMRIPost-Phase*'s documentation]\
(https://fmripost-phase.readthedocs.io/en/latest/workflows.html).


### Copyright Waiver

The above boilerplate text was automatically generated by fMRIPost-Phase
with the express intention that users should copy and paste this
text into their manuscripts *unchanged*.
It is released under the
[CC0](https://creativecommons.org/publicdomain/zero/1.0/) license.

### References

"""
    bold_files = collect_bold_files(subject_id)

    # Make sure we always go through these two checks
    if not bold_files:
        task_id = config.execution.task_id
        sessions = config.execution.session_label
        echo_idx = config.execution.echo_idx
        raise RuntimeError(
            f'No BOLD images found for participant {subject_id}, '
            f'session {", ".join(sessions) if sessions else "<all>"}, '
            f'task {task_id if task_id else "<all>"} and '
            f'echo {"<all>" if echo_idx is None else echo_idx}. '
            'All workflows require BOLD images. '
            f'Please check your BIDS filters: {config.execution.bids_filters}.'
        )

    config.loggers.workflow.info(
        f'Collected BOLD runs:\n{yaml.dump(bold_files, default_flow_style=False, indent=4)}',
    )

    bids_info = pe.Node(
        BIDSInfo(
            bids_dir=config.execution.bids_dir,
            bids_validate=False,
            in_file=bold_files[0],
        ),
        name='bids_info',
    )

    summary = pe.Node(
        SubjectSummary(
            bold=bold_files,
            std_spaces=spaces.get_spaces(nonstandard=False),
            nstd_spaces=spaces.get_spaces(standard=False),
        ),
        name='summary',
        run_without_submitting=True,
    )
    workflow.connect([(bids_info, summary, [('subject', 'subject_id')])])

    about = pe.Node(
        AboutSummary(version=config.environment.version, command=' '.join(sys.argv)),
        name='about',
        run_without_submitting=True,
    )

    ds_report_summary = pe.Node(
        DerivativesDataSink(
            source_file=drop_echo(bold_files[0]),
            base_directory=config.execution.output_dir,
            desc='summary',
            datatype='figures',
        ),
        name='ds_report_summary',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([(summary, ds_report_summary, [('out_report', 'in_file')])])

    ds_report_about = pe.Node(
        DerivativesDataSink(
            source_file=drop_echo(bold_files[0]),
            base_directory=config.execution.output_dir,
            desc='about',
            datatype='figures',
        ),
        name='ds_report_about',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([(about, ds_report_about, [('out_report', 'in_file')])])

    # One workflow per run, with every selected echo of it
    runs = []
    for bold_file in bold_files:
        echoes = _run_echoes_selected(bold_file, bold_files)
        if echoes not in runs:
            runs.append(echoes)

    for echoes in runs:
        run_wf = init_run_wf(echoes)
        workflow.add_nodes([run_wf])

    return clean_datasinks(workflow)


def collect_bold_files(subject_id: str) -> list[str]:
    """List the raw magnitude BOLD series of a subject to postprocess.

    There is one run per raw magnitude series (``part-mag``), restricted by
    :func:`~fmripost_phase.workflows.runs.bold_filters`.
    Each echo of a multi-echo run is postprocessed on its own.

    Raises
    ------
    ValueError
        Without ``--derivatives``: fMRIPost-Phase processes the raw data, so ``bids_dir``
        must be the raw dataset, and fMRIPrep's outputs must be given as derivatives.
    """
    if not config.execution.derivatives:
        raise ValueError(
            'fMRIPost-Phase processes the raw magnitude and phase data: give the raw BIDS '
            "dataset as bids_dir, and fMRIPrep's outputs with --derivatives."
        )

    config.loggers.workflow.info('Raw+derivatives workflow mode enabled')
    bold_files = config.execution.layout.get(
        return_type='file',
        **{
            **bold_filters(subject_id),
            'datatype': 'func',
            'part': 'mag',
            'suffix': 'bold',
            'extension': ['.nii.gz', '.nii'],
        },
    )
    return sorted(bold_files)


def init_run_wf(bold_files):
    """Set up the workflow of one run, as a chain of stages over its echoes.

    ``bold_files`` are the raw magnitude series (``part-mag``) of the run's echoes that
    are postprocessed, first echo first (see :func:`_run_echoes_selected`); a
    single-echo run has one. The phase series of each echo is found in the raw dataset,
    and the run's fMRIPrep derivatives with *nipost* (:func:`collect_echo_inputs`).

    The stages hand lists of files, one per echo in the order of ``bold_files``, from one
    to the next, so whether a stage processes each echo on its own or every echo
    together is decided inside it:

    1. :func:`init_load_wf`: the raw magnitude, and the phase in radians.
    2. :func:`init_thermal_denoise_wf`: thermal noise removal.
    3. :func:`init_to_boldref_wf`: the magnitude and phase in the BOLD reference space,
       resampled through their real and imaginary parts.
    4. :func:`init_unwrap_wf`: phase unwrapping, in space, across echoes and over time.
    5. :func:`init_postproc_wf`: the confounds, phase regression, and derivatives of
       each echo.

    Nipype does not let workflows exchange data both ways, so a step that needs every
    echo cannot sit inside a workflow of one echo: the stages run one after the other
    instead, and each one sees every echo.
    """
    from fmripost.utils.collect import drop_echo
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    _check_unsupported_options()

    echoes = [collect_echo_inputs(path) for path in bold_files]

    workflow = Workflow(name=_get_wf_name(drop_echo(echoes[0].bold_file), 'run'))
    workflow.__desc__ = ''

    load_wf = init_load_wf(echoes)
    denoise_wf = init_thermal_denoise_wf(
        echoes,
        method=config.workflow.thermal_denoise_method,
    )
    to_boldref_wf = init_to_boldref_wf(echoes)
    unwrap_wf = init_unwrap_wf(echoes)
    postproc_wf = init_postproc_wf(echoes)
    # The run is described by the postprocessing workflow of its first echo
    for stage_wf in (load_wf, denoise_wf, to_boldref_wf, unwrap_wf):
        _clear_descriptions(stage_wf)

    workflow.connect([
        (load_wf, denoise_wf, [
            ('outputnode.magnitude', 'inputnode.magnitude'),
            ('outputnode.phase', 'inputnode.phase'),
        ]),
        (denoise_wf, to_boldref_wf, [
            ('outputnode.magnitude', 'inputnode.magnitude'),
            ('outputnode.phase', 'inputnode.phase'),
        ]),
        (to_boldref_wf, unwrap_wf, [
            ('outputnode.magnitude_boldref', 'inputnode.magnitude_boldref'),
            ('outputnode.phase_boldref', 'inputnode.phase_boldref'),
        ]),
        (denoise_wf, postproc_wf, [
            ('outputnode.magnitude', 'inputnode.magnitude'),
            ('outputnode.phase', 'inputnode.phase'),
        ]),
        (to_boldref_wf, postproc_wf, [
            ('outputnode.real', 'inputnode.real'),
            ('outputnode.imaginary', 'inputnode.imaginary'),
            ('outputnode.magnitude_boldref', 'inputnode.magnitude_boldref'),
            ('outputnode.phase_boldref', 'inputnode.phase_boldref'),
        ]),
        (unwrap_wf, postproc_wf, [('outputnode.phase_unwrapped', 'inputnode.phase_unwrapped')]),
    ])  # fmt:skip

    return workflow


@dataclass
class EchoInputs:
    """The inputs of one echo of a run, and how it is processed.

    Built by :func:`collect_echo_inputs`, and shared by the stages of
    :func:`init_run_wf`.
    """

    #: The raw magnitude series (``part-mag``)
    bold_file: str
    #: Its metadata
    metadata: dict
    #: The raw phase series of the same echo
    phase_file: str
    #: fMRIPrep's derivatives datasets
    datasets: list
    #: The run's fMRIPrep derivatives, from *nipost*
    run_inputs: Any
    #: How the run is resampled to the processing and output spaces
    plan: Any
    #: How fMRIPrep slice-timing corrected the run, and modulated its fieldmap correction
    generation: Any
    #: The number of non-steady-state volumes
    skip_vols: int
    #: Memory estimates, from *fMRIPost*'s ``estimate_bold_mem_usage``
    mem_gb: dict
    #: The shape of the raw series
    bold_shape: tuple
    _target_grids: dict = dataclass_field(default_factory=dict, repr=False)

    def target_grid(self, space_plan):
        """The grid of one space, computed once."""
        from fmripost.workflows.resampling import get_target_grid

        if space_plan.key not in self._target_grids:
            self._target_grids[space_plan.key] = get_target_grid(space_plan, self.run_inputs)

        return self._target_grids[space_plan.key]

    def resample_wf(self, name, space_plan, *, jacobian):
        """Resample a series of the echo's native space into one space, in one step.

        The series goes through fMRIPrep's head-motion transforms, its fieldmap (if it
        applied one to the run), and the transforms to ``space_plan``.
        ``jacobian`` modulates the fieldmap correction by the Jacobian of the distortion,
        which only intensities (or real and imaginary parts) may be.
        Inputs ``inputnode.bold_minimal``, outputs ``outputnode.bold``.
        """
        from fmripost.interfaces.nipost import estimate_resample_mem_gb
        from fmripost.workflows.resampling import init_bold_resample_wf

        from fmripost_phase.workflows.runs import target_shape

        target = self.target_grid(space_plan)
        resample_wf = init_bold_resample_wf(
            metadata=self.metadata,
            run_inputs=self.run_inputs,
            plan=space_plan,
            target=target,
            jacobian=jacobian,
            fallback_trt=self.generation.fallback_trt,
            omp_nthreads=config.nipype.omp_nthreads,
            mem_gb=estimate_resample_mem_gb(
                self.bold_shape,
                target_shape(target, self.run_inputs.boldrefs['run']),
                fieldmap=bool(self.run_inputs.fmap_id),
                jacobian=jacobian,
                dynamic_fmap=self.run_inputs.dynamic_fmap,
            ),
            name=name,
        )
        # The run's boilerplate describes the resampling once
        resample_wf.__desc__ = ''
        return resample_wf


def collect_echo_inputs(bold_file):
    """Collect the inputs of one echo of a run, and plan its processing.

    ``bold_file`` is a raw magnitude series (``part-mag``). Its phase series is found in
    the raw dataset, and the run's fMRIPrep derivatives (head-motion and coregistration
    transforms, BOLD references and brain mask, fieldmap, confounds, and
    anatomical-to-template transforms) are collected with *nipost*
    (:func:`~fmripost.utils.collect.collect_run`). How fMRIPrep slice-timing
    corrected the run, and whether it modulated its fieldmap correction by the Jacobian,
    are resolved from fMRIPrep's records
    (:func:`~fmripost_phase.workflows.runs.resolve_generation`).

    Returns
    -------
    :class:`EchoInputs`
    """
    import nibabel as nb
    from fmripost.utils.collect import collect_run
    from fmripost.utils.misc import estimate_bold_mem_usage
    from fmripost.utils.planning import get_output_spaces, plan_run

    from fmripost_phase.utils.bids import collect_raw_phase
    from fmripost_phase.utils.processing import PROCESSING_SPACE, REQUIRED_REFERENCES
    from fmripost_phase.workflows.runs import fmriprep_dirs, log_run_inputs, resolve_generation

    bold_file = str(bold_file)
    output_spaces = get_output_spaces(config.workflow.spaces, allow_surfaces=True)
    cifti_density = config.workflow.cifti_output or None
    metadata = config.execution.layout.get_metadata(bold_file)
    mem_gb = estimate_bold_mem_usage(bold_file)[1]

    # The raw phase of the same echo, and the run's fMRIPrep derivatives
    phase_file = collect_raw_phase(config.execution.layout, bold_file)
    datasets = fmriprep_dirs()
    run_inputs = collect_run(
        bold_file,
        fmriprep_dirs=datasets,
        processing_space=PROCESSING_SPACE,
        required_references=REQUIRED_REFERENCES,
        references=output_spaces,
        cifti_density=cifti_density,
        filters=config.execution.bids_filters,
        echo_idx=config.execution.echo_idx,
        # FreeSurfer's segmentation, for the EPI-QSM reportlet
        anat_extra=True,
    )
    log_run_inputs(run_inputs)

    # Every space is generated from the raw data, so its derivatives are checked here:
    # the head-motion transforms, the BOLD reference and brain mask, the fieldmap that
    # fMRIPrep applied, and the transforms to each output space.
    # Each echo is resampled on its own, with fMRIPrep's head-motion transforms, so the
    # echoes of a multi-echo run are never combined.
    plan = plan_run(
        run_inputs,
        output_spaces,
        processing_space=PROCESSING_SPACE,
        required_references=REQUIRED_REFERENCES,
        has_raw_bold=True,
        combine_echoes=False,
        force_resample=True,
        ignore_goodvoxels='goodvoxels' in (config.workflow.ignore or ()),
        cifti_density=cifti_density,
    )

    if config.workflow.dummy_scans is not None:
        skip_vols = config.workflow.dummy_scans
    elif run_inputs.confounds:
        skip_vols = get_nss(run_inputs.confounds)
    else:
        raise ValueError(
            f'fMRIPrep wrote no confounds for {bold_file}, so the number of '
            'non-steady-state volumes cannot be detected. Set --dummy-scans.'
        )

    generation = resolve_generation(
        bold_file=bold_file,
        metadata=metadata,
        run_inputs=run_inputs,
        fmriprep_dirs=datasets,
    )

    return EchoInputs(
        bold_file=bold_file,
        metadata=metadata,
        phase_file=str(phase_file),
        datasets=datasets,
        run_inputs=run_inputs,
        plan=plan,
        generation=generation,
        skip_vols=skip_vols,
        mem_gb=mem_gb,
        bold_shape=nb.load(bold_file).shape,
    )


def _split_echoes(workflow, inputnode, fields, n_echoes):
    """Split each list field of ``inputnode`` into one output per echo (``out1``...)."""
    splits = {}
    for fname in fields:
        split = pe.Node(
            niu.Split(splits=[1] * n_echoes, squeeze=True),
            name=f'split_{fname}',
            run_without_submitting=True,
        )
        workflow.connect([(inputnode, split, [(fname, 'inlist')])])
        splits[fname] = split

    return splits


def _merge_echoes(workflow, outputnode, fields, n_echoes):
    """Gather one input per echo (``in1``...) into each list field of ``outputnode``."""
    merges = {}
    for fname in fields:
        merge = pe.Node(
            niu.Merge(n_echoes),
            name=f'merge_{fname}',
            run_without_submitting=True,
        )
        workflow.connect([(merge, outputnode, [('out', fname)])])
        merges[fname] = merge

    return merges


def init_load_wf(echoes, name='load_wf'):
    """Load the raw magnitude and phase of each echo of a run.

    ``echoes`` are the run's :class:`EchoInputs`.

    Outputs (``outputnode``, one file per echo): ``magnitude``, validated, and ``phase``,
    in radians (-pi to pi). The phase of every echo is converted with one scale, decided
    from the units of all the echoes (:class:`~fmripost_phase.interfaces.complex.PhaseToRadians`),
    so the phase differences between echoes hold for the joint unwrapping.
    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.header import ValidateImage

    from fmripost_phase.interfaces.complex import PhaseToRadians

    fields = ['magnitude', 'phase']
    workflow = Workflow(name=name)
    outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')
    merges = _merge_echoes(workflow, outputnode, ['magnitude'], len(echoes))
    for i_echo, echo in enumerate(echoes, start=1):
        validate_bold = pe.Node(
            ValidateImage(in_file=echo.bold_file),
            name=f'validate_bold_echo{i_echo}',
        )
        workflow.connect([
            (validate_bold, merges['magnitude'], [('out_file', f'in{i_echo}')]),
        ])  # fmt:skip

    phase_to_radians = pe.Node(
        PhaseToRadians(in_files=[echo.phase_file for echo in echoes]),
        name='phase_to_radians',
        mem_gb=max(echo.mem_gb['filesize'] for echo in echoes) * 3,
    )
    workflow.connect([(phase_to_radians, outputnode, [('out_files', 'phase')])])

    return workflow


def init_thermal_denoise_wf(echoes, method=None, name='thermal_denoise_wf'):
    """Remove thermal noise from the magnitude and phase of the echoes of a run.

    ``echoes`` are the run's :class:`EchoInputs`. With ``method`` ``'svht'``, the real and
    imaginary parts of each echo are denoised on their own
    (:func:`~fmripost_phase.workflows.denoising.init_svht_wf`); without a method, the
    data pass through. A method that denoises the echoes together would take them all
    here.

    Inputs (``inputnode``) and outputs (``outputnode``), one file per echo:
    ``magnitude`` and ``phase`` (in radians).
    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_phase.workflows.denoising import init_svht_wf

    fields = ['magnitude', 'phase']
    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=fields), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')
    if method != 'svht':
        workflow.connect([(inputnode, outputnode, [(fname, fname) for fname in fields])])
        return workflow

    splits = _split_echoes(workflow, inputnode, fields, len(echoes))
    merges = _merge_echoes(workflow, outputnode, fields, len(echoes))
    for i_echo, echo in enumerate(echoes, start=1):
        # Remove thermal noise from the real and imaginary parts with svht_denoise
        svht_wf = init_svht_wf(
            mem_gb=echo.mem_gb['largemem'],
            name=f'svht_echo{i_echo}_wf',
        )
        # Name the echo's noise report after its own BOLD file
        clean_datasinks(svht_wf, source_file=echo.bold_file)
        for fname in fields:
            workflow.connect([
                (splits[fname], svht_wf, [(f'out{i_echo}', f'inputnode.{fname}')]),
                (svht_wf, merges[fname], [(f'outputnode.{fname}', f'in{i_echo}')]),
            ])  # fmt:skip

    return workflow


def init_to_boldref_wf(echoes, name='to_boldref_wf'):
    """Resample the magnitude and phase of each echo to the BOLD reference space.

    ``echoes`` are the run's :class:`EchoInputs`. The phase wraps, so interpolating it
    directly would blend values across 2*pi jumps. Instead, the magnitude and the
    wrapped phase are converted to real and imaginary parts, which vary smoothly in
    space, these are resampled into the run's BOLD reference space (the processing
    space, :data:`~fmripost_phase.utils.processing.PROCESSING_SPACE`) in one step with
    *nipost*, and the result is converted back to magnitude and phase.
    Both parts go through the same transforms (head motion and fMRIPrep's fieldmap,
    without slice-timing correction), so the magnitude and phase stay aligned with each
    other, and HighCor can correlate them voxel by voxel. Jacobian modulation scales
    both parts alike, so it modulates the magnitude and leaves the phase unchanged.

    Inputs (``inputnode``), one file per echo: ``magnitude`` and ``phase`` (in radians).

    Outputs (``outputnode``), one file per echo: ``real`` and ``imaginary``, in the native
    space, and ``magnitude_boldref`` and ``phase_boldref``.
    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_phase.interfaces.complex import CartesianToPolar, PolarToCartesian

    in_fields = ['magnitude', 'phase']
    out_fields = ['real', 'imaginary', 'magnitude_boldref', 'phase_boldref']
    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=in_fields), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=out_fields), name='outputnode')
    splits = _split_echoes(workflow, inputnode, in_fields, len(echoes))
    merges = _merge_echoes(workflow, outputnode, out_fields, len(echoes))
    for i_echo, echo in enumerate(echoes, start=1):
        processing = echo.plan.processing
        jacobian = echo.generation.jacobian
        to_cartesian = pe.Node(
            PolarToCartesian(),
            name=f'to_cartesian_echo{i_echo}',
            mem_gb=echo.mem_gb['filesize'] * 4,
        )
        real_boldref_wf = echo.resample_wf(
            f'real_boldref_echo{i_echo}_wf',
            processing,
            jacobian=jacobian,
        )
        imaginary_boldref_wf = echo.resample_wf(
            f'imaginary_boldref_echo{i_echo}_wf',
            processing,
            jacobian=jacobian,
        )
        to_polar = pe.Node(
            CartesianToPolar(),
            name=f'to_polar_echo{i_echo}',
            mem_gb=echo.mem_gb['filesize'] * 4,
        )
        workflow.connect([
            (splits['magnitude'], to_cartesian, [(f'out{i_echo}', 'magnitude')]),
            (splits['phase'], to_cartesian, [(f'out{i_echo}', 'phase')]),
            (to_cartesian, real_boldref_wf, [('real', 'inputnode.bold_minimal')]),
            (to_cartesian, imaginary_boldref_wf, [('imaginary', 'inputnode.bold_minimal')]),
            (real_boldref_wf, to_polar, [('outputnode.bold', 'real')]),
            (imaginary_boldref_wf, to_polar, [('outputnode.bold', 'imaginary')]),
            (to_cartesian, merges['real'], [('real', f'in{i_echo}')]),
            (to_cartesian, merges['imaginary'], [('imaginary', f'in{i_echo}')]),
            (to_polar, merges['magnitude_boldref'], [('magnitude', f'in{i_echo}')]),
            (to_polar, merges['phase_boldref'], [('phase', f'in{i_echo}')]),
        ])  # fmt:skip

    return workflow


def init_unwrap_wf(echoes, name='unwrap_wf'):
    """Unwrap the phase of a run in the BOLD reference space, in space and over time.

    ``echoes`` are the run's :class:`EchoInputs`. In the BOLD reference space, head
    motion is corrected, so each voxel is the same tissue over time. Following
    *warpkit*:

    * With several echoes, the echoes are unwrapped jointly with *warpkit*
      (``wk-unwrap-phase``), volume by volume: the phase offset of each voxel is
      removed (MCPC-3D-S), the echoes are unwrapped together with ROMEO, and the 2*pi
      offset of each later echo is corrected against a magnitude-weighted linear fit of
      the phase over echo time. Each volume is then made consistent with the volumes
      it correlates with, voxel by voxel. The changes over time of the phase offset are
      then added back, so that only a static offset is removed
      (:class:`~fmripost_phase.interfaces.unwrap.StaticPhaseOffset`). *warpkit* leaves
      errors over time, mostly from the phase offset of single volumes, so the echoes are
      finally unwrapped over time, each with the changes that the shorter ones predict
      (:class:`~fmripost_phase.interfaces.unwrap.UnwrapOverTime`).
    * With one echo, each volume is unwrapped in space with ROMEO, and the series is
      made consistent over time in the same way
      (:class:`~fmripost_phase.interfaces.unwrap.TemporalUnwrap`).

    Inputs (``inputnode``), one file per echo: ``magnitude_boldref`` and
    ``phase_boldref`` (in radians).

    Outputs (``outputnode``), one file per echo: ``phase_unwrapped``.

    Raises
    ------
    ValueError
        With several echoes, if the metadata of one lack its EchoTime.
    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_phase.interfaces.misc import DictToJSON
    from fmripost_phase.interfaces.unwrap import (
        StaticPhaseOffset,
        TemporalUnwrap,
        UnwrapOverTime,
    )
    from fmripost_phase.interfaces.warpkit import ROMEOUnwrap, WarpkitUnwrap

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['magnitude_boldref', 'phase_boldref']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['phase_unwrapped']),
        name='outputnode',
    )

    filesize = echoes[0].mem_gb['filesize']
    n_echoes = len(echoes)
    if n_echoes > 1:
        missing = [echo.bold_file for echo in echoes if not echo.metadata.get('EchoTime')]
        if missing:
            raise ValueError(
                'Unwrapping the phase of several echoes jointly needs the EchoTime of every '
                f'echo, which the metadata of {", ".join(missing)} lack.'
            )

        omp_nthreads = config.nipype.omp_nthreads
        metadata_to_jsons = pe.Node(
            DictToJSON(in_dicts=[echo.metadata for echo in echoes]),
            name='metadata_to_jsons',
            run_without_submitting=True,
        )
        # Volume by volume: MCPC-3D-S, then ROMEO jointly over the echoes, then the
        # temporal consistency of each volume with the volumes it correlates with.
        # warpkit holds every echo's phase and magnitude, and the unwrapped phase.
        # The phase is in radians (CartesianToPolar), so warpkit must not rescale its
        # range, which is less than 2*pi if, for example, the data were masked.
        unwrap = pe.Node(
            WarpkitUnwrap(
                noise_frames=0,
                debug=False,
                phase_in_radians=True,
                n_cpus=omp_nthreads,
            ),
            name='unwrap_phase_boldref',
            n_procs=omp_nthreads,
            mem_gb=filesize * n_echoes * 4,
        )
        # warpkit estimates the phase offset in every volume, from two noisy echoes, so
        # removing it adds noise to every echo: only its mean over time is left out
        static_offset = pe.Node(
            StaticPhaseOffset(echo_times=[echo.metadata['EchoTime'] for echo in echoes]),
            name='static_offset_boldref',
            mem_gb=filesize * 4,
        )
        # An error of 2*pi in the difference between the first two echoes, from which
        # warpkit estimates the phase offset, changes the slope over echo time, so the later
        # echoes jump by multiples of 2*pi once the first is continuous over time
        over_time = pe.Node(
            UnwrapOverTime(echo_times=[echo.metadata['EchoTime'] for echo in echoes]),
            name='unwrap_time_boldref',
            mem_gb=filesize * 4,
        )
        workflow.connect([
            (inputnode, unwrap, [
                ('phase_boldref', 'phase'),
                ('magnitude_boldref', 'magnitude'),
            ]),
            (metadata_to_jsons, unwrap, [('json_files', 'metadata')]),
            (inputnode, static_offset, [('phase_boldref', 'phase')]),
            (unwrap, static_offset, [
                ('unwrapped', 'unwrapped'),
                ('masks', 'mask_file'),
            ]),
            (inputnode, over_time, [('magnitude_boldref', 'magnitude')]),
            (unwrap, over_time, [('masks', 'mask_file')]),
            (static_offset, over_time, [('out_files', 'phase')]),
            (over_time, outputnode, [('out_files', 'phase_unwrapped')]),
        ])  # fmt:skip
        return workflow

    select_phase = pe.Node(
        niu.Select(index=0),
        name='select_phase',
        run_without_submitting=True,
    )
    select_magnitude = pe.Node(
        niu.Select(index=0),
        name='select_magnitude',
        run_without_submitting=True,
    )
    # ROMEO uses data in radians (-pi to pi), and unwraps each volume in space
    unwrap = pe.Node(
        ROMEOUnwrap(
            no_scale=True,
            echo_times=echoes[0].metadata['EchoTime'] * 1000,
            mask='nomask',
        ),
        name='unwrap_phase_boldref',
    )
    # Then over time, voxel by voxel, against the volumes each volume correlates with
    temporal_unwrap = pe.Node(
        TemporalUnwrap(mask_file=echoes[0].run_inputs.bold_mask),
        name='temporal_unwrap_boldref',
        mem_gb=filesize * 4,
    )
    listify_unwrapped = pe.Node(
        niu.Merge(1),
        name='listify_unwrapped',
        run_without_submitting=True,
    )
    workflow.connect([
        (inputnode, select_phase, [('phase_boldref', 'inlist')]),
        (inputnode, select_magnitude, [('magnitude_boldref', 'inlist')]),
        (select_phase, unwrap, [('out', 'phase')]),
        (select_magnitude, unwrap, [('out', 'magnitude')]),
        (unwrap, temporal_unwrap, [('unwrapped', 'in_file')]),
        (temporal_unwrap, listify_unwrapped, [('out_file', 'in1')]),
        (listify_unwrapped, outputnode, [('out', 'phase_unwrapped')]),
    ])  # fmt:skip
    return workflow


#: The inputs of the postprocessing of each echo, from the earlier stages
POSTPROC_FIELDS = [
    # native space, denoised
    'magnitude',
    'phase',
    'real',
    'imaginary',
    # BOLD reference space
    'magnitude_boldref',
    'phase_boldref',
    'phase_unwrapped',
]


def init_postproc_wf(echoes, name='postproc_wf'):
    """Postprocess each echo of a run, from its prepared and unwrapped data.

    ``echoes`` are the run's :class:`EchoInputs`. Each echo is postprocessed on its own
    (:func:`init_echo_postproc_wf`); the first one describes the run, and reconstructs
    its susceptibility maps, which combine every echo of the run.

    Inputs (``inputnode``), one file per echo: ``magnitude``, ``phase``, ``real`` and
    ``imaginary``, denoised, in the native space; ``magnitude_boldref`` and
    ``phase_boldref``; and ``phase_unwrapped``, in the BOLD reference space.
    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    workflow = Workflow(name=name)
    workflow.__desc__ = ''
    inputnode = pe.Node(niu.IdentityInterface(fields=POSTPROC_FIELDS), name='inputnode')
    splits = _split_echoes(workflow, inputnode, POSTPROC_FIELDS, len(echoes))
    for i_echo, echo in enumerate(echoes):
        echo_wf = init_echo_postproc_wf(echo, n_echoes=len(echoes), first=i_echo == 0)
        workflow.connect([
            (splits[fname], echo_wf, [(f'out{i_echo + 1}', f'inputnode.{fname}')])
            for fname in POSTPROC_FIELDS
        ])  # fmt:skip

    return workflow


def init_echo_postproc_wf(echo, *, n_echoes=1, first=True):
    """Postprocess one echo of a run: confounds, phase regression, and derivatives.

    ``echo`` is the echo's :class:`EchoInputs`, and ``n_echoes`` the number of echoes
    of the run that are postprocessed. The ``first`` echo of the run describes it, and
    reconstructs the susceptibility maps (``--fqsm``, ``--epi-qsm``, ``--vein-mask``), which
    combine every echo of the run, from their raw data.

    The inputs (``inputnode``, see :data:`POSTPROC_FIELDS`) come from the earlier stages
    of :func:`init_run_wf`: the denoised magnitude and phase and their real and
    imaginary parts in the native space, and the magnitude, the phase and the unwrapped
    phase in the BOLD reference space.

    Phase derivatives computed in the run's native space (LayNii's jolt, jump and
    Laplacian) are resampled from there into each output space in one step. Those
    computed in the BOLD reference space (phase regression) are resampled from there,
    with fMRIPrep's coregistration and normalization transforms.
    """
    from fmripost.interfaces.nipost import estimate_resample_mem_gb
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms as ApplyTransforms

    from fmripost_phase.interfaces.bids import DerivativesDataSink
    from fmripost_phase.interfaces.complex import (
        CartesianToPolar,
        DeltaPhase,
        estimate_complex_mem_gb,
    )
    from fmripost_phase.interfaces.laynii import LayNiiPhaseJolt, LayNiiPhaseLaplacian
    from fmripost_phase.interfaces.plotting import EPIQSMPlot
    from fmripost_phase.interfaces.qsm import MaskToRaw, QSMSeries, QSMTemporalMean, VeinMask
    from fmripost_phase.utils.bids import CARPET_TEMPLATE, bids_uri, collect_std2anat
    from fmripost_phase.workflows.confounds import init_bold_confs_wf, init_carpetplot_wf
    from fmripost_phase.workflows.qc import init_phase_qc_wf
    from fmripost_phase.workflows.regression import init_phase_regression_wf
    from fmripost_phase.workflows.runs import space_slug, target_shape, warn_or_raise

    omp_nthreads = config.nipype.omp_nthreads
    bold_file = echo.bold_file
    bold_metadata = echo.metadata
    phase_file = echo.phase_file
    datasets = echo.datasets
    run_inputs = echo.run_inputs
    plan = echo.plan
    processing = plan.processing
    generation = echo.generation
    stc = generation.stc
    skip_vols = echo.skip_vols
    mem_gb = echo.mem_gb
    bold_shape = echo.bold_shape
    _target_grid = echo.target_grid
    _init_resample_wf = echo.resample_wf

    workflow = Workflow(name=_get_wf_name(bold_file, 'postproc'))
    workflow.__desc__ = ''

    # Susceptibility maps combine the echoes of a run, so they are reconstructed once,
    # in the workflow of the run's first echo, from every echo's raw data. Those of an
    # echo processed on its own (--echo-idx) come from it only, and are named with it.
    combined = config.execution.echo_idx is None
    finds_veins = bool(first and config.workflow.vein_mask)
    if finds_veins and not any(not space_plan.internal for space_plan in _volume_plans(plan)):
        warn_or_raise(
            f'--vein-mask was requested, but no vein mask of {Path(bold_file).name} will be '
            'written: it is only written in volume spaces, and no output space is one.'
        )
        finds_veins = False

    # The vein mask is found in the EPI-QSM map, which is only written with --epi-qsm
    averages_qsm = bool(first and config.workflow.epi_qsm) or finds_veins
    builds_qsm = (first and config.workflow.fqsm) or averages_qsm
    qsm = _qsm_inputs(bold_file, bold_metadata) if builds_qsm else None

    # fMRIPrep's derivatives, and the outputs of the earlier stages of the run
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['confounds', 'bold_mask', 'boldref', *POSTPROC_FIELDS]),
        name='inputnode',
    )
    inputnode.inputs.confounds = run_inputs.confounds
    inputnode.inputs.bold_mask = run_inputs.bold_mask
    inputnode.inputs.boldref = run_inputs.boldrefs['run']

    # Slice-timing correct the magnitude (after thermal denoising) as fMRIPrep corrected
    # the run, or as --force/--ignore slicetiming set
    stc_buffer = pe.Node(
        niu.IdentityInterface(fields=['bold_file']),
        name='stc_buffer',
    )
    if stc.apply:
        mag_stc_wf = init_magnitude_stc_wf(
            metadata=bold_metadata,
            stc=stc,
            skip_vols=generation.stc_skip_vols,
            name='mag_stc_wf',
        )
        workflow.connect([
            (inputnode, mag_stc_wf, [('magnitude', 'inputnode.bold_file')]),
            (mag_stc_wf, stc_buffer, [('outputnode.stc_file', 'bold_file')]),
        ])  # fmt:skip
    else:
        workflow.connect([(inputnode, stc_buffer, [('magnitude', 'bold_file')])])

    # The non-steady-state volumes are kept, as in fMRIPrep's outputs,
    # so the series match the head-motion transforms and the confounds,
    # and the number of non-steady-state volumes is passed to the steps that skip them.

    def _init_delta_phase(suffix, phase_from, node_mem_gb):
        """Compute the phase change relative to the middle volume, by complex division.

        ``phase_from`` is the (node, field) pair of the wrapped phase of the series.
        """
        delta_phase = pe.Node(
            DeltaPhase(skip_vols=skip_vols),
            name=f'delta_phase_{suffix}',
            mem_gb=node_mem_gb,
        )
        workflow.connect([(phase_from[0], delta_phase, [(phase_from[1], 'phase')])])
        return delta_phase

    if config.workflow.delta_phase:
        delta_phase_boldref = _init_delta_phase(
            'boldref',
            (inputnode, 'phase_boldref'),
            estimate_complex_mem_gb(bold_shape),
        )

    def _init_delta_phase_space(space_plan):
        """Compute the phase change in one output space.

        The phase change is wrapped, so it is not interpolated: the real and imaginary
        parts are resampled from the run's original grid to the space, in one step,
        and the phase change is computed there.
        """
        slug = space_slug(space_plan)
        # Both steps hold the series on the grid of the space
        polar_mem_gb = estimate_complex_mem_gb(
            (
                *target_shape(_target_grid(space_plan), run_inputs.boldrefs['run'])[:3],
                bold_shape[3],
            ),
        )
        real_space_wf = _init_resample_wf(
            f'real_{slug}_wf',
            space_plan,
            jacobian=generation.jacobian,
        )
        imaginary_space_wf = _init_resample_wf(
            f'imaginary_{slug}_wf',
            space_plan,
            jacobian=generation.jacobian,
        )
        to_polar_space = pe.Node(
            CartesianToPolar(),
            name=f'to_polar_{slug}',
            mem_gb=polar_mem_gb,
        )
        workflow.connect([
            (inputnode, real_space_wf, [('real', 'inputnode.bold_minimal')]),
            (inputnode, imaginary_space_wf, [('imaginary', 'inputnode.bold_minimal')]),
            (real_space_wf, to_polar_space, [('outputnode.bold', 'real')]),
            (imaginary_space_wf, to_polar_space, [('outputnode.bold', 'imaginary')]),
        ])  # fmt:skip
        return _init_delta_phase(slug, (to_polar_space, 'phase'), polar_mem_gb)

    if config.workflow.regression_method:
        # Resample the slice-timing corrected magnitude to the BOLD reference space
        mag_boldref_wf = _init_resample_wf(
            'mag_boldref_wf',
            processing,
            jacobian=generation.jacobian,
        )
        workflow.connect([
            (stc_buffer, mag_boldref_wf, [('bold_file', 'inputnode.bold_minimal')]),
        ])  # fmt:skip

        # Now denoise the BOLD data using phase regression
        phase_regression_wf = init_phase_regression_wf(
            name_source=bold_file,
            metadata=bold_metadata,
            skip_vols=skip_vols,
            # Measured peak: 2.6 times the file size, on a 96 x 96 x 64 x 300 series
            mem_gb=mem_gb['filesize'] * 3,
        )
        workflow.connect([
            (inputnode, phase_regression_wf, [('bold_mask', 'inputnode.bold_mask')]),
            (inputnode, phase_regression_wf, [('phase_unwrapped', 'inputnode.phase')]),
            (mag_boldref_wf, phase_regression_wf, [('outputnode.bold', 'inputnode.magnitude')]),
        ])  # fmt:skip

    # Calculate phase jolt, jump, and/or laplacian files.
    # LayNii holds several copies of the series: on a 363-volume run,
    # LN2_PHASE_JOLT -phase_jump peaked at 4.7 times the 'filesize' estimate.
    laynii_mem_gb = mem_gb['filesize'] * 5
    if config.workflow.jolt:
        # Calculate phase jolt
        calc_jolt = pe.Node(
            LayNiiPhaseJolt(phase_jump=False),
            name='calc_jolt',
            mem_gb=laynii_mem_gb,
        )
        workflow.connect([(inputnode, calc_jolt, [('phase', 'in_file')])])

    if config.workflow.jump:
        # Calculate phase jump
        calc_jump = pe.Node(
            LayNiiPhaseJolt(phase_jump=True),
            name='calc_jump',
            mem_gb=laynii_mem_gb,
        )
        workflow.connect([(inputnode, calc_jump, [('phase', 'in_file')])])

    if config.workflow.laplacian:
        # Run Laplacian
        calc_laplacian = pe.Node(
            LayNiiPhaseLaplacian(),
            name='calc_laplacian',
            mem_gb=laynii_mem_gb,
        )
        workflow.connect([(inputnode, calc_laplacian, [('phase', 'in_file')])])

    if qsm:
        if run_inputs.dynamic_fmap:
            raise ValueError(
                f'Susceptibility maps (--fqsm, --epi-qsm, --vein-mask) of {Path(bold_file).name} '
                f'are not supported: fMRIPrep corrected it with dynamic fieldmap '
                f'{run_inputs.fmap_id} (MEDIC).'
            )

        # fMRIPrep's brain mask, brought onto the raw grid (with its distortions, if
        # fMRIPrep corrected them with a fieldmap) and eroded by one voxel
        qsm_mask = pe.Node(
            MaskToRaw(
                mask_file=run_inputs.bold_mask,
                bold_file=qsm['magnitude'][0],
                metadata=bold_metadata,
                fallback_trt=generation.fallback_trt,
            ),
            name='qsm_mask',
            mem_gb=mem_gb['filesize'],
        )
        if run_inputs.fmap_id:
            coeffs = run_inputs.fieldmap['coeffs']
            if not isinstance(coeffs, list | tuple):
                coeffs = [coeffs]

            qsm_mask.inputs.fmap_coeffs = list(coeffs)
            qsm_mask.inputs.run2fmap_xfm = run_inputs.run2fmap

        # Reconstruct a susceptibility map from every volume, in the run's native space,
        # from the raw magnitude and phase of every echo. The phase is converted to
        # radians with the same scale for every echo, and the brain mask follows the head.
        qsm_series = pe.Node(
            QSMSeries(
                magnitude=qsm['magnitude'],
                phase=qsm['phase'],
                hmc_xfm=run_inputs.hmc,
                echo_times=qsm['echo_times'],
                field_strength=qsm['field_strength'],
                slice_encoding_direction=qsm['slice_encoding_direction'],
                two_pass=not config.workflow.qsm_one_pass,
                # One volume per thread, as qsmxt's inversion scales poorly with threads
                n_threads=omp_nthreads,
                threads_per_volume=1,
            ),
            name='qsm_series',
            n_procs=omp_nthreads,
            # Every echo's magnitude and phase, as float32, and the output series, plus
            # about 1 kB per voxel for each volume in flight (850 bytes measured with a
            # 96 x 96 x 64 grid: 460 in Python and 380 in qsmxt)
            mem_gb=(
                mem_gb['filesize'] * (2 * len(qsm['magnitude']) + 1) * 2
                + omp_nthreads * bold_shape[0] * bold_shape[1] * bold_shape[2] * 1e3 / 1e9
            ),
        )
        workflow.connect([(qsm_mask, qsm_series, [('out_file', 'mask_file')])])

    # Estimate respiration from the phase, slice by slice. This needs the slice times,
    # and is meant for multiband data, whose many slice groups per TR sample breathing
    # well above the TR's Nyquist rate.
    respiration = bool(config.workflow.respiration)
    if respiration and not _run_respiration(bold_metadata):
        warn_or_raise(
            f'--respiration was requested, but respiration will not be estimated from the '
            f'phase data of {bold_file}, as it needs multiband data with SliceTiming.'
        )
        respiration = False

    # Compute confounds, including HighCor
    bold_confounds_wf = init_bold_confs_wf(
        mem_gb=mem_gb['largemem'],
        metadata=bold_metadata,
        regressors_all_comps=config.workflow.regressors_all_comps,
        respiration=respiration,
        # Measured peak: 2.7 times the file size, on a 110x110x72x363 series
        respiration_mem_gb=mem_gb['filesize'] * 3,
        name='bold_confounds_wf',
    )
    bold_confounds_wf.inputs.inputnode.skip_vols = skip_vols
    workflow.connect([
        (inputnode, bold_confounds_wf, [
            ('bold_mask', 'inputnode.bold_mask'),
            ('boldref', 'inputnode.boldref'),
            ('phase_unwrapped', 'inputnode.phase'),
            ('magnitude_boldref', 'inputnode.magnitude'),
            ('magnitude', 'inputnode.magnitude_native'),
            ('phase', 'inputnode.phase_native'),
        ]),
    ])  # fmt:skip

    # Quality control of the phase and its unwrapping, for the report
    phase_qc_wf = init_phase_qc_wf(
        echo_time=bold_metadata['EchoTime'],
        skip_vols=skip_vols,
        mem_gb=mem_gb['filesize'],
    )
    workflow.connect([
        (inputnode, phase_qc_wf, [
            ('magnitude_boldref', 'inputnode.magnitude'),
            ('phase_boldref', 'inputnode.phase'),
            ('phase_unwrapped', 'inputnode.phase_unwrapped'),
            ('bold_mask', 'inputnode.bold_mask'),
            ('boldref', 'inputnode.boldref'),
        ]),
    ])  # fmt:skip
    if run_inputs.confounds:
        workflow.connect([(inputnode, phase_qc_wf, [('confounds', 'inputnode.confounds')])])

    ds_confounds = pe.Node(
        DerivativesDataSink(
            desc='confounds',
            suffix='timeseries',
            extension='.tsv',
        ),
        name='ds_confounds',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (bold_confounds_wf, ds_confounds, [
            ('outputnode.confounds_file', 'in_file'),
            ('outputnode.confounds_metadata', 'meta_dict'),
        ]),
    ])  # fmt:skip

    # Derivatives computed in the run's native space (before head-motion correction),
    # as (node, field) pairs. They are phase-derived, so never modulated by the Jacobian.
    native_derivatives = {}
    if config.workflow.jolt:
        native_derivatives['jolt'] = (calc_jolt, 'out_file')

    if config.workflow.jump:
        native_derivatives['jump'] = (calc_jump, 'out_file')

    if config.workflow.laplacian:
        native_derivatives['laplacian'] = (calc_laplacian, 'out_file')

    if qsm:
        # Written with --fqsm, and averaged in each space with --epi-qsm or --vein-mask
        native_derivatives['fQSM'] = (qsm_series, 'out_file')

    # Derivatives computed in the BOLD reference space
    boldref_derivatives = {}
    if config.workflow.regression_method:
        boldref_derivatives['microvascular'] = (
            phase_regression_wf,
            'outputnode.denoised_magnitude',
        )
        boldref_derivatives['phaseNoise'] = (phase_regression_wf, 'outputnode.phase')

    if config.workflow.delta_phase:
        boldref_derivatives['deltaPhase'] = (delta_phase_boldref, 'out_file')

    derivative_metadata = {
        'jolt': {'part': 'phase', 'suffix': 'bold'},
        'jump': {'part': 'phase', 'suffix': 'bold'},
        'laplacian': {'part': 'phase', 'suffix': 'bold'},
        'microvascular': {'part': 'mag', 'suffix': 'bold'},
        'phaseNoise': {'part': 'phase', 'suffix': 'bold'},
        'deltaPhase': {'part': 'phase', 'suffix': 'bold'},
        # The echoes are combined, and susceptibility is neither magnitude nor phase
        'fQSM': {
            'suffix': 'Chimap',
            'dismiss_entities': ['echo', 'part'] if combined else ['part'],
        },
    }
    derivatives = [*native_derivatives, *boldref_derivatives]
    # The susceptibility series is computed for EPI-QSM, but only written with --fqsm
    written = [d for d in derivatives if d != 'fQSM' or config.workflow.fqsm]

    # Every derivative in the BOLD reference space, for the carpet plots and outputs
    boldref_buffer = pe.Node(
        niu.IdentityInterface(fields=list(derivative_metadata)),
        name='boldref_buffer',
    )
    for derivative, (node, field) in native_derivatives.items():
        deriv_boldref_wf = _init_resample_wf(
            f'{derivative}_boldref_wf',
            processing,
            jacobian=False,
        )
        workflow.connect([
            (node, deriv_boldref_wf, [(field, 'inputnode.bold_minimal')]),
            (deriv_boldref_wf, boldref_buffer, [('outputnode.bold', derivative)]),
        ])  # fmt:skip

    for derivative, (node, field) in boldref_derivatives.items():
        workflow.connect([(node, boldref_buffer, [(field, derivative)])])

    # Sidecar metadata of the derivatives, with the files they derive from as BIDS URIs
    dataset_links = getattr(config.execution, 'dataset_links', None) or {}
    sidecar_base = {
        'RepetitionTime': bold_metadata['RepetitionTime'],
        'EchoTime': bold_metadata.get('EchoTime'),
        'TaskName': bold_metadata.get('TaskName', run_inputs.entities.get('task')),
        'SliceTimingCorrected': False,
    }
    sidecar_base = {key: value for key, value in sidecar_base.items() if value is not None}
    derivative_sidecars = {
        'jolt': {
            'Description': (
                'Phase jolt: the L1 norm of the second spatial derivatives of the wrapped '
                'phase, from LayNii LN2_PHASE_JOLT.'
            ),
            'Units': 'rad',
        },
        'jump': {
            'Description': (
                'Phase jump: the L1 norm of the first spatial derivatives of the wrapped '
                'phase, from LayNii LN2_PHASE_JOLT -phase_jump.'
            ),
            'Units': 'rad',
        },
        'laplacian': {
            'Description': (
                'Spatial Laplacian of the wrapped phase, from circular differences, '
                'from LayNii LN2_PHASE_LAPLACIAN.'
            ),
            'Units': 'rad',
        },
        'microvascular': {
            'Description': (
                'Magnitude data without the signal related to the unwrapped phase, '
                'attributed to large veins, fitted in each voxel with '
                f'{REGRESSION_METHODS.get(config.workflow.regression_method)}.'
            ),
            'Units': 'arbitrary',
            'SliceTimingCorrected': bool(stc.apply),
        },
        'phaseNoise': {
            'Description': (
                'Signal related to the unwrapped phase that was removed from the magnitude '
                'data, without its mean and slow trends, in the units of the magnitude.'
            ),
            'Units': 'arbitrary',
            'SliceTimingCorrected': bool(stc.apply),
        },
        'deltaPhase': {
            'Description': (
                'Temporal phase change of each volume relative to the middle '
                'steady-state volume, by complex division (doi:10.1088/2057-1976/2/2/025015), '
                'wrapped to [-pi, pi].'
            ),
            'Units': 'rad',
        },
        'deltaPhaseWrap': {
            'Description': (
                'Fraction of the steady-state volumes of each voxel whose temporal phase '
                'change (desc-deltaPhase) exceeds pi/2 in magnitude, between 0 and 1. '
                'Where it is above 0, the phase change is near wrapping or dominated by '
                'noise, and cannot be analyzed as a linear signal.'
            ),
        },
        'fQSM': {
            'Description': (
                'Magnetic susceptibility of each volume (functional QSM), reconstructed '
                'from the magnitude and phase of every echo with QSMxT, in the native '
                'space of the run, and not referenced to any region.'
            ),
            'Units': 'ppm',
        },
        'EPIQSM': {
            'Description': (
                'Temporal 10% trimmed mean of the magnetic susceptibility of the '
                'steady-state volumes (EPI-QSM), averaged where each voxel was within the '
                'volume masks, and not referenced to any region. VolumeOutlierScores gives '
                'the robust z-score of the root mean square difference of each volume from '
                'the voxelwise median.'
            ),
            'Units': 'ppm',
        },
        'veinmask': {
            'Description': (
                'Veins, found as focal increases of the temporal mean of the magnetic '
                'susceptibility (EPI-QSM): voxels with a robust z-score above '
                f'{VEIN_THRESHOLD:g}, after subtracting a local linear fit (Gaussian '
                f'weights, standard deviation: {VEIN_BACKGROUND_SIGMA:g} mm).'
            ),
            'Type': 'ROI',
        },
    }

    def _sidecar(derivative, space_plan):
        """The sidecar of a derivative in one space, with the files it comes from."""
        if derivative in ('fQSM', 'EPIQSM', 'veinmask'):
            # Every echo's raw magnitude and phase
            sources = [*qsm['magnitude'], *qsm['phase']]
            if derivative != 'fQSM' and fd_thresh is not None:
                # The volumes to average are chosen from the framewise displacement
                sources.append(run_inputs.confounds)

            return {
                **_space_sidecar(
                    derivative_sidecars[derivative],
                    sources,
                    space_plan,
                ),
                'EchoTime': qsm['echo_times'],
                'MagneticFieldStrength': qsm['field_strength'],
            }

        sources = [phase_file]
        if derivative in boldref_derivatives or derivative == 'deltaPhaseWrap':
            # Phase regression fits the phase to the magnitude, and the phase change
            # comes from the phase resampled through the real and imaginary parts
            sources.insert(0, bold_file)

        return _space_sidecar(derivative_sidecars[derivative], sources, space_plan)

    def _space_sidecar(description, sources, space_plan):
        """A sidecar with the raw ``sources`` and the transforms to one space."""
        sources = [*sources, run_inputs.hmc, *run_inputs.fmap_files]
        if space_plan.kind != 'func':
            sources += [*run_inputs.coreg_chain, *space_plan.anat_chain[0]]

        return {
            **sidecar_base,
            **description,
            'Sources': [bids_uri(path, dataset_links) for path in sources],
        }

    # Carpet plots of the derivatives in the BOLD reference space. fMRIPrep's
    # MNI152NLin2009cAsym segmentation is warped there with the inverse of its
    # coregistration and normalization transforms.
    std2anat = collect_std2anat(datasets, run_inputs.entities) if written else None
    missing = [
        name
        for name, value in (
            ('confounds', run_inputs.confounds),
            ('coregistration transforms', run_inputs.coreg_chain),
            (f'{CARPET_TEMPLATE}-to-anatomical transform', std2anat),
        )
        if not value
    ]
    if written and missing:
        warn_or_raise(
            f'No carpet plots of the derivatives of {Path(bold_file).name}: '
            f'fMRIPrep wrote no {", ".join(missing)}.'
        )
    elif written:
        coreg_chain = list(run_inputs.coreg_chain)
        for derivative in written:
            deriv_carpetplot_wf = init_carpetplot_wf(
                mem_gb=mem_gb['resampled'],
                metadata=bold_metadata,
                name=f'{derivative}_carpet_wf',
                # fQSM combines every echo of the run; the other derivatives are per echo
                per_run=derivative == 'fQSM' and combined,
            )
            deriv_carpetplot_wf.inputs.inputnode.desc = f'{derivative}Carpetplot'
            deriv_carpetplot_wf.inputs.inputnode.dummy_scans = skip_vols
            deriv_carpetplot_wf.inputs.inputnode.transforms = [*coreg_chain, std2anat]
            deriv_carpetplot_wf.inputs.inputnode.invert_transform_flags = [
                *([True] * len(coreg_chain)),
                False,
            ]
            workflow.connect([
                (inputnode, deriv_carpetplot_wf, [
                    ('bold_mask', 'inputnode.bold_mask'),
                    # fMRIPrep's confounds, for the motion traces
                    ('confounds', 'inputnode.confounds_file'),
                ]),
                (boldref_buffer, deriv_carpetplot_wf, [(derivative, 'inputnode.bold')]),
            ])  # fmt:skip

    # Volumes with more head motion than --fd-thresh are left out of EPI-QSM
    fd_thresh = config.workflow.fd_thresh if averages_qsm else None
    if fd_thresh is not None and not run_inputs.confounds:
        warn_or_raise(
            f"--fd-thresh was requested, but fMRIPrep's confounds of {bold_file} were not "
            'found, so no volume is left out of EPI-QSM for head motion.'
        )
        fd_thresh = None

    # Every volume space the derivatives are written in, and the internal ones that
    # surfaces and CIFTI are sampled from (the anatomical reference, CIFTI's template)
    volume_plans = _volume_plans(plan)
    volume_outputs = [space_plan for space_plan in volume_plans if not space_plan.internal]

    # The EPI-QSM reportlet shows the map in one volume space: the BOLD reference space
    # if it is written, the first volume output space otherwise
    report_plan = next(
        (space_plan for space_plan in volume_outputs if space_plan.kind == 'func'),
        volume_outputs[0] if volume_outputs else None,
    )

    # Each derivative in each volume space, as a (node, field) pair, by space key
    volume_sources = {derivative: {} for derivative in [*derivatives, 'EPIQSM', 'deltaPhaseWrap']}

    # Write out the derivatives in every volume output space
    for space_plan in volume_plans:
        slug = space_slug(space_plan)
        for derivative in derivatives:
            if (
                derivative == 'fQSM'
                and space_plan.internal
                and not (config.workflow.fqsm or config.workflow.epi_qsm)
            ):
                # The vein mask is not sampled on surfaces
                continue

            # The node that computes the phase change in this space, if any
            delta_node = None
            if space_plan.kind == 'func':
                # Already in the BOLD reference space
                source = (boldref_buffer, derivative)
                if derivative == 'deltaPhase':
                    delta_node = delta_phase_boldref
            elif derivative in native_derivatives:
                # From the run's native space, in one step
                deriv_space_wf = _init_resample_wf(
                    f'{derivative}_{slug}_wf',
                    space_plan,
                    jacobian=False,
                )
                node, field = native_derivatives[derivative]
                workflow.connect([(node, deriv_space_wf, [(field, 'inputnode.bold_minimal')])])
                source = (deriv_space_wf, 'outputnode.bold')
            elif derivative == 'deltaPhase':
                # Computed in the space, from the complex data resampled there
                delta_node = _init_delta_phase_space(space_plan)
                source = (delta_node, 'out_file')
            else:
                # From the BOLD reference space, where head motion and distortions
                # have been corrected
                target = _target_grid(space_plan)
                deriv_space_wf = init_boldref_warp_wf(
                    plan=space_plan,
                    target=target,
                    run_inputs=run_inputs,
                    mem_gb=estimate_resample_mem_gb(
                        bold_shape,
                        target_shape(target, run_inputs.boldrefs['run']),
                    ),
                    name=f'{derivative}_{slug}_wf',
                )
                workflow.connect([
                    (boldref_buffer, deriv_space_wf, [(derivative, 'inputnode.in_file')]),
                ])  # fmt:skip
                source = (deriv_space_wf, 'outputnode.out_file')

            volume_sources[derivative][space_plan.key] = source
            if delta_node is not None:
                volume_sources['deltaPhaseWrap'][space_plan.key] = (delta_node, 'wrap_fraction')

            if derivative == 'fQSM' and averages_qsm:
                # EPI-QSM: the temporal mean of the susceptibility series in this space,
                # over the volumes whose mask (resampled alike) contains each voxel
                masks_space_wf = _init_resample_wf(
                    f'fQSMmasks_{slug}_wf',
                    processing if space_plan.kind == 'func' else space_plan,
                    jacobian=False,
                )
                epi_meta = {
                    key: value
                    for key, value in _sidecar('EPIQSM', space_plan).items()
                    if key not in ('RepetitionTime', 'SliceTimingCorrected')
                }
                # A trimmed mean, without the volumes with too much head motion
                qsm_mean = pe.Node(
                    QSMTemporalMean(skip_vols=skip_vols, metadata=epi_meta),
                    name=f'qsm_mean_{slug}',
                    mem_gb=mem_gb['resampled'] * 4,
                )
                if fd_thresh is not None:
                    qsm_mean.inputs.fd_thresh = fd_thresh
                    qsm_mean.inputs.confounds_file = run_inputs.confounds

                workflow.connect([
                    (qsm_series, masks_space_wf, [('volume_masks', 'inputnode.bold_minimal')]),
                    (source[0], qsm_mean, [(source[1], 'in_file')]),
                    (masks_space_wf, qsm_mean, [('outputnode.bold', 'mask_file')]),
                ])  # fmt:skip
                volume_sources['EPIQSM'][space_plan.key] = (qsm_mean, 'out_file')

                if config.workflow.epi_qsm and not space_plan.internal:
                    ds_epi_qsm = pe.Node(
                        DerivativesDataSink(
                            compress=True,
                            **space_plan.entities,
                            **derivative_metadata['fQSM'],
                        ),
                        name=f'ds_EPIQSM_{slug}',
                        mem_gb=estimate_datasink_mem_gb(),
                    )
                    workflow.connect([
                        (qsm_mean, ds_epi_qsm, [
                            ('out_file', 'in_file'),
                            ('out_meta', 'meta_dict'),
                        ]),
                    ])  # fmt:skip

                # fMRIPrep's FreeSurfer segmentation, brought onto the map with fMRIPrep's
                # transforms: the deep gray matter is left out of the vein mask, and
                # outlined in the report, with the ventricles
                resample_aseg = None
                find_space_veins = finds_veins and not space_plan.internal
                if find_space_veins or space_plan is report_plan:
                    aseg_xfms = _aseg_transforms(space_plan, run_inputs)
                    if aseg_xfms is not None:
                        resample_aseg = pe.Node(
                            ApplyTransforms(
                                dimension=3,
                                input_image=run_inputs.anat['aseg'],
                                transforms=aseg_xfms[0],
                                invert_transform_flags=aseg_xfms[1],
                                interpolation='MultiLabel',
                                args='-u int',
                            ),
                            name=(
                                'resample_aseg'
                                if space_plan is report_plan
                                else f'resample_aseg_{slug}'
                            ),
                        )
                        workflow.connect([
                            (qsm_mean, resample_aseg, [('out_file', 'reference_image')]),
                        ])  # fmt:skip

                if find_space_veins:
                    vein_meta = {
                        key: value
                        for key, value in _sidecar('veinmask', space_plan).items()
                        if key not in ('RepetitionTime', 'SliceTimingCorrected')
                    }
                    find_veins = pe.Node(VeinMask(), name=f'find_veins_{slug}')
                    workflow.connect([
                        (qsm_mean, find_veins, [
                            ('out_file', 'in_file'),
                            ('out_meta', 'average_metadata'),
                        ]),
                    ])  # fmt:skip
                    if resample_aseg is None:
                        warn_or_raise(
                            f'The vein mask of {Path(bold_file).name} ({space_plan.key}) may '
                            'include iron-rich deep gray matter, as susceptible as veins: '
                            "fMRIPrep's FreeSurfer segmentation, or its transforms to this "
                            'space, were not found.'
                        )
                    else:
                        vein_meta['Description'] += (
                            " The iron-rich deep gray matter of fMRIPrep's FreeSurfer "
                            'segmentation was left out.'
                        )
                        aseg_sources = [run_inputs.anat['aseg']]
                        if space_plan.kind == 'func':
                            # The other spaces' sources already have the coregistration
                            aseg_sources += run_inputs.coreg_chain

                        vein_meta['Sources'] = [
                            *vein_meta['Sources'],
                            *(bids_uri(path, dataset_links) for path in aseg_sources),
                        ]
                        workflow.connect([
                            (resample_aseg, find_veins, [('output_image', 'segmentation')]),
                        ])  # fmt:skip

                    find_veins.inputs.metadata = vein_meta
                    ds_veins = pe.Node(
                        DerivativesDataSink(
                            desc='veinmask',
                            suffix='mask',
                            compress=True,
                            dismiss_entities=derivative_metadata['fQSM']['dismiss_entities'],
                            **space_plan.entities,
                        ),
                        name=f'ds_veinmask_{slug}',
                        mem_gb=estimate_datasink_mem_gb(),
                    )
                    workflow.connect([
                        (find_veins, ds_veins, [
                            ('out_file', 'in_file'),
                            ('out_meta', 'meta_dict'),
                        ]),
                    ])  # fmt:skip

                if space_plan is report_plan:
                    epi_qsm_plot = pe.Node(EPIQSMPlot(), name='epi_qsm_plot')
                    if resample_aseg is not None:
                        workflow.connect([
                            (resample_aseg, epi_qsm_plot, [('output_image', 'segmentation')]),
                        ])  # fmt:skip

                    if find_space_veins:
                        workflow.connect([
                            (find_veins, epi_qsm_plot, [('out_file', 'vein_mask')]),
                        ])  # fmt:skip

                    if fd_thresh is not None:
                        epi_qsm_plot.inputs.fd_thresh = fd_thresh

                    if run_inputs.confounds:
                        epi_qsm_plot.inputs.confounds_file = run_inputs.confounds

                    ds_report_epi_qsm = pe.Node(
                        DerivativesDataSink(
                            desc='EPIQSM',
                            datatype='figures',
                            dismiss_entities=['echo'] if combined else [],
                        ),
                        name='ds_report_epi_qsm',
                        mem_gb=estimate_datasink_mem_gb(),
                    )
                    workflow.connect([
                        (qsm_mean, epi_qsm_plot, [
                            ('out_file', 'in_file'),
                            ('out_meta', 'metadata'),
                        ]),
                        (epi_qsm_plot, ds_report_epi_qsm, [('out_report', 'in_file')]),
                    ])  # fmt:skip

            if derivative not in written or space_plan.internal:
                continue

            ds_deriv = pe.Node(
                DerivativesDataSink(
                    desc=derivative,
                    compress=True,
                    meta_dict=_sidecar(derivative, space_plan),
                    **space_plan.entities,
                    **derivative_metadata[derivative],
                ),
                name=f'ds_{derivative}_{slug}',
                mem_gb=estimate_datasink_mem_gb(
                    (
                        *target_shape(_target_grid(space_plan), run_inputs.boldrefs['run'])[:3],
                        bold_shape[3],
                    )
                ),
            )
            workflow.connect([(source[0], ds_deriv, [(source[1], 'in_file')])])

            if delta_node is not None:
                # The fraction of volumes near wrapping, a 3D map with no time axis
                wrap_meta = {
                    key: value
                    for key, value in _sidecar('deltaPhaseWrap', space_plan).items()
                    if key not in ('RepetitionTime', 'SliceTimingCorrected')
                }
                ds_wrap = pe.Node(
                    DerivativesDataSink(
                        desc='deltaPhaseWrap',
                        part='phase',
                        suffix='boldmap',
                        compress=True,
                        meta_dict=wrap_meta,
                        **space_plan.entities,
                    ),
                    name=f'ds_deltaPhaseWrap_{slug}',
                    mem_gb=estimate_datasink_mem_gb(),
                )
                workflow.connect([(delta_node, ds_wrap, [('wrap_fraction', 'in_file')])])

    # Surfaces and CIFTI are sampled from the derivatives in the anatomical reference
    # (and, for CIFTI's subcortical structures, in its template). The phase change wraps,
    # so it is not sampled; the fraction of its volumes near wrapping is.
    surface_outputs = [
        space_plan for space_plan in plan.outputs if space_plan.kind in ('surface', 'cifti')
    ]
    surface_series = [d for d in written if d != 'deltaPhase']
    if surface_outputs and 'deltaPhase' in written:
        config.loggers.workflow.info(
            'The phase change (desc-deltaPhase) wraps, so it is not sampled on surfaces or '
            f'in CIFTI ({", ".join(space_plan.key for space_plan in surface_outputs)}).'
        )

    surface_maps = []
    if qsm and config.workflow.epi_qsm:
        surface_maps.append('EPIQSM')

    if config.workflow.delta_phase:
        surface_maps.append('deltaPhaseWrap')

    for space_plan in surface_outputs:
        for derivative in [*surface_series, *surface_maps]:
            is_map = derivative in surface_maps
            if derivative == 'EPIQSM':
                sink_kwargs = dict(derivative_metadata['fQSM'])
            elif derivative == 'deltaPhaseWrap':
                sink_kwargs = {'desc': derivative, 'part': 'phase', 'suffix': 'boldmap'}
            else:
                sink_kwargs = {'desc': derivative, **derivative_metadata[derivative]}

            meta = _sidecar(derivative, space_plan)
            if is_map:
                meta = {
                    key: value
                    for key, value in meta.items()
                    if key not in ('RepetitionTime', 'SliceTimingCorrected')
                }

            _init_surface_output(
                workflow,
                plans=plan,
                space_plan=space_plan,
                sources=volume_sources[derivative],
                run_inputs=run_inputs,
                repetition_time=None if is_map else bold_metadata['RepetitionTime'],
                sink_kwargs=sink_kwargs,
                meta=meta,
                name=f'{derivative}_{space_slug(space_plan)}',
                omp_nthreads=omp_nthreads,
                mem_gb=mem_gb['resampled'],
                n_volumes=1 if is_map else bold_shape[3],
            )

    # The run is described once, in the workflow of its first echo: the other echoes are
    # processed alike, and only the first reconstructs the susceptibility maps
    if first:
        workflow.__desc__ = _run_description(
            denoise_method=config.workflow.thermal_denoise_method,
            slice_timing=stc.tzero if stc.apply else None,
            stc_source=stc.source,
            fieldmap=run_inputs.fmap_id,
            jacobian=generation.jacobian,
            multiecho=n_echoes > 1,
            # The phase is always unwrapped, as the confounds are computed from it;
            # --unwrap would only control whether the unwrapped phase is written out.
            unwrap=True,
            laynii=[d for d in ('jolt', 'jump', 'laplacian') if getattr(config.workflow, d)],
            delta_phase=bool(config.workflow.delta_phase),
            n_echoes=n_echoes,
            regression=(
                {
                    'method': config.workflow.regression_method,
                    'noise_filter': config.workflow.noise_filter,
                }
                if config.workflow.regression_method
                else None
            ),
            qsm=(
                {
                    'n_echoes': len(qsm['magnitude']),
                    'two_pass': not config.workflow.qsm_one_pass,
                    'fqsm': bool(config.workflow.fqsm),
                    'epi_qsm': bool(config.workflow.epi_qsm),
                    'vein_mask': finds_veins,
                    'fieldmap': bool(run_inputs.fmap_id),
                    'fd_thresh': fd_thresh,
                }
                if qsm
                else None
            ),
        )
        # After the sections of the nested workflows (the confounds)
        workflow.__postdesc__ = _outputs_description(
            [_space_name(space_plan) for space_plan in plan.outputs] if derivatives else [],
            fieldmap=run_inputs.fmap_id,
            delta_phase=bool(config.workflow.delta_phase),
            surfaces=bool(surface_outputs) and bool(derivatives),
        )
    else:
        _clear_descriptions(workflow)

    return clean_datasinks(workflow, source_file=bold_file)


def _run_echoes_selected(bold_file, selected=None):
    """The echoes of the run of ``bold_file`` that are processed, in echo order.

    ``selected`` is every raw BOLD file being processed; without it, every echo of the
    run is. A run without echoes is its own only echo. The echoes are ordered by their
    echo number, not by name (``echo-2`` before ``echo-10``), because warpkit unwraps
    them in the order given.
    """
    from bids.layout import parse_file_entities
    from fmripost.utils.collect import run_echoes

    echoes = [str(path) for path in run_echoes(bold_file)]
    if selected is not None:
        chosen = {str(path) for path in selected}
        echoes = [path for path in echoes if path in chosen] or [str(bold_file)]

    return sorted(echoes, key=lambda path: int(parse_file_entities(path).get('echo') or 0))


def _qsm_inputs(bold_file, metadata):
    """The raw data and metadata of every echo of ``bold_file``'s run, for QSM.

    With ``--echo-idx``, only the selected echo's (``bold_file``) are returned.

    Returns
    -------
    :obj:`dict`
        ``magnitude`` and ``phase`` (one raw file per echo, in echo order),
        ``echo_times`` (in seconds), ``field_strength`` (in tesla) and
        ``slice_encoding_direction``.

    Raises
    ------
    ValueError
        If the field strength, or an echo time, is missing from the metadata.
    """
    from fmripost.utils.collect import run_echoes

    from fmripost_phase.utils.bids import collect_raw_phase
    from fmripost_phase.workflows.runs import warn_or_raise

    layout = config.execution.layout
    field_strength = metadata.get('MagneticFieldStrength')
    if not field_strength:
        raise ValueError(
            'QSM (--fqsm, --epi-qsm, --vein-mask) needs the MagneticFieldStrength of '
            f'{bold_file}, which its metadata lacks.'
        )

    magnitude = sorted(
        run_echoes(bold_file) if config.execution.echo_idx is None else [str(bold_file)],
        key=lambda path: layout.get_metadata(path).get('EchoTime', 0),
    )
    echo_times = [layout.get_metadata(path).get('EchoTime') for path in magnitude]
    if None in echo_times:
        raise ValueError(f'QSM needs the EchoTime of every echo of {bold_file}.')

    slice_encoding_direction = metadata.get('SliceEncodingDirection')
    if slice_encoding_direction is None:
        warn_or_raise(
            f'The metadata of {bold_file} lack SliceEncodingDirection, so QSM assumes '
            "the slices are along the image's third axis (k) for 2D V-SHARP."
        )
        slice_encoding_direction = 'k'

    return {
        'magnitude': magnitude,
        'phase': [collect_raw_phase(layout, path) for path in magnitude],
        'echo_times': [float(te) for te in echo_times],
        'field_strength': float(field_strength),
        'slice_encoding_direction': slice_encoding_direction,
    }


def _check_unsupported_options():
    """Refuse the options that are accepted, but not implemented yet."""
    if config.workflow.retroicor:
        raise NotImplementedError('RETROICOR (--retroicor) is not yet implemented.')

    if config.workflow.unwrap_phase:
        raise NotImplementedError(
            'Writing out unwrapped phase data (--unwrap) is not yet implemented. The phase '
            'is still unwrapped internally (across echoes and over time), for the confounds '
            'and phase regression.'
        )

    if config.workflow.gift_dimensionality:
        raise NotImplementedError('GIFT ICA (--gift-dimensionality) is not yet implemented.')


def init_magnitude_stc_wf(*, metadata, stc, skip_vols, name='mag_stc_wf'):
    """Slice-timing correct the magnitude series, as fMRIPrep corrected the run.

    This mirrors fMRIPrep's ``init_bold_stc_wf`` (``fmriprep/workflows/bold/stc.py``),
    with the reference time and slice times of fMRIPrep's processing of the run, or of
    ``--force slicetiming`` (see :func:`~fmripost.utils.planning.resolve_stc`),
    instead of fMRIPrep's configuration.

    Parameters
    ----------
    metadata : :obj:`dict`
        Metadata of the raw magnitude series.
    stc : :obj:`~fmripost.utils.planning.StcDecision`
        Slice-timing decision of the run, which must apply the correction.
    skip_vols : :obj:`int`
        Initial volumes 3dTshift ignores, as fMRIPrep passed them.

    Inputs
    ------
    bold_file
        Magnitude series.

    Outputs
    -------
    stc_file
        Slice-timing corrected magnitude series.
    """
    from fmripost.interfaces.afni import TShift
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.header import CopyXForm

    if not stc.apply:
        raise ValueError('The slice-timing decision does not apply the correction.')

    if skip_vols is None:
        raise ValueError('Slice-timing correction requires the number of dummy scans.')

    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=['bold_file']), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=['stc_file']), name='outputnode')

    slice_timing_correction = pe.Node(
        TShift(
            outputtype='NIFTI_GZ',
            tr=f'{metadata["RepetitionTime"]}s',
            slice_timing=list(stc.slice_timing),
            slice_encoding_direction=metadata.get('SliceEncodingDirection', 'k'),
            tzero=stc.tzero,
            ignore=skip_vols,
        ),
        name='slice_timing_correction',
    )
    copy_xform = pe.Node(CopyXForm(), name='copy_xform', mem_gb=0.1)
    workflow.connect([
        (inputnode, slice_timing_correction, [('bold_file', 'in_file')]),
        (slice_timing_correction, copy_xform, [('out_file', 'in_file')]),
        (inputnode, copy_xform, [('bold_file', 'hdr_file')]),
        (copy_xform, outputnode, [('out_file', 'stc_file')]),
    ])  # fmt:skip
    return workflow


def init_boldref_warp_wf(*, plan, target, run_inputs, mem_gb=1.0, name='boldref_warp_wf'):
    """Resample a series of the run's BOLD reference space into another output space.

    The series is resampled in one step (cubic B-spline) with *nipost*, with fMRIPrep's
    coregistration transforms and the planned chain from where they end to the space
    (:func:`fmripost.workflows.maps.map_chain`).
    Head motion and susceptibility distortions were corrected when the series was
    resampled into the BOLD reference space, so neither is applied again.

    Parameters
    ----------
    plan : :obj:`~fmripost.utils.planning.SpacePlan`
        The plan of the output space (an anatomical or template space).
    target : :obj:`~fmripost.workflows.resampling.TargetGrid`
        The grid of the output space
        (see :func:`~fmripost.workflows.resampling.get_target_grid`).
    run_inputs : :obj:`~fmripost.utils.collect.RunInputs`
        The run's collected derivatives.
    mem_gb : :obj:`float`
        Memory estimate of the resampling node.

    Inputs
    ------
    in_file
        Series in the run's BOLD reference space.

    Outputs
    -------
    out_file
        Series in the output space.
    """
    from fmripost.interfaces.nipost import NiPostResampleImage
    from fmripost.workflows.maps import map_chain
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    if plan.kind == 'func':
        raise ValueError(f'{plan.key} is the BOLD reference space: there is nothing to resample.')

    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=['in_file']), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=['out_file']), name='outputnode')

    transforms, inverse = map_chain(run_inputs, 'func', plan)
    resample = pe.Node(
        NiPostResampleImage(
            transforms=transforms,
            inverse=inverse,
            order=3,
            output_dtype='float32',
        ),
        name='resample',
        mem_gb=mem_gb,
    )
    if target.keep_native:
        from niworkflows.interfaces.nibabel import GenerateSamplingReference

        # As fMRIPrep's init_bold_volumetric_resample_wf, for native-resolution outputs
        gen_ref = pe.Node(
            GenerateSamplingReference(
                fixed_image=target.fixed_image,
                moving_image=run_inputs.boldrefs['run'],
                keep_native=True,
            ),
            name='gen_ref',
            mem_gb=0.3,
        )
        if target.fov_mask:
            gen_ref.inputs.fov_mask = target.fov_mask

        workflow.connect([(gen_ref, resample, [('out_file', 'target_ref')])])
    else:
        resample.inputs.target_ref = target.fixed_image

    workflow.connect([
        (inputnode, resample, [('in_file', 'in_file')]),
        (resample, outputnode, [('out_file', 'out_file')]),
    ])  # fmt:skip
    return workflow


def _volume_plans(plan):
    """The volume spaces whose derivatives are computed, dependencies first.

    These are the volume output spaces, and the internal spaces that surface and CIFTI
    output spaces are sampled from: the anatomical reference and CIFTI's template.

    >>> from fmripost.utils.planning import RunPlan, SpacePlan
    >>> func = SpacePlan('func', {}, 'generate', 'func', internal=True)
    >>> anat = SpacePlan('T1w', {}, 'generate', 'anat', internal=True)
    >>> mni = SpacePlan('MNI152NLin6Asym', {'res': '2'}, 'generate', 'template')
    >>> fslr = SpacePlan('fsLR', {'den': '32k'}, 'generate', 'surface', depends_on=('T1w',))
    >>> plan = RunPlan(spaces=(func, anat, mni, fslr), processing_key='func')
    >>> [space_plan.key for space_plan in _volume_plans(plan)]
    ['T1w', 'MNI152NLin6Asym:res-2']
    """
    by_key = {space_plan.key: space_plan for space_plan in plan.spaces}
    needed = set()
    for space_plan in plan.outputs:
        if space_plan.kind == 'cifti':
            surface_key, *volume_keys = space_plan.depends_on
            needed.update(by_key[surface_key].depends_on)
            needed.update(volume_keys)
        elif space_plan.kind == 'surface':
            needed.update(space_plan.depends_on)
        else:
            needed.add(space_plan.key)

    return [
        space_plan
        for space_plan in plan.topological()
        if space_plan.key in needed and space_plan.kind not in ('surface', 'cifti')
    ]


def _init_surface_output(
    workflow,
    *,
    plans,
    space_plan,
    sources,
    run_inputs,
    repetition_time,
    sink_kwargs,
    meta,
    name,
    omp_nthreads=1,
    mem_gb=1.0,
    n_volumes=1,
):
    """Sample a derivative onto one surface or CIFTI output space, and write it.

    The derivative is sampled from its volumes in the anatomical reference (and, for
    CIFTI's subcortical structures, in CIFTI's template), with *fMRIPost*'s surface
    workflows (:mod:`fmripost.workflows.surfaces`). Every space of fMRIPost-Phase is
    generated, so the surfaces are too.

    Parameters
    ----------
    workflow
        The run's workflow, which the nodes are added to.
    plans : :obj:`~fmripost.utils.planning.RunPlan`
        The run's plans.
    space_plan : :obj:`~fmripost.utils.planning.SpacePlan`
        The surface or CIFTI output space.
    sources : :obj:`dict`
        The derivative in each volume space, as a ``(node, field)`` pair by space key.
    run_inputs : :obj:`~fmripost.utils.collect.RunInputs`
        The run's collected derivatives.
    repetition_time : :obj:`float` or None
        The repetition time of a series; None for a 3D map, which is written as shape
        GIFTI files (``.shape.gii``) or a dense scalar file (``.dscalar.nii``).
    sink_kwargs : :obj:`dict`
        The entities of the outputs (``desc``, ``part``, ``suffix``...).
    meta : :obj:`dict`
        Sidecar metadata of a CIFTI output, which the CIFTI metadata are added to.
    name : :obj:`str`
        The derivative and space, to name the nodes.
    n_volumes : :obj:`int`
        The number of volumes, to estimate the memory that writing the output needs.

    Returns
    -------
    The datasink.
    """
    from fmripost.workflows.maps import _as_shape_gifti
    from fmripost.workflows.surfaces import init_bold_cifti_wf, init_bold_surface_wf

    from fmripost_phase.interfaces.bids import DerivativesDataSink

    by_key = {plan.key: plan for plan in plans.spaces}
    if space_plan.kind == 'surface':
        [anat_key] = space_plan.depends_on
        surface_wf = init_bold_surface_wf(
            plan=space_plan,
            run_inputs=run_inputs,
            omp_nthreads=omp_nthreads,
            mem_gb=mem_gb,
            name=f'{name}_wf',
        )
        # The run's boilerplate describes the sampling once
        surface_wf.__desc__ = ''
        node, field = sources[anat_key]
        workflow.connect([(node, surface_wf, [(field, 'inputnode.bold_anat')])])
        out_node, out_field = surface_wf, 'outputnode.bold_gifti'
        if repetition_time is None:
            # Maps on surfaces are shape GIFTI files, as fMRIPrep names them
            out_node = pe.Node(
                niu.Function(function=_as_shape_gifti, output_names=['out_files']),
                name=f'{name}_shape_gifti',
            )
            out_field = 'out_files'
            workflow.connect([(surface_wf, out_node, [('outputnode.bold_gifti', 'in_files')])])

        ds_surface = pe.Node(
            DerivativesDataSink(hemi=['L', 'R'], **space_plan.entities, **sink_kwargs),
            name=f'ds_{name}',
            mem_gb=estimate_datasink_mem_gb(output_shape(space_plan, run_inputs, n_volumes)),
        )
        workflow.connect([(out_node, ds_surface, [(out_field, 'in_file')])])
        return ds_surface

    surface_key, volume_key = space_plan.depends_on
    surface_plan = by_key[surface_key]
    [anat_key] = surface_plan.depends_on
    cifti_wf = init_bold_cifti_wf(
        plan=space_plan,
        surface_plan=surface_plan,
        run_inputs=run_inputs,
        repetition_time=repetition_time,
        omp_nthreads=omp_nthreads,
        mem_gb=mem_gb,
        name=f'{name}_wf',
    )
    cifti_wf.__desc__ = ''
    cifti_meta = pe.Node(
        niu.Function(function=_cifti_sidecar, output_names=['meta_dict']),
        name=f'{name}_meta',
    )
    cifti_meta.inputs.meta = meta
    ds_cifti = pe.Node(
        DerivativesDataSink(**space_plan.entities, **sink_kwargs),
        name=f'ds_{name}',
        mem_gb=estimate_datasink_mem_gb(),
    )
    anat_node, anat_field = sources[anat_key]
    std_node, std_field = sources[volume_key]
    workflow.connect([
        (anat_node, cifti_wf, [(anat_field, 'inputnode.bold_anat')]),
        (std_node, cifti_wf, [(std_field, 'inputnode.bold_std')]),
        (cifti_wf, cifti_meta, [('outputnode.cifti_metadata', 'metadata_file')]),
        (cifti_wf, ds_cifti, [('outputnode.bold_cifti', 'in_file')]),
        (cifti_meta, ds_cifti, [('meta_dict', 'meta_dict')]),
    ])  # fmt:skip
    return ds_cifti


def _cifti_sidecar(metadata_file, meta):
    """Add the CIFTI metadata that fMRIPost wrote to a sidecar's metadata."""
    from json import loads
    from pathlib import Path

    return {**loads(Path(metadata_file).read_text()), **meta}


def _space_name(space_plan):
    """Name an output space in the methods boilerplate.

    >>> from fmripost.utils.planning import SpacePlan
    >>> _space_name(SpacePlan('func', {}, 'generate', 'func'))
    'the BOLD reference space'
    >>> _space_name(SpacePlan('MNI152NLin6Asym', {'res': '2'}, 'generate', 'template'))
    'MNI152NLin6Asym:res-2'
    """
    if space_plan.kind == 'func':
        return 'the BOLD reference space'

    if space_plan.kind == 'anat':
        return 'the anatomical (T1w) space'

    return space_plan.key


def _oxford_join(items):
    """Join items as an English list, with a serial (Oxford) comma.

    >>> _oxford_join(['a'])
    'a'
    >>> _oxford_join(['a', 'b'])
    'a and b'
    >>> _oxford_join(['a', 'b', 'c'])
    'a, b, and c'
    """
    items = list(items)
    if len(items) < 3:
        return ' and '.join(items)

    return f'{", ".join(items[:-1])}, and {items[-1]}'


def _aseg_transforms(space_plan, run_inputs):
    """fMRIPrep's transforms that bring its FreeSurfer segmentation into an output space.

    Returns the transforms and their inversion flags, or None without the segmentation,
    or without the transforms the space needs.
    """
    if not run_inputs.anat.get('aseg'):
        return None

    if space_plan.kind == 'func':
        # From the anatomical reference back to the BOLD reference
        if not run_inputs.coreg_chain:
            return None

        chain = list(run_inputs.coreg_chain)
        return chain, [True] * len(chain)

    chain, inverse = space_plan.anat_chain
    if chain:
        return list(chain), list(inverse)

    if space_plan.kind == 'anat':
        return ['identity'], [False]

    return None


def _clear_descriptions(workflow):
    """Clear the boilerplate of a workflow and of every workflow nested in it."""
    workflow.__desc__ = ''
    workflow.__postdesc__ = ''
    for node in workflow._graph.nodes():
        if hasattr(node, '_graph'):
            _clear_descriptions(node)


def _section(title, paragraphs):
    """A section of the boilerplate: a heading, then its paragraphs."""
    return '\n'.join([f'### {title}', '', '\n\n'.join(paragraphs), '', ''])


def _run_description(
    denoise_method,
    slice_timing,
    multiecho,
    unwrap,
    laynii,
    fieldmap=None,
    jacobian=False,
    stc_source=None,
    delta_phase=False,
    qsm=None,
    n_echoes=1,
    regression=None,
):
    """Methods boilerplate for the postprocessing of one run, in sections.

    ``slice_timing`` is the reference time of the slice-timing correction of the
    magnitude, in seconds, or ``None`` if it was not corrected.
    ``delta_phase`` is whether the temporal phase change was computed.
    ``qsm`` describes the susceptibility maps, if any were reconstructed: a dictionary
    with ``n_echoes``, ``two_pass``, ``fqsm``, ``epi_qsm`` and ``vein_mask``.
    ``n_echoes`` is the number of echoes of the run that were postprocessed.
    ``regression`` describes the phase regression, if any: a dictionary with
    ``method`` and, for ``'odr'``, ``noise_filter`` (Hz, or ``None`` if estimated from the
    phase).
    The output spaces are described by :func:`_outputs_description`.

    >>> text = _run_description(None, None, False, True, ['jolt'])
    >>> 'ROMEO' in text and 'LayNii' in text and 'svht_denoise' not in text
    True
    >>> [line for line in text.splitlines() if line.startswith('#')]
    ['### Phase data preparation', '### Phase-derived maps']
    >>> 'svht_denoise' in _run_description('svht', None, False, True, [])
    True
    >>> sdc = _run_description(None, None, False, True, ['jolt'], 'auto00000', True)
    >>> 'fieldmap auto00000' in sdc and 'Jacobian' in sdc
    True
    >>> '0.75s' in _run_description(None, 0.75, False, True, [], stc_source='sidecars')
    True
    >>> delta = _run_description(None, None, False, True, [], delta_phase=True)
    >>> 'complex division' in delta and 'chen2019phase' in delta
    True
    >>> qsm = {'n_echoes': 3, 'two_pass': True, 'fqsm': True, 'epi_qsm': True}
    >>> me = _run_description(None, None, True, True, [], qsm=qsm, n_echoes=3)
    >>> 'nonlinear fit' in me and '2D V-SHARP' in me and 'karsa2020' in me and 'EPI-QSM' in me
    True
    >>> 'Each of the 3 echoes' in me and 'phase unwrapping and the magnetic susceptibility' in me
    True
    >>> 'warpkit' in me and 'MCPC-3D-S' in me and 'over time' in me
    True
    >>> 'over time' in text and 'medic' in text
    True
    >>> [line for line in me.splitlines() if line.startswith('#')]
    ['### Phase data preparation', '### Quantitative susceptibility mapping']
    >>> qsm = {'n_echoes': 1, 'two_pass': False, 'fqsm': True, 'epi_qsm': False}
    >>> se = _run_description(None, None, False, True, [], qsm=qsm)
    >>> 'echo time' in se and 'karsa2020' not in se and 'EPI-QSM' not in se
    True
    >>> 'echoes' in se
    False
    >>> 'veins' in se
    False
    >>> qsm = {'n_echoes': 1, 'two_pass': False, 'fqsm': False, 'epi_qsm': False}
    >>> veins = _run_description(None, None, False, True, [], qsm={**qsm, 'vein_mask': True})
    >>> 'EPI-QSM was computed' in veins and 'Veins were found' in veins
    True
    >>> reg = _run_description(None, None, False, True, [], regression={'method': 'ols'})
    >>> 'with ordinary least squares' in reg and 'orthogonal' not in reg and 'Hz' not in reg
    True
    >>> odr = {'method': 'odr', 'noise_filter': None}
    >>> reg = _run_description(None, None, False, True, [], regression=odr)
    >>> 'orthogonal distance' in reg and 'respiration peak' in reg
    True
    >>> odr['noise_filter'] = 0.2
    >>> reg = _run_description(None, None, False, True, [], regression=odr)
    >>> 'above 0.2 Hz' in reg and 'respiration peak' not in reg
    True
    """
    sections = []

    # Preparation of the phase (and magnitude) data
    prep = []
    if n_echoes > 1:
        joint = (
            'the phase unwrapping and the magnetic susceptibility'
            if qsm
            else 'the phase unwrapping'
        )
        prep.append(
            f'Each of the {n_echoes} echoes of the run was processed separately, as\n'
            f'described below, except for {joint}, which used all of them.'
        )

    text = 'The raw phase data were rescaled to radians.'
    if denoise_method == 'svht':
        text += """
Thermal noise was removed with *svht_denoise* [@svht_denoise].
The magnitude and phase data were converted to real and imaginary parts, whose noise is
zero-mean Gaussian, and each part was denoised separately, without a
variance-stabilizing transform.
*svht_denoise* decomposes overlapping spherical patches of the series by singular value
decomposition, shrinks the singular values with the optimal rule of @gavish2017,
against a noise level estimated with the median estimator of @gavish2014, and averages
the overlapping patch estimates [@manjon2013].
The denoised real and imaginary parts were converted back to magnitude and phase."""

    if slice_timing is not None:
        reason = {
            'force': 'as requested with `--force slicetiming`',
            'fmriprep defaults': "following *fMRIPrep*'s default behavior",
        }.get(stc_source, 'as *fMRIPrep* had corrected the BOLD series')
        text += f"""
The magnitude data were slice-time corrected to {slice_timing:0.3g}s with *3dTshift*
from AFNI [@afni], {reason}."""

    prep.append(text)

    text = """\
To bring the data to the BOLD reference space without interpolating across phase wraps,
the magnitude and (wrapped) phase data were converted to real and imaginary parts.
These were resampled in a single interpolation step (cubic B-spline) with *nipost*,
using the head-motion transforms estimated by *fMRIPrep* [@fmriprep1; @fmriprep2]"""
    if fieldmap:
        text += f"""
and correcting susceptibility distortions with the fieldmap {fieldmap} estimated by
*fMRIPrep*, as for its preprocessed BOLD series"""
        if jacobian:
            text += """
(with Jacobian modulation, which scales the magnitude and leaves the phase
unchanged)"""

    text += ', and converted back to magnitude and phase.'
    prep.append(text)

    if unwrap and multiecho:
        prep.append("""\
The phase data of all echoes were unwrapped jointly in the BOLD reference space with
*warpkit* [@medic], volume by volume: the phase offset of each voxel was estimated from
the first two echoes (MCPC-3D-S) and removed, the echoes were unwrapped together with
ROMEO [@romeo], and each later echo was shifted by the multiple of 2π that best matched
a magnitude-weighted linear fit of the phase over echo time.
The phase was then unwrapped over time: each voxel of each volume was shifted by the
multiple of 2π that brought its first-echo phase closest to its average over the volumes
whose first-echo phase correlated with that volume above 0.98 within a brain mask, and
the later echoes were corrected against the fit again.
As the phase offset of each volume carries the thermal noise of the first two echoes, its
changes over time were then added back to every echo, so that only its circular mean over
time was removed, with the multiple of 2π that kept the first echo continuous over time.
Remaining errors over time were corrected voxel by voxel, by adding multiples of 2π:
the first echo was compared with the volume before, and each later echo with the change
over time predicted by a magnitude-weighted linear fit of the shorter echoes over echo
time, or with the volume before where that varied less: after subtracting the predicted
change, or without it if the prediction was imprecise (a circular standard deviation
above π/4).""")
    elif unwrap:
        prep.append("""\
The phase data were unwrapped in the BOLD reference space with ROMEO [@romeo], volume by
volume, guided by the magnitude data, and then over time, following *warpkit* [@medic]:
each voxel of each volume was shifted by the multiple of 2π that brought it closest to
its average over the volumes whose unwrapped phase correlated with that volume above 0.98
within the brain mask.""")

    sections.append(_section('Phase data preparation', prep))

    derived = []
    if laynii:
        names = {
            'jolt': 'the phase jolt (the L1 norm of the second spatial derivatives of the phase)',
            'jump': 'the phase jump (the L1 norm of the first spatial derivatives of the phase)',
            'laplacian': 'the spatial Laplacian of the phase (from circular differences)',
        }
        derived.append(
            'From the wrapped phase, LayNii [@laynii] was used to compute '
            f'{_oxford_join(names[d] for d in laynii)}.'
        )

    if delta_phase:
        derived.append("""\
The temporal phase change of each volume was extracted in the BOLD reference space by
complex division [@chen2016phase; @chen2018perturbation]: the angle of the ratio of
each volume to the middle steady-state volume [@chen2019phase], in radians,
wrapped to [-pi, pi].
The static phase of each voxel cancels in the ratio, and the phase change was not unwrapped.
As the phase change is only a linear signal where it does not wrap, the fraction of the
steady-state volumes of each voxel with a phase change above pi/2 in magnitude was
also computed, to identify the voxels near wrapping or dominated by noise.""")

    if derived:
        sections.append(_section('Phase-derived maps', derived))

    if regression:
        method = regression['method']
        weights = ''
        if method == 'odr':
            cutoff = regression['noise_filter']
            if cutoff is None:
                cutoff_text = (
                    '1.1 times the respiration peak of the phase (the most common peak '
                    'frequency\nacross brain voxels, from 0.25 Hz), or 0.15 Hz if the '
                    'repetition time was too long\nto resolve it, and at most 90% of the '
                    'Nyquist frequency'
                )
            else:
                cutoff_text = f'{cutoff:g} Hz'

            weights = (
                '\nTheir errors were weighted with the standard deviation of each series '
                f'above {cutoff_text}.'
            )

        sections.append(
            _section(
                'Phase regression',
                [
                    f"""\
Signal attributed to large veins was removed from the magnitude data by phase regression
[@menon2002phase; @stanley2021phase], which removes the signal related to the phase.
In each brain voxel, the magnitude and unwrapped phase were detrended with Legendre
polynomials (of order 1 + the duration in seconds / 150, rounded), and a line was fitted
to them with {REGRESSION_METHODS[method]}.{weights}
The fitted magnitude was subtracted from the magnitude data, which kept their mean and
slow trends. Non-steady-state volumes were left out of the fit."""
                ],
            )
        )

    if qsm:
        sections.append(_section('Quantitative susceptibility mapping', _qsm_description(**qsm)))

    return '\n' + ''.join(sections)


def _outputs_description(spaces, fieldmap=None, delta_phase=False, surfaces=False):
    """Methods boilerplate of the output spaces of one run.

    >>> out = _outputs_description(['the BOLD reference space'])
    >>> out.split('\\n\\n')[0].strip(), 'interpolation' in out
    ('### Output spaces', False)
    >>> 'head-motion,\\ncoregistration' in _outputs_description(['T1w'])
    True
    >>> 'computed in each' in _outputs_description(['T1w'], delta_phase=True)
    True
    >>> 'Workbench' in _outputs_description(['fsLR:den-32k'], surfaces=True)
    True
    >>> _outputs_description([])
    ''
    """
    if not spaces:
        return ''

    text = f'The derivatives were written in {_oxford_join(spaces)}.'
    if any(space != 'the BOLD reference space' for space in spaces):
        sdc = ', susceptibility distortion correction,' if fieldmap else ','
        text += f"""
Derivatives computed from the data before head-motion correction were resampled to each
space in a single interpolation step with *nipost*, combining the head-motion{sdc}
coregistration, and spatial normalization transforms estimated by *fMRIPrep*, as each
space requires; derivatives computed in the BOLD reference space were resampled from
there with the coregistration and spatial normalization transforms."""
        if delta_phase:
            text += """
The phase change, which wraps, was not interpolated: it was computed in each
space from the real and imaginary parts, resampled there in a single interpolation step."""

        if fieldmap:
            text += """
The phase-derived maps were not modulated by the Jacobian of the distortion,
as they do not measure signal intensity."""

    if surfaces:
        text += """
Derivatives on surfaces and in CIFTI were sampled from the derivatives in the anatomical
reference with *Connectome Workbench*, using *fMRIPrep*'s surfaces and registration
spheres, as *fMRIPrep* samples its BOLD series."""
        if delta_phase:
            text += """
The phase change was not sampled, as it wraps."""

    return '\n' + _section('Output spaces', [text])


def _qsm_description(
    n_echoes,
    two_pass,
    fqsm,
    epi_qsm,
    vein_mask=False,
    fieldmap=False,
    fd_thresh=None,
):
    """Methods boilerplate of the susceptibility maps (fQSM and EPI-QSM), by paragraph."""
    field = """\
Magnetic susceptibility was reconstructed from every volume, in the native space of the run
(before head-motion correction), following @kiersnowski2025, with *QSMxT* [@qsmxt]."""
    if n_echoes > 1:
        field += f"""
A field map and its noise map were estimated from the raw magnitude and phase data of the
{n_echoes} echoes by a nonlinear fit of the complex data [@liu2013nonlinear], with
Laplacian phase unwrapping [@schofield2003]."""
    else:
        field += """
A field map was estimated from the raw phase data by Laplacian phase unwrapping
[@schofield2003], divided by the echo time, with the inverse of the magnitude as its
noise map."""

    background = """\
The background field was removed with 2D V-SHARP in the slice planes, which also removes
phase offsets that change from slice to slice, then 3D V-SHARP [@li2011vsharp;
@wei2017joint], with kernel radii up to 20 mm, and projection onto dipole fields
[@liu2011pdf]."""

    if fieldmap:
        mask = """\
*fMRIPrep*'s brain mask was brought back onto the grid of the raw data, with their
susceptibility distortions, by inverting the mapping of its distortion correction,
and eroded by one voxel."""
    else:
        mask = """\
*fMRIPrep*'s brain mask was resampled onto the grid of the raw data, and eroded by
one voxel."""

    mask += """
It was moved with the head into each volume with the inverse of its head-motion transform,
and restricted to the voxels whose inverse noise was at least its mean over the field of
view, and whose local field gradient was at most 13 standard deviations above its
geometric mean [@kiersnowski2025]."""

    inversion = """\
The susceptibility was computed by nonlinear total variation (FANSI; @milovic2018fansi),
with a regularization parameter of 2e-4 and unit weights."""
    if two_pass:
        inversion += """
With two-pass masking [@karsa2020], the voxels left out of the mask were filled from a
second inversion, with the holes of the mask filled."""

    inversion += """
The susceptibility, in ppm, was not referenced to any region."""
    paragraphs = [field, background, mask, inversion]

    if epi_qsm or vein_mask:
        what = 'Besides the susceptibility series (fQSM), ' if fqsm else ''
        text = f"""\
{what}EPI-QSM was computed in each output space as the
temporal 10% trimmed mean of the susceptibility of the steady-state volumes (leaving out
the lowest and highest 10% of the values of each voxel), in each voxel over the volumes
whose mask (resampled with the series) contained it, and only in the voxels within at
least half of the volume masks."""
        if fd_thresh is not None:
            text += f"""
Volumes with a framewise displacement [@power_fd_dvars] above {fd_thresh} mm were left out
of the average."""

        paragraphs.append(text)

    if vein_mask:
        paragraphs.append(f"""\
Veins were found in the EPI-QSM map of each volume output space, as focal increases of the
susceptibility: a local linear fit of the map (with Gaussian weights, standard deviation:
{VEIN_BACKGROUND_SIGMA:g} mm) was subtracted, and the voxels with a robust z-score (from
the median absolute deviation) above {VEIN_THRESHOLD:g} were kept, without the iron-rich
deep gray matter (caudate, putamen, pallidum, accumbens, and ventral diencephalon) where
*fMRIPrep*'s FreeSurfer segmentation was available.""")

    return paragraphs


def _prefix(subid):
    return subid if subid.startswith('sub-') else f'sub-{subid}'


def _run_respiration(metadata):
    """Whether the respiratory waveform can be estimated from the phase, slice by slice.

    It needs ``SliceTiming`` and multiband data: a ``MultibandAccelerationFactor``
    above 1 or, without that field, fewer distinct slice times than slices.

    >>> _run_respiration({'SliceTiming': [0, 0.5, 0, 0.5], 'MultibandAccelerationFactor': 2})
    True
    >>> _run_respiration({'SliceTiming': [0, 0.5, 0, 0.5]})
    True
    >>> _run_respiration({'SliceTiming': [0, 0.25, 0.5, 0.75]})
    False
    >>> _run_respiration({'MultibandAccelerationFactor': 4})
    False
    """
    slice_timing = metadata.get('SliceTiming')
    if not slice_timing:
        return False

    if 'MultibandAccelerationFactor' in metadata:
        return metadata['MultibandAccelerationFactor'] > 1

    return len({round(float(t), 4) for t in slice_timing}) < len(slice_timing)
