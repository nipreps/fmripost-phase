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
.. autofunction:: init_single_run_wf

"""

import os
import sys
from copy import deepcopy

import yaml
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from packaging.version import Version

from fmripost_phase import config
from fmripost_phase.utils.utils import _get_wf_name, clean_datasinks, update_dict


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
    3.  Loop over runs. Each echo of a multi-echo run is postprocessed separately.
    4.  Collect each run's associated files.
        -   Transform(s) to standard spaces
        -   Confounds file
    5.  Run phase processing steps.
    6.  Warp phase derivatives to requested output spaces.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.bids import BIDSInfo
    from niworkflows.interfaces.nilearn import NILEARN_VERSION

    from fmripost_phase.interfaces.bids import DerivativesDataSink
    from fmripost_phase.interfaces.reportlets import AboutSummary, SubjectSummary
    from fmripost_phase.utils.bids import drop_echo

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
(https://fmripost_phase.readthedocs.io/en/latest/workflows.html).


### Copyright Waiver

The above boilerplate text was automatically generated by fMRIPost-Phase
with the express intention that users should copy and paste this
text into their manuscripts *unchanged*.
It is released under the
[CC0](https://creativecommons.org/publicdomain/zero/1.0/) license.

### References

"""
    subject_data = collect_bold_files(subject_id)

    # Make sure we always go through these two checks
    if not subject_data['bold']:
        task_id = config.execution.task_id
        raise RuntimeError(
            f'No BOLD images found for participant {subject_id} and '
            f'task {task_id if task_id else "<all>"}. '
            'All workflows require BOLD images. '
            f'Please check your BIDS filters: {config.execution.bids_filters}.'
        )

    config.loggers.workflow.info(
        f'Collected subject data:\n{yaml.dump(subject_data, default_flow_style=False, indent=4)}',
    )

    bids_info = pe.Node(
        BIDSInfo(
            bids_dir=config.execution.bids_dir,
            bids_validate=False,
            in_file=subject_data['bold'][0],
        ),
        name='bids_info',
    )

    summary = pe.Node(
        SubjectSummary(
            bold=subject_data['bold'],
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
            source_file=drop_echo(subject_data['bold'][0]),
            base_directory=config.execution.output_dir,
            desc='summary',
            datatype='figures',
        ),
        name='ds_report_summary',
        run_without_submitting=True,
    )
    workflow.connect([(summary, ds_report_summary, [('out_report', 'in_file')])])

    ds_report_about = pe.Node(
        DerivativesDataSink(
            source_file=drop_echo(subject_data['bold'][0]),
            base_directory=config.execution.output_dir,
            desc='about',
            datatype='figures',
        ),
        name='ds_report_about',
        run_without_submitting=True,
    )
    workflow.connect([(about, ds_report_about, [('out_report', 'in_file')])])

    # Append the functional section to the existing anatomical excerpt
    # That way we do not need to stream down the number of bold datasets
    func_pre_desc = f"""
Functional data postprocessing

: For each of the {len(subject_data['bold'])} BOLD runs found per subject
(across all tasks and sessions), the following postprocessing was performed.
"""
    workflow.__desc__ += func_pre_desc

    for bold_file in subject_data['bold']:
        single_run_wf = init_single_run_wf(bold_file)
        workflow.add_nodes([single_run_wf])

    return clean_datasinks(workflow)


def bold_filters(subject_id: str) -> dict:
    """Build the BIDS filters that select a subject's BOLD runs.

    ``--bids-filter-file`` filters are combined with the subject and, when given,
    ``--task-id``. If both set the task, ``--task-id`` wins, so the command line
    can narrow a shared filter file without editing it.
    The filters in the configuration are not modified.
    """
    filters = {**(config.execution.bids_filters or {}), 'subject': subject_id}
    task_id = config.execution.task_id
    if task_id:
        if filters.get('task') not in (None, task_id):
            config.loggers.workflow.warning(
                f'--task-id {task_id!r} overrides the task filter in --bids-filter-file '
                f'({filters["task"]!r}).'
            )

        filters['task'] = task_id

    return filters


def collect_bold_files(subject_id: str) -> dict:
    """Collect the BOLD runs of a subject to postprocess.

    There is one run per raw magnitude BOLD file, restricted by :func:`bold_filters`.
    Each echo of a multi-echo run is postprocessed on its own.

    Returns the collected data, with the list of BOLD runs under the ``'bold'`` key.
    """
    from bids.utils import listify

    from fmripost_phase.utils.bids import collect_derivatives

    config.loggers.workflow.info('Raw+derivatives workflow mode enabled')
    subject_data = collect_derivatives(
        raw_dataset=config.execution.layout,
        derivatives_dataset=None,
        entities=bold_filters(subject_id),
        fieldmap_id=None,
        allow_multiple=True,
        spaces=None,
    )
    subject_data['bold'] = sorted(listify(subject_data['bold_magnitude_raw'] or []))
    return subject_data


def init_single_run_wf(bold_file):
    """Set up a single-run workflow for fMRIPost-Phase."""
    from bids.layout import parse_file_entities
    from bids.utils import listify
    from fmriprep.utils.bids import dismiss_echo
    from fmriprep.utils.misc import estimate_bold_mem_usage
    from fmriprep.workflows.bold.apply import init_bold_volumetric_resample_wf
    from fmriprep.workflows.bold.stc import init_bold_stc_wf
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.header import ValidateImage
    from smriprep.workflows.outputs import init_template_iterator_wf

    from fmripost_phase.interfaces.bids import DerivativesDataSink
    from fmripost_phase.interfaces.complex import CartesianToPolar, PolarToCartesian, Scale2Radians
    from fmripost_phase.interfaces.laynii import LayNiiPhaseJolt, LayNiiPhaseLaplacian
    from fmripost_phase.interfaces.misc import DictToJSON
    from fmripost_phase.interfaces.warpkit import ROMEOUnwrap, WarpkitUnwrap
    from fmripost_phase.utils.bids import (
        bids_uri,
        check_output_spaces,
        collect_derivatives,
        run_entities,
    )
    from fmripost_phase.workflows.confounds import init_bold_confs_wf, init_carpetplot_wf
    from fmripost_phase.workflows.denoising import init_svht_wf
    from fmripost_phase.workflows.regression import init_phase_regression_wf

    spaces = config.workflow.spaces
    nonstd_spaces = set(spaces.get_nonstandard())
    freesurfer_spaces = set(spaces.get_fs_spaces())
    omp_nthreads = config.nipype.omp_nthreads

    workflow = Workflow(name=_get_wf_name(bold_file, 'single_run'))
    workflow.__desc__ = ''

    bold_metadata = config.execution.layout.get_metadata(bold_file)
    mem_gb = estimate_bold_mem_usage(bold_file)[1]
    multiecho = isinstance(bold_file, list)  # XXX: This won't work

    # Only the entities that identify the run, so neither entities of other runs
    # nor those of this file (e.g., part-mag) leak into derivative queries.
    # The raw data are selected by echo too, since each echo is postprocessed on its own.
    entities = run_entities(bold_file)
    raw_entities = {**entities, 'echo': parse_file_entities(bold_file).get('echo')}

    # Collect raw magnitude and phase data
    functional_cache = collect_derivatives(
        raw_dataset=config.execution.layout,
        derivatives_dataset=None,
        entities=raw_entities,
        fieldmap_id=None,
        allow_multiple=False,
        spaces=None,
    )
    # Collect native-space derivatives and transforms
    for deriv_dir in config.execution.derivatives.values():
        functional_cache = update_dict(
            functional_cache,
            collect_derivatives(
                raw_dataset=None,
                derivatives_dataset=deriv_dir,
                entities=entities,
                fieldmap_id=None,
                allow_multiple=False,
                spaces=spaces,
            ),
        )

    check_output_spaces(functional_cache)

    # fMRIPrep's fieldmap, if it corrected the run's distortions with one
    fieldmap = _find_fieldmap(
        functional_cache['boldref2fmap'],
        subject=entities['subject'],
        session=entities.get('session'),
    )
    fmapid = fieldmap['id'] if fieldmap else None
    if fieldmap:
        functional_cache['fmap_coeff'] = fieldmap['coeffs']
        config.loggers.workflow.info(
            f'Distortions will be corrected with fMRIPrep fieldmap {fmapid} '
            'when resampling to anatomical and standard spaces.'
        )

    config.loggers.workflow.info(
        (
            f'Collected run data for {os.path.basename(bold_file)}:\n'
            f'{yaml.dump(dict(functional_cache), default_flow_style=False, indent=4)}'
        ),
    )

    if not functional_cache['bold_phase_raw']:
        raise ValueError(f'No phase data found for {bold_file}.')

    for required in ('bold_hmc', 'bold_mask_native', 'bold_boldref'):
        if not functional_cache[required]:
            raise ValueError(f'No {required} derivative found for {bold_file}.')

    if config.workflow.dummy_scans is not None:
        skip_vols = config.workflow.dummy_scans
    else:
        if not functional_cache['bold_confounds']:
            raise ValueError(
                'No confounds detected. '
                'Automatic dummy scan detection cannot be performed. '
                'Please set the `--dummy-scans` flag explicitly.'
            )

        skip_vols = get_nss(functional_cache['bold_confounds'])

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                # raw data
                'magnitude_raw',
                'phase_raw',
                # confounds
                'confounds',
                # transforms to boldref
                'hmc',
                'boldref2fmap',
                'bold_mask',
                'boldref',
                'boldref2anat_xfm',
                # field map
                'fmap_coeff',
                # anatomical data
                'anat_preproc',
                'anat_mask',
                'mni2009c2anat_xfm',
            ],
        ),
        name='inputnode',
    )
    inputnode.inputs.magnitude_raw = functional_cache['bold_magnitude_raw']
    inputnode.inputs.phase_raw = functional_cache['bold_phase_raw']
    inputnode.inputs.confounds = functional_cache['bold_confounds']
    inputnode.inputs.hmc = functional_cache['bold_hmc']
    inputnode.inputs.boldref2fmap = functional_cache['boldref2fmap']
    if fieldmap:
        inputnode.inputs.fmap_coeff = fieldmap['coeffs']
    inputnode.inputs.bold_mask = functional_cache['bold_mask_native']
    inputnode.inputs.boldref = functional_cache['bold_boldref']
    inputnode.inputs.boldref2anat_xfm = functional_cache['boldref2anat']
    inputnode.inputs.anat_preproc = functional_cache['anat_preproc']
    inputnode.inputs.anat_mask = functional_cache['anat_mask']
    inputnode.inputs.mni2009c2anat_xfm = functional_cache['mni2009c2anat_xfm']

    def _init_resample_wf(name, *, motion_correct, target, intensity=False):
        """Resample a series from the run's native or boldref space to a target space.

        ``motion_correct`` applies the head-motion transforms, for series that have not
        been motion corrected yet. ``target`` is ``'boldref'``, ``'anat'`` or ``'std'``;
        for ``'std'``, the caller connects the template iterator's outputs.

        Resampling to ``'anat'`` and ``'std'`` also corrects distortions with fMRIPrep's
        fieldmap, if it used one, because fMRIPrep registered its distortion-corrected
        BOLD reference to the anatomical image. Resampling to ``'boldref'`` does not,
        so the magnitude and phase stay aligned with each other in the distorted space.
        Only ``intensity`` series (magnitude-like, not phase-derived) are modulated by
        the Jacobian of the distortion, and only when fMRIPrep would have done so.
        """
        sdc = bool(fmapid) and target in ('anat', 'std')
        resample_wf = init_bold_volumetric_resample_wf(
            metadata=bold_metadata,
            mem_gb=mem_gb,
            jacobian=sdc and intensity and fieldmap['jacobian'],
            fieldmap_id=fmapid if sdc else None,
            omp_nthreads=omp_nthreads,
            name=name,
        )
        connections = [('bold_mask', 'inputnode.run_boldref')]
        if motion_correct:
            connections.append(('hmc', 'inputnode.motion_xfm'))

        if sdc:
            connections += [
                ('boldref2fmap', 'inputnode.run2fmap_xfm'),
                ('fmap_coeff', 'inputnode.fmap_coeff'),
            ]

        if target == 'boldref':
            connections.append(('bold_mask', 'inputnode.target_ref_file'))
        elif target == 'anat':
            # As in fMRIPrep, keep the BOLD resolution in anat space,
            # rather than resampling the series onto the (much finer) anatomical grid.
            resample_wf.inputs.inputnode.resolution = 'native'
            connections += [
                ('boldref2anat_xfm', 'inputnode.template2anat_xfm'),
                ('anat_preproc', 'inputnode.target_ref_file'),
                ('anat_mask', 'inputnode.target_mask'),
            ]
        elif target == 'std':
            connections.append(('boldref2anat_xfm', 'inputnode.template2anat_xfm'))
        else:
            raise ValueError(f'Unknown target space: {target}')

        workflow.connect([(inputnode, resample_wf, connections)])
        return resample_wf

    validate_bold = pe.Node(
        ValidateImage(),
        name='validate_bold',
    )
    workflow.connect([(inputnode, validate_bold, [('magnitude_raw', 'in_file')])])

    # Rescale phase data to radians (-pi to pi)
    phase_to_radians = pe.Node(
        Scale2Radians(scale='pi'),
        name='phase_to_radians',
    )
    workflow.connect([(inputnode, phase_to_radians, [('phase_raw', 'in_file')])])

    denoise_buffer = pe.Node(
        niu.IdentityInterface(fields=['magnitude', 'phase']),
        name='denoise_buffer',
    )
    if config.workflow.thermal_denoise_method == 'svht':
        # Remove thermal noise from the real and imaginary parts with svht_denoise
        denoise_wf = init_svht_wf(
            mem_gb=mem_gb['largemem'],
            name='denoise_wf',
        )
        workflow.connect([
            (validate_bold, denoise_wf, [('out_file', 'inputnode.magnitude')]),
            (phase_to_radians, denoise_wf, [('out_file', 'inputnode.phase')]),
            (denoise_wf, denoise_buffer, [
                ('outputnode.magnitude', 'magnitude'),
                ('outputnode.phase', 'phase'),
            ]),
        ])  # fmt:skip
    else:
        workflow.connect([
            (validate_bold, denoise_buffer, [('out_file', 'magnitude')]),
            (phase_to_radians, denoise_buffer, [('out_file', 'phase')]),
        ])  # fmt:skip

    # Apply slice timing correction, if requested
    stc_buffer = pe.Node(
        niu.IdentityInterface(fields=['bold_file']),
        name='stc_buffer',
    )
    run_stc = ('SliceTiming' in bold_metadata) and 'slicetiming' not in config.workflow.ignore
    if run_stc:
        mag_stc_wf = init_bold_stc_wf(
            mem_gb=mem_gb,
            metadata=bold_metadata,
            name='mag_stc_wf',
        )
        mag_stc_wf.inputs.inputnode.skip_vols = skip_vols
        workflow.connect([
            (denoise_buffer, mag_stc_wf, [('magnitude', 'inputnode.bold_file')]),
            (mag_stc_wf, stc_buffer, [('outputnode.stc_file', 'bold_file')]),
        ])  # fmt:skip
    else:
        workflow.connect([(denoise_buffer, stc_buffer, [('magnitude', 'bold_file')])])

    # The non-steady-state volumes are kept, as in fMRIPrep's outputs,
    # so the series match the head-motion transforms and the confounds,
    # and the number of non-steady-state volumes is passed to the steps that skip them.

    def _init_unwrap(suffix, phase_from, magnitude_from):
        """Unwrap the phase in space with warpkit (multi-echo) or ROMEO (single-echo).

        ``phase_from`` and ``magnitude_from`` are (node, field) pairs of the wrapped phase
        (in radians, -pi to pi) and the magnitude to guide the unwrapping.
        """
        if multiecho:
            # Rescale phase to 0 to 2*pi before unwrapping
            phase_to_radians2 = pe.Node(
                Scale2Radians(scale='2pi'),
                name=f'phase_to_radians2{suffix}',
            )
            workflow.connect([(phase_from[0], phase_to_radians2, [(phase_from[1], 'in_file')])])

            # Convert metadata dictionaries to JSON files
            metadata_to_jsons = pe.Node(
                DictToJSON(),
                name=f'metadata_to_jsons{suffix}',
            )
            metadata_to_jsons.inputs.in_dicts = bold_metadata

            unwrap = pe.Node(
                WarpkitUnwrap(
                    noise_frames=0,
                    debug=False,
                    n_cpus=config.nipype.omp_nthreads,
                ),
                name=f'unwrap_phase{suffix}',
                n_procs=config.nipype.omp_nthreads,
            )
            workflow.connect([
                (phase_to_radians2, unwrap, [('out_file', 'phase')]),
                (metadata_to_jsons, unwrap, [('json_files', 'metadata')]),
            ])  # fmt:skip
        else:
            # ROMEO uses data in radians (-pi to pi)
            unwrap = pe.Node(
                ROMEOUnwrap(
                    no_scale=True,
                    echo_times=bold_metadata['EchoTime'] * 1000,
                    mask='nomask',
                ),
                name=f'unwrap_phase{suffix}',
            )
            workflow.connect([(phase_from[0], unwrap, [(phase_from[1], 'phase')])])

        workflow.connect([(magnitude_from[0], unwrap, [(magnitude_from[1], 'magnitude')])])
        return unwrap

    # Warp to boldref space (motion correction). The phase wraps, so interpolating it
    # directly would blend values across 2*pi jumps. Instead, the magnitude and the
    # wrapped phase are converted to real and imaginary parts, which vary smoothly in
    # space, these are resampled, and the result is converted back to magnitude and phase.
    # Both series go through the same transforms (head motion only, no slice timing
    # correction or fieldmap), so HighCor can correlate them voxel by voxel.
    to_cartesian = pe.Node(
        PolarToCartesian(),
        name='to_cartesian',
        mem_gb=mem_gb['filesize'] * 4,
    )
    workflow.connect([
        (denoise_buffer, to_cartesian, [
            ('magnitude', 'magnitude'),
            ('phase', 'phase'),
        ]),
    ])  # fmt:skip

    real_boldref_wf = _init_resample_wf(
        'real_boldref_wf',
        motion_correct=True,
        target='boldref',
    )
    imaginary_boldref_wf = _init_resample_wf(
        'imaginary_boldref_wf',
        motion_correct=True,
        target='boldref',
    )
    to_polar = pe.Node(
        CartesianToPolar(),
        name='to_polar',
        mem_gb=mem_gb['filesize'] * 4,
    )
    workflow.connect([
        (to_cartesian, real_boldref_wf, [('real', 'inputnode.bold_file')]),
        (to_cartesian, imaginary_boldref_wf, [('imaginary', 'inputnode.bold_file')]),
        (real_boldref_wf, to_polar, [('outputnode.bold_file', 'real')]),
        (imaginary_boldref_wf, to_polar, [('outputnode.bold_file', 'imaginary')]),
    ])  # fmt:skip

    # Unwrap the resampled phase in space, in boldref space
    unwrap_boldref = _init_unwrap(
        '_boldref',
        phase_from=(to_polar, 'phase'),
        magnitude_from=(to_polar, 'magnitude'),
    )
    if config.workflow.unwrap_phase:
        # Unwrap the phase in the run's native space too, for the native-space derivative
        unwrap_phase = _init_unwrap(
            '',
            phase_from=(denoise_buffer, 'phase'),
            magnitude_from=(stc_buffer, 'bold_file'),
        )

    # XXX: Maybe move these derivatives to a separate workflow.
    if config.workflow.retroicor:
        # Run RETROICOR on the magnitude and phase data
        # After rescaling + unwrapping
        # TODO: Load physio data
        raise NotImplementedError('RETROICOR is not yet implemented.')

    if config.workflow.regression_method:
        # Warp magnitude data to BOLD reference space
        mag_boldref_wf = _init_resample_wf(
            'mag_boldref_wf',
            motion_correct=True,
            target='boldref',
        )
        workflow.connect([(stc_buffer, mag_boldref_wf, [('bold_file', 'inputnode.bold_file')])])

        # Now denoise the BOLD data using phase regression
        phase_regression_wf = init_phase_regression_wf(
            name_source=bold_file,
            metadata=bold_metadata,
        )
        workflow.connect([
            (inputnode, phase_regression_wf, [('bold_mask', 'inputnode.bold_mask')]),
            (unwrap_boldref, phase_regression_wf, [('unwrapped', 'inputnode.phase')]),
            (mag_boldref_wf, phase_regression_wf, [
                ('outputnode.bold_file', 'inputnode.magnitude'),
            ]),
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
        workflow.connect([(denoise_buffer, calc_jolt, [('phase', 'in_file')])])

    if config.workflow.jump:
        # Calculate phase jump
        calc_jump = pe.Node(
            LayNiiPhaseJolt(phase_jump=True),
            name='calc_jump',
            mem_gb=laynii_mem_gb,
        )
        workflow.connect([(denoise_buffer, calc_jump, [('phase', 'in_file')])])

    if config.workflow.laplacian:
        # Run Laplacian
        calc_laplacian = pe.Node(
            LayNiiPhaseLaplacian(),
            name='calc_laplacian',
            mem_gb=laynii_mem_gb,
        )
        workflow.connect([(denoise_buffer, calc_laplacian, [('phase', 'in_file')])])

    if config.workflow.gift_dimensionality != 0:
        # Run GIFT ICA
        raise NotImplementedError('GIFT ICA is not yet implemented.')

    # Estimate respiration from the phase, slice by slice. This needs the slice times,
    # and is meant for multiband data, whose many slice groups per TR sample breathing
    # well above the TR's Nyquist rate.
    respiration = bool(config.workflow.respiration)
    if respiration and not _run_respiration(bold_metadata):
        config.loggers.workflow.warning(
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
        ]),
        (unwrap_boldref, bold_confounds_wf, [('unwrapped', 'inputnode.phase')]),
        (to_polar, bold_confounds_wf, [('magnitude', 'inputnode.magnitude')]),
        (denoise_buffer, bold_confounds_wf, [
            ('magnitude', 'inputnode.magnitude_native'),
            ('phase', 'inputnode.phase_native'),
        ]),
    ])  # fmt:skip

    ds_confounds = pe.Node(
        DerivativesDataSink(
            desc='confounds',
            suffix='timeseries',
            extension='.tsv',
            dismiss_entities=dismiss_echo(),
        ),
        name='ds_confounds',
        run_without_submitting=True,
        mem_gb=config.DEFAULT_MEMORY_MIN_GB,
    )
    workflow.connect([
        (bold_confounds_wf, ds_confounds, [
            ('outputnode.confounds_file', 'in_file'),
            ('outputnode.confounds_metadata', 'meta_dict'),
        ]),
    ])  # fmt:skip

    # Derivatives in the run's native space (before head-motion correction)
    # and in boldref space (after head-motion correction)
    native_buffer = pe.Node(
        niu.IdentityInterface(
            fields=[
                'jolt',
                'jump',
                'laplacian',
                'unwrapped',
            ],
        ),
        name='native_buffer',
    )
    boldref_buffer = pe.Node(
        niu.IdentityInterface(
            fields=[
                'jolt',
                'jump',
                'laplacian',
                'phaseDenoised',
                'phaseNoise',
                'unwrapped',
            ],
        ),
        name='boldref_buffer',
    )
    native_derivatives = []
    boldref_derivatives = []
    derivative_metadata = {}
    derivative_nodes = {}
    if config.workflow.jolt:
        derivative_nodes['jolt'] = calc_jolt
        derivative_metadata['jolt'] = {
            'part': 'phase',
            'suffix': 'bold',
        }

    if config.workflow.jump:
        derivative_nodes['jump'] = calc_jump
        derivative_metadata['jump'] = {
            'part': 'phase',
            'suffix': 'bold',
        }

    if config.workflow.laplacian:
        derivative_nodes['laplacian'] = calc_laplacian
        derivative_metadata['laplacian'] = {
            'part': 'phase',
            'suffix': 'bold',
        }

    for derivative, node in derivative_nodes.items():
        native_derivatives.append(derivative)
        boldref_derivatives.append(derivative)
        deriv_boldref_wf = _init_resample_wf(
            f'{derivative}_boldref_wf',
            motion_correct=True,
            target='boldref',
        )
        workflow.connect([
            (node, native_buffer, [('out_file', derivative)]),
            (node, deriv_boldref_wf, [('out_file', 'inputnode.bold_file')]),
            (deriv_boldref_wf, boldref_buffer, [('outputnode.bold_file', derivative)]),
        ])  # fmt:skip

    if config.workflow.regression_method:
        boldref_derivatives.append('phaseDenoised')
        boldref_derivatives.append('phaseNoise')
        derivative_metadata['phaseDenoised'] = {
            'part': 'mag',
            'suffix': 'bold',
        }
        derivative_metadata['phaseNoise'] = {
            'part': 'phase',
            'suffix': 'bold',
        }
        workflow.connect([
            (phase_regression_wf, boldref_buffer, [
                ('outputnode.denoised_magnitude', 'phaseDenoised'),
                ('outputnode.phase', 'phaseNoise'),
            ]),
        ])  # fmt:skip

    if config.workflow.unwrap_phase:
        native_derivatives.append('unwrapped')
        boldref_derivatives.append('unwrapped')
        derivative_metadata['unwrapped'] = {
            'part': 'phase',
            'suffix': 'bold',
        }
        workflow.connect([
            (unwrap_phase, native_buffer, [('unwrapped', 'unwrapped')]),
            (unwrap_boldref, boldref_buffer, [('unwrapped', 'unwrapped')]),
        ])  # fmt:skip

    # Sidecar metadata of the derivatives, with the files they derive from as BIDS URIs.
    # The resampled series add the transforms used to reach each space.
    dataset_links = getattr(config.execution, 'dataset_links', None) or {}

    def _uris(*keys):
        return [
            bids_uri(path, dataset_links)
            for key in keys
            for path in listify(functional_cache.get(key) or [])
        ]

    sidecar_base = {
        'RepetitionTime': bold_metadata['RepetitionTime'],
        'EchoTime': bold_metadata.get('EchoTime'),
        'TaskName': bold_metadata.get('TaskName', entities.get('task')),
        'SliceTimingCorrected': False,
    }
    sidecar_base = {key: value for key, value in sidecar_base.items() if value is not None}
    derivative_sidecars = {
        'unwrapped': {
            'Description': (
                'Phase unwrapped in space with ROMEO, in radians, '
                'from the wrapped phase and the magnitude.'
            ),
            'Units': 'rad',
        },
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
        'phaseDenoised': {
            'Description': 'Magnitude data denoised by regression of the phase data.',
            'Units': 'arbitrary',
        },
        'phaseNoise': {
            'Description': 'Phase-derived noise fitted to the magnitude data.',
            'Units': 'arbitrary',
        },
    }
    raw_sources = ['bold_phase_raw']
    if config.workflow.unwrap_phase or config.workflow.regression_method:
        raw_sources.append('bold_magnitude_raw')

    def _sidecar(derivative, *transform_keys):
        if fmapid and 'boldref2anat' in transform_keys:
            transform_keys = (*transform_keys, 'boldref2fmap', 'fmap_coeff')

        return {
            **derivative_sidecars[derivative],
            **sidecar_base,
            'Sources': _uris(*raw_sources, 'bold_hmc', *transform_keys),
        }

    for boldref_derivative in boldref_derivatives:
        # Carpet plot
        deriv_carpetplot_wf = init_carpetplot_wf(
            mem_gb=mem_gb['resampled'],
            metadata=bold_metadata,
            cifti_output=config.workflow.cifti_output,
            name=f'{boldref_derivative}_carpet_wf',
        )
        deriv_carpetplot_wf.inputs.inputnode.desc = f'{boldref_derivative}Carpetplot'
        deriv_carpetplot_wf.inputs.inputnode.dummy_scans = skip_vols
        workflow.connect([
            (inputnode, deriv_carpetplot_wf, [
                ('bold_mask', 'inputnode.bold_mask'),
                ('boldref2anat_xfm', 'inputnode.boldref2anat_xfm'),
                ('mni2009c2anat_xfm', 'inputnode.std2anat_xfm'),
                # fMRIPrep's confounds, for the motion traces
                ('confounds', 'inputnode.confounds_file'),
            ]),
            (boldref_buffer, deriv_carpetplot_wf, [(boldref_derivative, 'inputnode.bold')]),
        ])  # fmt:skip

    if nonstd_spaces.intersection(('func', 'run', 'bold', 'boldref', 'sbref')):
        # Write out derivatives that are already in boldref space
        for boldref_derivative in boldref_derivatives:
            ds_deriv_boldref = pe.Node(
                DerivativesDataSink(
                    desc=boldref_derivative,
                    compress=True,
                    meta_dict=_sidecar(boldref_derivative),
                    **derivative_metadata[boldref_derivative],
                ),
                name=f'ds_{boldref_derivative}_boldref',
            )
            workflow.connect([
                (boldref_buffer, ds_deriv_boldref, [(boldref_derivative, 'in_file')]),
            ])  # fmt:skip

    from_boldref = sorted(set(boldref_derivatives) - set(native_derivatives))
    if nonstd_spaces.intersection(('anat', 'T1w')):
        # Warp derivatives from native space to anat space in one shot
        for native_derivative in native_derivatives:
            native_anat_wf = _init_resample_wf(
                f'{native_derivative}_anat_wf',
                motion_correct=True,
                target='anat',
                intensity=derivative_metadata[native_derivative]['part'] == 'mag',
            )
            workflow.connect([
                (native_buffer, native_anat_wf, [(native_derivative, 'inputnode.bold_file')]),
            ])  # fmt:skip

            ds_deriv_anat = pe.Node(
                DerivativesDataSink(
                    desc=native_derivative,
                    space='T1w',
                    compress=True,
                    meta_dict=_sidecar(native_derivative, 'boldref2anat'),
                    **derivative_metadata[native_derivative],
                ),
                name=f'ds_{native_derivative}_anat',
            )
            workflow.connect([
                (native_anat_wf, ds_deriv_anat, [('outputnode.bold_file', 'in_file')]),
            ])  # fmt:skip

        # For derivatives that are only available in boldref space, warp them to anat space
        for boldref_derivative in from_boldref:
            boldref_anat_wf = _init_resample_wf(
                f'{boldref_derivative}_anat_wf',
                motion_correct=False,
                target='anat',
                intensity=derivative_metadata[boldref_derivative]['part'] == 'mag',
            )
            workflow.connect([
                (boldref_buffer, boldref_anat_wf, [(boldref_derivative, 'inputnode.bold_file')]),
            ])  # fmt:skip

            ds_deriv_anat = pe.Node(
                DerivativesDataSink(
                    desc=boldref_derivative,
                    space='T1w',
                    compress=True,
                    meta_dict=_sidecar(boldref_derivative, 'boldref2anat'),
                    **derivative_metadata[boldref_derivative],
                ),
                name=f'ds_{boldref_derivative}_anat',
            )
            workflow.connect([
                (boldref_anat_wf, ds_deriv_anat, [('outputnode.bold_file', 'in_file')]),
            ])  # fmt:skip

    if spaces.cached.get_spaces(nonstandard=False, dim=(3,)) and boldref_derivatives:
        template_iterator_wf = init_template_iterator_wf(
            spaces=spaces,
            sloppy=config.execution.sloppy,
        )
        template_iterator_wf.inputs.inputnode.template = functional_cache['outputspaces']
        template_iterator_wf.inputs.inputnode.anat2std_xfm = functional_cache[
            'anat2outputspaces_xfm'
        ]

        # Warp derivatives from native space to standard spaces in one shot,
        # and derivatives that are only available in boldref space from there
        to_std = [(derivative, native_buffer, True) for derivative in native_derivatives]
        to_std += [(derivative, boldref_buffer, False) for derivative in from_boldref]
        for derivative, buffer, motion_correct in to_std:
            deriv_std_wf = _init_resample_wf(
                f'{derivative}_std_wf',
                motion_correct=motion_correct,
                target='std',
                intensity=derivative_metadata[derivative]['part'] == 'mag',
            )
            workflow.connect([
                (template_iterator_wf, deriv_std_wf, [
                    ('outputnode.std_t1w', 'inputnode.target_ref_file'),
                    ('outputnode.std_mask', 'inputnode.target_mask'),
                    ('outputnode.anat2std_xfm', 'inputnode.anat2std_xfm'),
                    ('outputnode.resolution', 'inputnode.resolution'),
                ]),
                (buffer, deriv_std_wf, [(derivative, 'inputnode.bold_file')]),
            ])  # fmt:skip

            # The transform to each standard space is only known per iteration
            std_sidecar = pe.Node(
                niu.Function(
                    function=_add_sources,
                    input_names=['meta', 'sources', 'dataset_links'],
                    output_names=['meta'],
                ),
                name=f'{derivative}_std_sidecar',
                run_without_submitting=True,
            )
            std_sidecar.inputs.meta = _sidecar(derivative, 'boldref2anat')
            std_sidecar.inputs.dataset_links = {k: str(v) for k, v in dataset_links.items()}
            ds_deriv_std = pe.Node(
                DerivativesDataSink(
                    desc=derivative,
                    compress=True,
                    **derivative_metadata[derivative],
                ),
                name=f'ds_{derivative}_std',
            )
            workflow.connect([
                (template_iterator_wf, std_sidecar, [('outputnode.anat2std_xfm', 'sources')]),
                (std_sidecar, ds_deriv_std, [('meta', 'meta_dict')]),
                (template_iterator_wf, ds_deriv_std, [
                    ('outputnode.space', 'space'),
                    ('outputnode.resolution', 'res'),
                    ('outputnode.cohort', 'cohort'),
                ]),
                (deriv_std_wf, ds_deriv_std, [('outputnode.bold_file', 'in_file')]),
            ])  # fmt:skip

    if freesurfer_spaces:
        ...

    if config.workflow.cifti_output:
        ...

    workflow.__desc__ = _run_description(
        denoise_method=config.workflow.thermal_denoise_method,
        slice_timing=run_stc,
        fieldmap=fmapid,
        jacobian=bool(fieldmap and fieldmap['jacobian']),
        multiecho=multiecho,
        # The phase is always unwrapped, as the confounds are computed from it;
        # --unwrap only controls whether the unwrapped phase is written out.
        unwrap=True,
        laynii=[d for d in ('jolt', 'jump', 'laplacian') if getattr(config.workflow, d)],
        spaces=[
            *(
                ['the BOLD reference space']
                if nonstd_spaces & {'func', 'run', 'bold', 'boldref', 'sbref'}
                else []
            ),
            *(['the anatomical (T1w) space'] if nonstd_spaces & {'anat', 'T1w'} else []),
            *spaces.get_spaces(nonstandard=False, dim=(3,)),
        ],
    )

    # Fill-in datasinks seen so far
    for node in workflow.list_node_names():
        if node.split('.')[-1].startswith('ds_'):
            workflow.get_node(node).inputs.base_directory = config.execution.output_dir
            workflow.get_node(node).inputs.source_file = bold_file

    return workflow


def _find_fieldmap(boldref2fmap, subject, session):
    """Find the fieldmap that *fMRIPrep* used to correct a run's distortions.

    *fMRIPrep* writes a transform from the run's BOLD reference to the fieldmap
    (``from-boldref_to-<fmapid>``) only for runs it corrected with that fieldmap,
    so the transform names the fieldmap to collect from the derivatives.

    Returns ``None`` if the run was not corrected (or ``--ignore fieldmaps`` is set),
    and otherwise a dictionary with the fieldmap's ID, its B-spline coefficients,
    and whether *fMRIPrep* would modulate the corrected magnitude by the Jacobian
    of the distortion (by default, only for PEPOLAR fieldmaps).
    """
    from bids.layout import parse_file_entities
    from bids.utils import listify
    from fmriprep.utils.bids import collect_fmap_derivatives
    from sdcflows.fieldmaps import EstimatorType

    if not boldref2fmap or 'fieldmaps' in config.workflow.ignore:
        return None

    fmapid = parse_file_entities(boldref2fmap)['to']
    derivatives = list(config.execution.derivatives.values())
    # Look for the fieldmap in the run's session first, then at the subject level
    found = {}
    for fmap_session in dict.fromkeys([session, None]):
        found = collect_fmap_derivatives(derivatives, subject, fmap_session).get(fmapid, {})
        if found.get('coeffs'):
            break

    if not found.get('coeffs'):
        raise ValueError(
            f'fMRIPrep corrected the distortions of the run with fieldmap {fmapid} '
            f'({boldref2fmap}), but its B-spline coefficients '
            f'(sub-{subject}_*fmapid-{fmapid}_desc-coeff_fieldmap.nii.gz) were not found '
            'in the derivatives. Use --ignore fieldmaps to skip distortion correction.'
        )

    # fMRIPrep's default: modulate by the Jacobian only for PEPOLAR fieldmaps
    jacobian = False
    if 'fmap-jacobian' not in config.workflow.ignore:
        method = _fieldmap_method(found.get('fieldmap'))
        if method is None:
            config.loggers.workflow.warning(
                f'The estimation method of fieldmap {fmapid} could not be determined from '
                'the RawSources of its sidecar, so the magnitude-derived series will not '
                'be modulated by the Jacobian of the distortion.'
            )

        jacobian = method == EstimatorType.PEPOLAR

    return {'id': fmapid, 'coeffs': listify(found['coeffs']), 'jacobian': jacobian}


def _fieldmap_method(fieldmap):
    """The SDCFlows estimation method of a fieldmap, from the raw files it was estimated from.

    SDCFlows lists those files (without the anatomical images of fieldmap-less estimation)
    in the ``RawSources`` of the fieldmap's sidecar.
    Their suffix sets the method, as when SDCFlows finds the estimators,
    except that a single BOLD-like series can only be fieldmap-less (SyN) estimation,
    as PEPOLAR estimation needs at least two phase-encoding directions.

    >>> import json, tempfile
    >>> from pathlib import Path
    >>> tmp = Path(tempfile.mkdtemp())
    >>> def method(*sources):
    ...     (tmp / 'f_fieldmap.json').write_text(json.dumps({'RawSources': list(sources)}))
    ...     return _fieldmap_method(str(tmp / 'f_fieldmap.nii.gz')).name
    >>> method('bids:raw:sub-01/fmap/sub-01_dir-AP_epi.nii.gz', 'sub-01_dir-PA_epi.nii.gz')
    'PEPOLAR'
    >>> method('sub-01/fmap/sub-01_phasediff.nii.gz', 'sub-01/fmap/sub-01_magnitude1.nii.gz')
    'PHASEDIFF'
    >>> method('sub-01/func/sub-01_task-rest_bold.nii.gz')
    'ANAT'
    >>> _fieldmap_method(None) is None
    True
    """
    import json
    from pathlib import Path

    from sdcflows.fieldmaps import MODALITIES, EstimatorType

    if not fieldmap:
        return None

    sidecar = Path(str(fieldmap).removesuffix('.gz').removesuffix('.nii') + '.json')
    if not sidecar.exists():
        return None

    sources = json.loads(sidecar.read_text()).get('RawSources') or []
    suffixes = {Path(str(source)).name.split('.')[0].rpartition('_')[-1] for source in sources}
    methods = {MODALITIES[suffix] for suffix in suffixes if suffix in MODALITIES}
    if EstimatorType.PHASEDIFF in methods:
        # Phase-difference fieldmaps come with their magnitude images
        return EstimatorType.PHASEDIFF

    if len(methods) != 1:
        return None

    method = methods.pop()
    if method == EstimatorType.PEPOLAR and len(sources) < 2:
        return EstimatorType.ANAT

    return method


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


def _run_description(
    denoise_method,
    slice_timing,
    multiecho,
    unwrap,
    laynii,
    spaces,
    fieldmap=None,
    jacobian=False,
):
    """Methods boilerplate for the postprocessing of one run, one paragraph per step.

    >>> text = _run_description(None, False, False, True, ['jolt'], ['MNI152NLin6Asym'])
    >>> 'ROMEO' in text and 'LayNii' in text and 'svht_denoise' not in text
    True
    >>> 'svht_denoise' in _run_description('svht', False, False, True, [], [])
    True
    >>> len(text.strip().split('\\n\\n'))
    5
    >>> 'fieldmap' in text
    False
    >>> sdc = _run_description(None, False, False, True, ['jolt'], ['T1w'], 'auto00000')
    >>> 'fieldmap auto00000' in sdc and 'Jacobian' in sdc
    True
    """
    paragraphs = []

    # Preparation of the phase (and magnitude) data
    prep = 'The raw phase data were rescaled to radians.'
    if denoise_method == 'svht':
        prep += """
Thermal noise was removed with *svht_denoise* [@svht_denoise].
The magnitude and phase data were converted to real and imaginary parts, whose noise is
zero-mean Gaussian, and each part was denoised separately, without a
variance-stabilizing transform.
*svht_denoise* decomposes overlapping spherical patches of the series by singular value
decomposition, shrinks the singular values with the optimal rule of @gavish2017,
against a noise level estimated with the median estimator of @gavish2014, and averages
the overlapping patch estimates [@manjon2013].
The denoised real and imaginary parts were converted back to magnitude and phase."""

    if slice_timing:
        prep += """
The magnitude data were slice-time corrected with *3dTshift* from AFNI [@afni]."""

    paragraphs.append(prep)

    paragraphs.append("""\
To bring the data to the BOLD reference space without interpolating across phase wraps,
the magnitude and (wrapped) phase data were converted to real and imaginary parts.
These were resampled in a single interpolation step (cubic B-spline), using the
head-motion transforms estimated by *fMRIPrep* [@fmriprep1; @fmriprep2], and converted
back to magnitude and phase.""")

    if unwrap:
        if multiecho:
            paragraphs.append(
                'The phase data of all echoes were unwrapped jointly with *warpkit*, '
                'which uses ROMEO [@romeo].'
            )
        else:
            paragraphs.append(
                'The phase data were unwrapped in space with ROMEO [@romeo], '
                'guided by the magnitude data.'
            )

    if laynii:
        names = {
            'jolt': 'the phase jolt (the L1 norm of the second spatial derivatives of the phase)',
            'jump': 'the phase jump (the L1 norm of the first spatial derivatives of the phase)',
            'laplacian': 'the spatial Laplacian of the phase (from circular differences)',
        }
        paragraphs.append(
            'From the wrapped phase, LayNii [@laynii] was used to compute '
            f'{_oxford_join(names[d] for d in laynii)}.'
        )

    if spaces:
        resampling = f"""\
The derivatives were resampled to {_oxford_join(spaces)} in a single interpolation step,
using the head-motion, coregistration, and spatial normalization transforms
estimated by *fMRIPrep* [@fmriprep1; @fmriprep2]."""
        if fieldmap:
            resampling += f"""
Outside of the BOLD reference space, this step also corrected susceptibility distortions
with the fieldmap {fieldmap} estimated by *fMRIPrep*, as the BOLD reference
that *fMRIPrep* registered to the anatomical image had been corrected with it.
The phase-derived maps were not modulated by the Jacobian of the distortion,
as they do not measure signal intensity"""
            if jacobian:
                resampling += '; the magnitude-derived series were.'
            else:
                resampling += (
                    ', and neither were the magnitude-derived series, following *fMRIPrep*.'
                )

        paragraphs.append(resampling)

    return '\n' + '\n\n'.join(paragraphs) + '\n\n'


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


def _add_sources(meta, sources, dataset_links):
    """Append files, as BIDS URIs, to the ``Sources`` of a sidecar dictionary."""
    from bids.utils import listify

    from fmripost_phase.utils.bids import bids_uri

    meta = dict(meta)
    meta['Sources'] = list(meta.get('Sources', [])) + [
        bids_uri(source, dataset_links) for source in listify(sources)
    ]
    return meta


def get_nss(confounds_file):
    """Get number of non-steady state volumes.

    Parameters
    ----------
    confounds_file : :obj:`str`
        Path to the confounds file.

    Returns
    -------
    :obj:`int`
        Number of non-steady state volumes.

    Notes
    -----
    This function assumes that all non-steady state volumes are contiguous,
    and that the non-steady state outlier columns are named `non_steady_state_outlier*`.
    """
    import numpy as np
    import pandas as pd

    df = pd.read_table(confounds_file)

    nss_cols = [c for c in df.columns if c.startswith('non_steady_state_outlier')]

    dummy_scans = 0
    if nss_cols:
        initial_volumes_df = df[nss_cols]
        dummy_scans = np.any(initial_volumes_df.to_numpy(), axis=1)
        dummy_scans = np.where(dummy_scans)[0]

        # reasonably assumes all NSS volumes are contiguous
        dummy_scans = int(dummy_scans[-1] + 1)

    return dummy_scans
