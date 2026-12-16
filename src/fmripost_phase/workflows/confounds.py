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
"""Calculate BOLD confounds."""


def init_bold_confs_wf(
    mem_gb: float,
    metadata: dict,
    regressors_all_comps: bool,
    respiration: bool = False,
    respiration_mem_gb: float = 8.0,
    name: str = 'bold_confs_wf',
):
    """Build a workflow to generate and write out confounding signals.

    This workflow calculates confounds for a BOLD series, and aggregates them
    into a :abbr:`TSV (tab-separated value)` file, for use as nuisance
    regressors in a :abbr:`GLM (general linear model)`.
    The following confounds are calculated, with column headings in parentheses:

    #. HighCor (``h_comp_cor_XX``; Curtis & Menon, 2014): principal components of the
       magnitude in the voxels whose magnitude and phase time series are the most
       correlated (see :class:`~fmripost_phase.interfaces.highcor.HighCor`),
       and the mean phase within these voxels (``highcor``)
    #. Respiration estimated from the phase data, slice by slice (``phase_resp``),
       and its respiration variation (``phase_resp_rv``), if ``respiration`` is set

    Prior to estimating HighCor, non-steady-state volumes are
    censored and high-pass filtered using a :abbr:`DCT (discrete cosine transform)` basis.
    The cosine basis, as well as one regressor per censored volume, are included
    for convenience.
    The magnitude (``inputnode.magnitude``) and phase (``inputnode.phase``) series in
    BOLD reference space must have gone through the same transforms; in
    :func:`~fmripost_phase.workflows.base.init_to_boldref_wf`, they are resampled
    together as real and imaginary parts, and
    :func:`~fmripost_phase.workflows.base.init_unwrap_wf` then unwraps the phase in space
    (across echoes, with several) and over time.

    Parameters
    ----------
    respiration : :obj:`bool`
        Estimate the respiratory waveform from the unrealigned magnitude and phase
        (``inputnode.magnitude_native`` and ``inputnode.phase_native``),
        which needs ``SliceTiming`` in ``metadata``.

    XXX: What about tissue time series from the jolt and/or jump files?
    """
    from fmriprep.interfaces.confounds import FilterDropped
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.images import SignalExtraction
    from niworkflows.interfaces.utility import TSV2JSON

    from fmripost_phase.config import DEFAULT_MEMORY_MIN_GB
    from fmripost_phase.interfaces.bids import DerivativesDataSink
    from fmripost_phase.interfaces.confounds import GatherConfounds
    from fmripost_phase.interfaces.highcor import MAX_COMPONENTS, VARIANCE, HighCor
    from fmripost_phase.interfaces.plotting import HighCorROIPlot, HighCorVariancePlot
    from fmripost_phase.workflows.runs import clean_datasinks

    workflow = Workflow(name=name)
    workflow.__desc__ = """\
### Confounds

HighCor confounds [@highcor] were calculated from the magnitude and phase data in BOLD
reference space (resampled through their real and imaginary parts, with the phase then
unwrapped in space and over time), after the removal of non-steady-state volumes.
The phase of every voxel was unwrapped in time and linearly detrended, both series were
high-pass filtered with a discrete cosine basis (128 s cutoff), and the Pearson correlation
between the magnitude and phase time series was calculated in every voxel of the brain
mask.
The 2% of the voxels with the highest absolute correlation were selected, and principal
components of their (high-pass filtered and variance-normalized) magnitude time series
were extracted [as in *CompCor*, @compcor].
{retained}
Unlike in the original method, voxels correlated with the task design were not
excluded.
The mean phase within the selected voxels was also extracted.
"""
    if regressors_all_comps:
        retained = 'All of the components were retained.'
    else:
        retained = (
            'The components needed to explain 80% of the variance were retained, as in the\n'
            f'original method, up to a maximum of {MAX_COMPONENTS} components.'
        )

    workflow.__desc__ = workflow.__desc__.format(retained=retained) + '\n'
    if respiration:
        workflow.__desc__ += """\
The respiratory waveform was estimated from the unrealigned phase data, slice by slice,
following the approach validated against respiration belts in the fMRI-phase-sandbox
(see the *fMRIPost-Phase* documentation), which is related to PREPAIR [@prepair].
The temporal change of the phase relative to a complex moving average over 21 volumes
was converted to a change of the magnetic field and high-pass filtered at 0.08 Hz.
A rank-one model, with one spatial pattern and one waveform sampled at the acquisition
time of each slice group, was then fitted by alternating least squares.
Sampling the waveform at the slice-group times, rather than once per volume, avoids
aliasing when the breathing rate approaches the Nyquist rate of the repetition time.
The waveform's reliability was assessed without a respiration belt, from the correlation
between waveforms fitted separately to the two halves of the brain.
The waveform, averaged over the acquisition of each volume, and its respiration
variation [the standard deviation in a 6 s window, @rv] were added to the confounds.

"""

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'magnitude',
                'phase',
                'bold_mask',
                'boldref',
                'skip_vols',
                'magnitude_native',
                'phase_native',
            ],
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'confounds_file',
                'confounds_metadata',
                'highcor_mask',
            ],
        ),
        name='outputnode',
    )

    highcor = pe.Node(
        HighCor(
            components_file='highcor.tsv',
            header_prefix='h_comp_cor_',
            pre_filter='cosine',
            save_pre_filter=True,
            save_metadata=True,
            failure_mode='NaN',
        ),
        name='highcor',
        # The magnitude and phase series are both held in memory
        mem_gb=mem_gb * 2,
    )

    # Set number of components: 80% of the variance, as in Curtis & Menon (2014),
    # up to MAX_COMPONENTS (the interface's default cap), or all of them
    if regressors_all_comps:
        highcor.inputs.num_components = 'all'
    else:
        highcor.inputs.variance_threshold = VARIANCE

    # Set TR if present
    if 'RepetitionTime' in metadata:
        highcor.inputs.repetition_time = metadata['RepetitionTime']

    # Global and segment regressors
    signals_class_labels = ['highcor']
    signals = pe.Node(
        SignalExtraction(class_labels=signals_class_labels),
        name='signals',
        mem_gb=mem_gb,
    )
    concat = pe.Node(GatherConfounds(), name='concat', mem_gb=0.01, run_without_submitting=True)

    # CompCor metadata
    hcc_metadata_filter = pe.Node(FilterDropped(), name='hcc_metadata_filter')
    hcc_metadata_fmt = pe.Node(
        TSV2JSON(
            index_column='component',
            drop_columns=['mask'],
            output=None,
            additional_metadata={'Method': 'HighCor'},
            enforce_case=True,
        ),
        name='hcc_metadata_fmt',
    )
    merge_metadata = pe.Node(
        niu.Function(function=_merge_dicts, input_names=['first', 'second']),
        name='merge_metadata',
        run_without_submitting=True,
    )
    if not respiration:
        merge_metadata.inputs.second = {}

    # Generate reportlet (ROIs)
    # The HighCor figures keep the echo entity: each echo is postprocessed on its own
    rois_plot = pe.Node(HighCorROIPlot(), name='rois_plot', mem_gb=mem_gb)
    ds_report_bold_rois = pe.Node(
        DerivativesDataSink(desc='rois', datatype='figures'),
        name='ds_report_bold_rois',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    # Generate reportlet (variance explained by the HighCor components)
    highcor_plot = pe.Node(HighCorVariancePlot(), name='highcor_plot')
    ds_report_highcor = pe.Node(
        DerivativesDataSink(
            desc='highcorvar',
            datatype='figures',
        ),
        name='ds_report_highcor',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    workflow.connect([
        (inputnode, highcor, [
            ('magnitude', 'realigned_file'),
            ('phase', 'phase_file'),
            ('skip_vols', 'ignore_initial_volumes'),
            ('bold_mask', 'mask_files'),
        ]),
        (inputnode, signals, [('phase', 'in_file')]),
        (highcor, signals, [('high_variance_masks', 'label_files')]),
        (signals, concat, [('out_file', 'signals')]),
        (concat, outputnode, [('confounds_file', 'confounds_file')]),
        (highcor, concat, [
            ('components_file', 'highcor'),
            ('pre_filter_file', 'cos_basis'),
        ]),
        (highcor, hcc_metadata_filter, [('metadata_file', 'in_file')]),
        (hcc_metadata_filter, hcc_metadata_fmt, [('out_file', 'in_file')]),
        (hcc_metadata_fmt, merge_metadata, [('output', 'first')]),
        (merge_metadata, outputnode, [('out', 'confounds_metadata')]),
        (highcor, outputnode, [('high_variance_masks', 'highcor_mask')]),
        (inputnode, rois_plot, [
            ('boldref', 'in_file'),
            ('bold_mask', 'in_mask'),
        ]),
        (highcor, rois_plot, [('high_variance_masks', 'in_rois')]),
        (rois_plot, ds_report_bold_rois, [('out_report', 'in_file')]),
        (highcor, highcor_plot, [('metadata_file', 'metadata_file')]),
        (highcor_plot, ds_report_highcor, [('out_file', 'in_file')]),
    ])  # fmt:skip

    if respiration:
        from fmripost_phase.interfaces.respiration import PhaseRespiration

        phase_resp = pe.Node(
            PhaseRespiration(
                echo_time=metadata['EchoTime'],
                repetition_time=metadata['RepetitionTime'],
                slice_timing=metadata['SliceTiming'],
                slice_encoding_direction=metadata.get('SliceEncodingDirection', 'k'),
            ),
            name='phase_resp',
            mem_gb=respiration_mem_gb,
        )
        ds_physio = pe.Node(
            DerivativesDataSink(
                desc='phaseresp',
                part='phase',
                suffix='physio',
                extension='.tsv.gz',
            ),
            name='ds_physio',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        ds_report_respiration = pe.Node(
            DerivativesDataSink(desc='respiration', datatype='figures'),
            name='ds_report_respiration',
            run_without_submitting=True,
            mem_gb=DEFAULT_MEMORY_MIN_GB,
        )
        workflow.connect([
            (inputnode, phase_resp, [
                ('magnitude_native', 'magnitude'),
                ('phase_native', 'phase'),
                ('skip_vols', 'skip_vols'),
            ]),
            (phase_resp, concat, [('confounds_file', 'respiration')]),
            (phase_resp, merge_metadata, [('confounds_metadata', 'second')]),
            (phase_resp, ds_physio, [
                ('physio_file', 'in_file'),
                ('physio_metadata', 'meta_dict'),
            ]),
            (phase_resp, ds_report_respiration, [('out_report', 'in_file')]),
        ])  # fmt:skip

    return clean_datasinks(workflow)


def _merge_dicts(first, second):
    """Merge two dictionaries; the second wins on shared keys."""
    return {**(first or {}), **(second or {})}


def init_carpetplot_wf(
    mem_gb: float,
    metadata: dict,
    name: str = 'bold_carpet_wf',
    per_run: bool = False,
):
    """Build a workflow to generate *carpet* plots.

    Resamples fMRIPrep's MNI152NLin2009cAsym parcellation for carpet plots
    (ad-hoc parcellation derived from the Harvard-Oxford template and others)
    into the space of the BOLD series.

    Parameters
    ----------
    mem_gb : :obj:`float`
        Size of BOLD file in GB - please note that this size
        should be calculated after resamplings that may extend
        the FoV
    metadata : :obj:`dict`
        BIDS metadata for BOLD file
    name : :obj:`str`
        Name of workflow (default: ``bold_carpet_wf``)
    per_run : :obj:`bool`
        Whether the plotted series belongs to the whole run (as fQSM, from every echo),
        rather than to one echo: its figure is then named without the echo entity.

    Inputs
    ------
    bold
        BOLD series, in the BOLD reference space.
    bold_mask
        BOLD series mask in same space as ``bold``.
    confounds_file
        TSV of all aggregated confounds
    transforms
        Transforms that map the BOLD reference to MNI152NLin2009cAsym, as ANTs takes them:
        fMRIPrep's coregistration transforms (inverted, see ``invert_transform_flags``),
        then its MNI152NLin2009cAsym-to-anatomical transform.
    invert_transform_flags
        Whether to invert each of ``transforms``.
    crown_mask
        Mask of brain edge voxels. Dropped.
    acompcor_mask
        Mask of deep WM+CSF. Dropped.
    dummy_scans
        Number of nonsteady states to be dropped at the beginning of the timeseries.
    desc
        Description of the carpet plot.

    Outputs
    -------
    out_carpetplot
        Path of the generated SVG file
    """
    from fmriprep.interfaces.confounds import FMRISummary
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms as ApplyTransforms
    from templateflow.api import get as get_template

    from fmripost_phase.config import DEFAULT_MEMORY_MIN_GB
    from fmripost_phase.interfaces.bids import DerivativesDataSink

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'bold_mask',
                'confounds_file',
                'transforms',
                'invert_transform_flags',
                'dummy_scans',
                'desc',
            ],
        ),
        name='inputnode',
    )

    outputnode = pe.Node(niu.IdentityInterface(fields=['out_carpetplot']), name='outputnode')

    # Carpetplot and confounds plot
    conf_plot = pe.Node(
        FMRISummary(
            tr=metadata['RepetitionTime'],
            confounds_list=[
                ('trans_x', 'mm', 'x'),
                ('trans_y', 'mm', 'y'),
                ('trans_z', 'mm', 'z'),
                ('rot_x', 'deg', 'pitch'),
                ('rot_y', 'deg', 'roll'),
                ('rot_z', 'deg', 'yaw'),
                ('framewise_displacement', 'mm', 'FD'),
            ],
        ),
        name='conf_plot',
        mem_gb=mem_gb,
    )
    ds_report_bold_conf = pe.Node(
        DerivativesDataSink(
            datatype='figures',
            extension='svg',
            dismiss_entities=('echo', 'den', 'res') if per_run else ('den', 'res'),
        ),
        name='ds_report_bold_conf',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    parcels = pe.Node(niu.Function(function=_carpet_parcellation), name='parcels')
    parcels.inputs.nifti = True

    # Warp the segmentation into the space of the BOLD series
    resample_parc = pe.Node(
        ApplyTransforms(
            dimension=3,
            input_image=str(
                get_template(
                    'MNI152NLin2009cAsym',
                    resolution=1,
                    desc='carpet',
                    suffix='dseg',
                    extension=['.nii', '.nii.gz'],
                )
            ),
            interpolation='MultiLabel',
            args='-u int',
        ),
        name='resample_parc',
    )

    workflow = Workflow(name=name)
    workflow.connect([
        (inputnode, resample_parc, [
            ('bold_mask', 'reference_image'),
            ('transforms', 'transforms'),
            ('invert_transform_flags', 'invert_transform_flags'),
        ]),
        (inputnode, conf_plot, [
            ('bold', 'in_nifti'),
            ('confounds_file', 'confounds_file'),
            ('dummy_scans', 'drop_trs'),
        ]),
        (resample_parc, parcels, [('output_image', 'segmentation')]),
        (parcels, conf_plot, [('out', 'in_segm')]),
        (inputnode, ds_report_bold_conf, [('desc', 'desc')]),
        (conf_plot, ds_report_bold_conf, [('out_file', 'in_file')]),
        (conf_plot, outputnode, [('out_file', 'out_carpetplot')]),
    ])  # fmt:skip
    return workflow


def _carpet_parcellation(segmentation, nifti=False):
    """Generate the union of two masks."""
    from pathlib import Path

    import nibabel as nb
    import numpy as np

    img = nb.load(segmentation)

    lut = np.zeros((256,), dtype='uint8')
    lut[100:201] = 1 if nifti else 0  # Ctx GM
    lut[30:99] = 2 if nifti else 0  # dGM
    lut[1:11] = 3 if nifti else 1  # WM+CSF
    lut[255] = 5 if nifti else 0  # Cerebellum
    # Apply lookup table
    seg = lut[np.uint16(img.dataobj)]
    # seg[np.bool_(nb.load(crown_mask).dataobj)] = 6 if nifti else 2
    # Separate deep from shallow WM+CSF
    # seg[np.bool_(nb.load(acompcor_mask).dataobj)] = 4 if nifti else 1

    outimg = img.__class__(seg.astype('uint8'), img.affine, img.header)
    outimg.set_data_dtype('uint8')
    out_file = Path('segments.nii.gz').absolute()
    outimg.to_filename(out_file)
    return str(out_file)
