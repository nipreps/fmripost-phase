"""Denoising workflows."""


def init_svht_wf(
    mem_gb: float,
    name: str = 'svht_wf',
):
    """Build a workflow to remove thermal noise with svht_denoise.

    svht_denoise's own complex mode (``-phase``) rotates the data onto the real axis,
    removing the static and the dynamic (per-volume) phase, and returns only the real
    part. That would discard the phase changes over time that fMRIPost-Phase analyzes.
    Instead, the magnitude and phase are converted to real and imaginary parts, whose
    noise is zero-mean Gaussian (so no variance-stabilizing transform is applied),
    each part is denoised, and the result is converted back to magnitude and phase.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_phase.workflows.denoising import init_svht_wf

            wf = init_svht_wf(mem_gb=1.0)

    Inputs
    ------
    magnitude
        Magnitude series
    phase
        Phase series, in radians (-pi to pi)

    Outputs
    -------
    magnitude
        Denoised magnitude series
    phase
        Denoised phase series, in radians (-pi to pi)
    """
    from fmriprep.utils.bids import dismiss_echo
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_phase import config
    from fmripost_phase.interfaces.bids import DerivativesDataSink
    from fmripost_phase.interfaces.complex import CartesianToPolar, PolarToCartesian
    from fmripost_phase.interfaces.denoising import SVHTDenoise, ThermalNoisePlot
    from fmripost_phase.workflows.runs import clean_datasinks

    omp_nthreads = config.nipype.omp_nthreads or 1

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['magnitude', 'phase']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['magnitude', 'phase']),
        name='outputnode',
    )

    to_cartesian = pe.Node(PolarToCartesian(), name='to_cartesian', mem_gb=mem_gb)
    to_polar = pe.Node(CartesianToPolar(), name='to_polar', mem_gb=mem_gb)
    workflow.connect([
        (inputnode, to_cartesian, [
            ('magnitude', 'magnitude'),
            ('phase', 'phase'),
        ]),
        (to_polar, outputnode, [
            ('magnitude', 'magnitude'),
            ('phase', 'phase'),
        ]),
    ])  # fmt:skip

    merge_noise = pe.Node(niu.Merge(2), name='merge_noise', run_without_submitting=True)
    merge_rank = pe.Node(niu.Merge(2), name='merge_rank', run_without_submitting=True)
    for i, part in enumerate(('real', 'imaginary'), start=1):
        denoise = pe.Node(
            # The real and imaginary parts are signed, with Gaussian noise
            SVHTDenoise(vst=False, nthreads=omp_nthreads),
            name=f'denoise_{part}',
            n_procs=omp_nthreads,
            mem_gb=mem_gb,
        )
        workflow.connect([
            (to_cartesian, denoise, [(part, 'in_file')]),
            (denoise, to_polar, [('out_file', part)]),
            (denoise, merge_noise, [('noise_image', f'in{i}')]),
            (denoise, merge_rank, [('rank_image', f'in{i}')]),
        ])  # fmt:skip

    plot_noise = pe.Node(ThermalNoisePlot(), name='plot_noise')
    ds_report_noise = pe.Node(
        DerivativesDataSink(
            desc='thermalnoise',
            datatype='figures',
            dismiss_entities=dismiss_echo(),
        ),
        name='ds_report_noise',
        run_without_submitting=True,
    )
    workflow.connect([
        (merge_noise, plot_noise, [('out', 'noise_files')]),
        (merge_rank, plot_noise, [('out', 'rank_files')]),
        (plot_noise, ds_report_noise, [('out_file', 'in_file')]),
    ])  # fmt:skip

    return clean_datasinks(workflow)
