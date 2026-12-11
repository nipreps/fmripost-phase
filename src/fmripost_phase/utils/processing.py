"""What fMRIPost-Phase processes.

The modules shared by the fMRIPost pipelines (:mod:`~fmripost_phase.utils.collect`,
:mod:`~fmripost_phase.utils.planning`, :mod:`~fmripost_phase.utils.fmriprep_records`,
:mod:`~fmripost_phase.interfaces.nipost` and :mod:`~fmripost_phase.workflows.resampling`)
are the same in every pipeline. What differs between pipelines is set here.

fMRIPost-Phase processes the raw magnitude and phase data of each run in the run's
BOLD reference space, and resamples its derivatives from there (or from the raw data)
into the output spaces.
"""

#: The output reference the pipeline's processing runs in, as a ``(space, spec)`` pair.
#: ``('func', {})`` is the run's BOLD reference (fMRIPrep's ``func`` output space).
PROCESSING_SPACE = ('func', {})

#: Output references written when ``--output-spaces`` is not given.
#: An empty ``--output-spaces`` writes none.
DEFAULT_OUTPUT_SPACES: tuple[tuple[str, dict], ...] = (('func', {}),)

#: Other output references that are always collected and planned, whether or not
#: they are requested with ``--output-spaces`` (e.g., a template that confounds are
#: computed in). They are planned as internal unless requested.
REQUIRED_REFERENCES: tuple[tuple[str, dict], ...] = ()
