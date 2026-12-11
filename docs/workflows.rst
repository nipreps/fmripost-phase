.. include:: links.rst

===========================
Processing pipeline details
===========================

*fMRIPost-Phase* adapts its pipeline depending on what data and metadata are
available and are used as the input.
For example, slice timing correction will be
performed only if the ``SliceTiming`` metadata field is found for the input
dataset.

A (very) high-level view of the simplest pipeline is presented below:

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from fmripost_phase.utils.docs import mock_config
    from fmripost_phase.workflows.base import init_single_subject_wf

    with mock_config():
        wf = init_single_subject_wf('01')


**********
Input Data
**********

fMRIPost-Phase expects both a raw BIDS dataset and fMRIPrep derivatives as input.
The raw BIDS dataset should contain both magnitude and phase information for BOLD runs.

The fMRIPrep derivatives should include images and transforms needed to process the raw data,
including::

    - Motion correction transforms
    - BOLD reference-to-fieldmap transform and the fieldmap's B-spline coefficients,
      if fMRIPrep corrected susceptibility distortions with a fieldmap
    - The BOLD-to-anatomical transform
    - Anatomical-to-standard space transforms, as requested
    - Brain mask in BOLD reference space
    - Confounds TSV file


*********************
Thermal Noise Removal
*********************

With ``--thermal-denoise-method svht``, fMRIPost-Phase removes thermal noise from the
magnitude and phase data with `svht_denoise <https://github.com/PennLINC/svht_denoise>`_,
before any other processing.
svht_denoise denoises overlapping local patches by singular value decomposition,
shrinking the singular values with the optimal rule of Gavish and Donoho (2017),
against a noise level it estimates itself, so no noise scans are needed.

svht_denoise has its own mode for complex data (``-phase``), but it rotates the data onto
the real axis, removing the phase changes over time that fMRIPost-Phase analyzes,
and returns only the real part.
Instead, the magnitude and phase are converted to real and imaginary parts,
each part is denoised separately (without a variance-stabilizing transform,
as their noise is zero-mean Gaussian), and the result is converted back to magnitude and phase.
The report shows the estimated noise level and the number of components retained in each voxel.


***********************
Slice Timing Correction
***********************

fMRIPost-Phase will apply slice-timing correction to the magnitude data.


****************
Phase Unwrapping
****************

The phase data are unwrapped in space with ROMEO, in BOLD reference space,
after they are resampled there through their real and imaginary parts.
The unwrapped phase is used for the confounds and for phase regression.
Writing it out (``--unwrap``) is disabled for now:
ROMEO does not unwrap single-echo phase data reliably enough,
and unwrapping errors are spread further when the unwrapped phase is resampled to other spaces.
The option will return with multi-echo support, which ROMEO unwraps more reliably.


**********************************
Resampling to BOLD Reference Space
**********************************

fMRIPost-Phase will resample the magnitude and phase data to the BOLD reference space.


******************************
Susceptibility Distortions
******************************

fMRIPost-Phase does not estimate fieldmaps.
If fMRIPrep corrected a run's susceptibility distortions with a fieldmap,
fMRIPost-Phase applies the same fieldmap when it resamples the derivatives to the
anatomical (``T1w``) and standard spaces, in the same interpolation step as the other
transforms.
This is needed because fMRIPrep registered its distortion-corrected BOLD reference to
the anatomical image, so the BOLD-to-anatomical transform only lines up with the
anatomy once the distortions are removed.
fMRIPost-Phase finds the fieldmap through the run's BOLD reference-to-fieldmap transform
(``from-boldref_to-<fmapid>``), and stops with an error if fMRIPrep's fieldmap files
are missing.

Data in the BOLD reference space are not corrected,
so the magnitude and phase stay aligned with each other,
and HighCor, phase regression, and the confounds are computed in that (distorted) space.

The phase-derived maps (jolt, jump, and Laplacian) are never modulated by the Jacobian
of the distortion, as they do not measure signal intensity.
Magnitude-derived series (from phase regression) are modulated by it only when
fMRIPrep would have been, by default for PEPOLAR fieldmaps.

Use ``--ignore fieldmaps`` to skip distortion correction,
and ``--ignore fmap-jacobian`` to skip the Jacobian modulation.


*********
RETROICOR
*********


****************
Phase Regression
****************


*******************
Phase Jolt and Jump
*******************


**************************************
Complex Independent Component Analysis
**************************************


*******************
Confound Extraction
*******************
