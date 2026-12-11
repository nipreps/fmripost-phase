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
    - BOLD reference-to-fieldmap transform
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
