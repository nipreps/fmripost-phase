.. include:: links.rst

===========================
Processing pipeline details
===========================

*fMRIPost-Phase* adapts its pipeline depending on what data and metadata are
available and are used as the input.
For example, the magnitude data are slice-timing corrected only if fMRIPrep
slice-timing corrected the run (see :ref:`stc`).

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

fMRIPost-Phase expects both a raw BIDS dataset and fMRIPrep derivatives as input:
the raw dataset is the ``bids_dir`` argument, and fMRIPrep's outputs are given with
``--derivatives`` (``fmriprep=/path/to/fmriprep``), which is required.
The raw BIDS dataset should contain both magnitude (``part-mag``) and phase (``part-phase``)
data for the BOLD runs.
Each echo of a multi-echo run is postprocessed on its own.

The fMRIPrep derivatives should include the images and transforms needed to process the
raw data, including:

- Head-motion correction transforms (``desc-hmc_xfm``)
- The BOLD reference used for coregistration (``desc-coreg_boldref``),
  which defines the BOLD reference space
- Brain mask in BOLD reference space
- The BOLD reference-to-anatomical transform (``desc-coreg_xfm``)
- BOLD reference-to-fieldmap transform and the fieldmap's B-spline coefficients,
  if fMRIPrep corrected susceptibility distortions with a fieldmap
- Anatomical-to-standard space transforms, for the requested output spaces
- Confounds TSV file
- The ``MNI152NLin2009cAsym``-to-anatomical transform, for the carpet plots

These derivatives are collected with the same rules for all fMRIPost workflows,
and a run whose required derivatives are missing (or ambiguous) stops with an error
that lists them.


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


.. _stc:

***********************
Slice Timing Correction
***********************

The magnitude data are slice-timing corrected (with AFNI's ``3dTshift``, after any thermal
noise removal) as fMRIPrep corrected the run, so they match fMRIPrep's preprocessed data.
fMRIPost-Phase reads from fMRIPrep's outputs whether the run was corrected,
and to which reference time.
When fMRIPrep's outputs do not record it, fMRIPrep's default behavior is assumed:
runs with ``SliceTiming`` metadata are corrected, to the reference time given by
``--slice-time-ref`` (default 0.5, the middle of the acquisition).

Use ``--force slicetiming`` to correct the magnitude data even if fMRIPrep did not
correct the run, and ``--ignore slicetiming`` to never correct them.
The phase data are never slice-timing corrected.


****************
Phase Unwrapping
****************

The phase data are unwrapped in space with ROMEO, in BOLD reference space,
after they are resampled there through their real and imaginary parts.
The unwrapped phase is used for the confounds and for phase regression.
Writing it out (``--unwrap``) is not implemented yet, and the workflow stops with an
error if it is requested:
ROMEO does not unwrap single-echo phase data reliably enough,
and unwrapping errors are spread further when the unwrapped phase is resampled to other spaces.
It will be implemented with multi-echo support, which ROMEO unwraps more reliably.


**********************************
Resampling to BOLD Reference Space
**********************************

fMRIPost-Phase resamples the magnitude and phase data to the BOLD reference space
(``desc-coreg_boldref``), with *nipost*, in a single interpolation step that applies
fMRIPrep's head-motion correction transforms and, if fMRIPrep applied one,
its fieldmap (see `Susceptibility Distortions`_).
The phase is wrapped, so it is never interpolated directly:
the magnitude and phase are converted to real and imaginary parts, which are resampled,
and the result is converted back to magnitude and phase.
Both parts go through the same transforms, so the magnitude and phase stay aligned with
each other, and HighCor, phase regression, and the confounds are computed in that space.


******************************
Susceptibility Distortions
******************************

fMRIPost-Phase does not estimate fieldmaps.
If fMRIPrep corrected a run's susceptibility distortions with a fieldmap,
fMRIPost-Phase applies the same fieldmap whenever it resamples data from the run's
original grid, in the same interpolation step as the other transforms:
to the BOLD reference space, as fMRIPrep did, and to the anatomical (``T1w``) and
standard spaces.
fMRIPrep's BOLD reference and brain mask are distortion corrected, and fMRIPrep registered
that reference to the anatomical image, so the data only line up with them,
and with the anatomy, once the distortions are removed.
fMRIPost-Phase finds the fieldmap through the run's BOLD reference-to-fieldmap transform
(``from-boldref_to-<fmapid>``), and stops with an error if fMRIPrep's fieldmap files
are missing.
Distortion correction cannot be skipped, as fMRIPrep's other transforms depend on it.

The real and imaginary parts are modulated by the Jacobian of the distortion when
fMRIPrep's fieldmap correction was, which scales the magnitude and leaves the phase unchanged.
fMRIPost-Phase determines this from the run's fieldmap estimation method, as fMRIPrep does
(by default, only for PEPOLAR fieldmaps), which needs the raw fieldmap files in the raw
dataset.
If they are not there, the workflow stops with an error:
use ``--force fmap-jacobian`` to apply the Jacobian modulation,
or ``--ignore fmap-jacobian`` to skip it.
The phase-derived maps (jolt, jump, and Laplacian) are never modulated by the Jacobian,
as they do not measure signal intensity.


**************************
Resampling to Output Spaces
**************************

The derivatives are written in the spaces requested with ``--output-spaces``
(by default, only the BOLD reference space, ``func``; see :ref:`output-spaces`).
The phase jolt, jump, and Laplacian are computed in the run's original grid,
so they are resampled to each output space in a single interpolation step,
with the head-motion, fieldmap, coregistration, and normalization transforms.
The phase regression outputs are computed in the BOLD reference space,
and are resampled from there with the coregistration and normalization transforms.
The temporal phase change (``--delta-phase``) is computed in the BOLD reference space
from the phase of the resampled real and imaginary parts, so interpolation weights
neighboring voxels by their magnitude (the division itself uses the phase alone).
As it wraps, it is never interpolated: in every other output space, the real and imaginary
parts are resampled from the run's original grid in a single interpolation step,
and the phase change is computed there.
CIFTI outputs (``--cifti-output``) are not implemented:
fMRIPost-Phase cannot sample its derivatives on the cortical surface.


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
