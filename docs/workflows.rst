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
Each echo of a multi-echo run is postprocessed on its own, except that the phase of all
echoes is unwrapped together (see :ref:`workflows_unwrap`), and the susceptibility maps
combine the echoes (see :ref:`workflows_qsm`).
With ``--echo-idx``, only the selected echo is processed, without the others: its phase is
unwrapped as a single-echo run's, and its susceptibility maps are reconstructed from it alone.

.. _workflows_phase_units:

The phase is converted to radians with one fixed scale for every echo of a run,
so the phase differences between echoes are kept.
It must be in radians already, or in Siemens' 12-bit units:

- [-4096, 4095], usually stored as unsigned integers with a scale factor and offset in the
  NIfTI header, where 4096 corresponds to π; or
- [0, 4095], integers without negative values that span more than half of that range,
  where 4096 corresponds to 2π.

Otherwise, the workflow stops with an error.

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


.. _workflows_unwrap:

****************
Phase Unwrapping
****************

The phase data are unwrapped in space, across echoes (for multi-echo runs), and over time.
This is done in the BOLD reference space, after the data are resampled there through their
real and imaginary parts (see `Resampling to BOLD Reference Space`_):
head motion is corrected there, so each voxel can be compared across volumes.

**Multi-echo runs** are unwrapped with
`warpkit <https://github.com/vanandrew/warpkit>`_, using all echoes together.
For each volume:

1. The phase offset of each voxel is estimated from the first two echoes (MCPC-3D-S)
   and removed.
2. The echoes are unwrapped together in space with ROMEO.
3. Each later echo is shifted by the multiple of 2π that best matches a
   magnitude-weighted linear fit of the phase over echo time.

The volumes are then made consistent over time.
Each voxel of each volume is shifted by the multiple of 2π that brings its first-echo phase
closest to its average over similar volumes: those whose first-echo phase correlates with
that volume above 0.98 within a brain mask.
The later echoes are then corrected against the fit over echo time again.

Finally, the changes over time of the phase offset are added back to every echo, so that only
a static offset (its circular mean over time) is removed.
*warpkit* estimates the offset in every volume, from the first two echoes, without
smoothing it, so removing it as it is would add the thermal noise of these echoes to every
echo, and make the phase of the first two echoes exactly proportional to each other.
Changes of the phase that do not depend on the echo time therefore stay in the unwrapped
phase.
The multiple of 2π added to each volume is the one that keeps the first echo continuous
over time. It is the same for every echo, so jumps of a later echo relative to the first one
remain at this point.
A true change of the first echo of more than π between two volumes (36 Hz with an echo time
of 14 ms) is taken for a wrap.

These jumps are common where the difference between the first two echoes, from which the
phase offset is estimated, is unwrapped to the wrong multiple of 2π in some volumes: the
slope of the phase over echo time is then wrong, and each later echo is off by multiples
of 2π.
The echoes are therefore unwrapped over time once more, voxel by voxel, from the shortest
echo time to the longest. Every shift is a multiple of 2π:

1. In the first echo, whose phase changes the least, a change of more than π between two
   volumes is taken for a wrap. The previous step leaves few or none.
2. Each later echo is compared with the change over time predicted by the echoes before it,
   from a linear fit over echo time weighted by the squared mean magnitude.
   In voxels where that is safer, its changes between volumes are used instead, with or
   without the predicted changes subtracted: those with the smallest circular standard
   deviation, if it is below π / 3.
   The changes alone are only used if the prediction is imprecise (standard deviations
   above π / 4), as a real change of more than π would be taken for a wrap.

Each voxel keeps the level it has in most volumes, so the solution in space stays the same.
In a later echo, changes of more than π between two volumes can remain where the shorter
echoes predict them, as after a head movement.
In voxels where the phase is mostly noise, the unwrapping stays unreliable.

This needs the ``EchoTime`` of every echo, and the workflow stops with an error if one is
missing.
If only some echoes of a run are selected, only those are unwrapped together.

**Single-echo runs** are unwrapped with ROMEO alone.
ROMEO unwraps one volume in space, guided by the magnitude data.
It then unwraps the other volumes over time, voxel by voxel: each is shifted by the multiple
of 2π that brings it closest to the volume next to it.
No change of more than π between two volumes is therefore left, and a true change of more
than π, as after a large head movement, is taken for a wrap.
In voxels where the phase is mostly noise, errors of this accumulate, and the series can
drift away from its true value. With a single echo, there is no shorter echo to compare
it with.

The unwrapped phase is used for the confounds and for phase regression.
The other phase derivatives are computed from the wrapped phase, and the susceptibility
maps have their own unwrapping step (see :ref:`workflows_qsm`).
Writing out the unwrapped phase (``--unwrap``) is not implemented yet, and the workflow
stops with an error if it is requested.


.. _workflows_phase_qc:

*********************
Phase Quality Control
*********************

The report shows the quality of the phase of each echo, and of its unwrapping
(see :ref:`phase_qc_reports`).
The metrics are computed in the BOLD reference space, within fMRIPrep's brain mask,
without the non-steady-state volumes:

- **Temporal SNR**. The tSNR of the magnitude is its mean over its standard deviation.
  The mean of the phase is arbitrary, so the tSNR of the phase is the inverse of its
  standard deviation, in radians. With thermal noise only, the standard deviation of the
  phase is the inverse of the SNR of the magnitude, so the two maps can be compared.
  Both series are linearly detrended, and the magnitude is not slice-timing corrected.
- **Phase derivative variance**, the phase quality map of `Rodriguez et al. (2011)
  <https://doi.org/10.1007/s11265-010-0536-z>`_: the variance of the wrapped phase
  differences along each in-plane axis, in the 3 x 3 voxels around each voxel, summed over
  the two axes and averaged over the volumes.
- **Wrap density**: the fraction of the volumes in which the phase, before unwrapping,
  differs by more than π between the voxel and one of its 6 neighbors.
- **Doubtful unwrapping**: a voxel is doubtful in a volume if, after unwrapping, it still
  differs by more than π from one of its 6 neighbors, or from the previous volume.
  Low-confidence voxels are doubtful in more than 10% of the volumes.
  This test is the same for ROMEO and warpkit: ROMEO's own quality map only describes
  one volume of a series, and warpkit does not write one. It cannot find a whole
  region that is off by 2π in every volume, except at its edges.
- **Field drift**: the linear trend of the phase over the run, divided by 2π and by the
  echo time. The map leaves out the low-confidence voxels.
- **Outliers**: the voxels of each volume that are further from their median over time
  than a multiple of their median absolute deviation, after linear detrending.
  The multiple depends on the number of volumes, as in AFNI's ``3dToutcount``.

For the temporal SNR, the field drift and the outliers, the phase of each voxel is
first unwrapped in time, so that unwrapping errors only count as doubtful unwrapping.
These metrics are only shown in the report: they are neither written as derivatives nor
added to the confounds.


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
The susceptibility maps (``--fqsm``, ``--epi-qsm``, ``--vein-mask``) are reconstructed in the run's original
grid, and resampled like the phase jolt, jump, and Laplacian (see :ref:`workflows_qsm`).
Surface output spaces and CIFTI outputs (``--cifti-output``) are sampled from the
derivatives in the anatomical reference (and, for the subcortical structures of CIFTI,
in its template), as fMRIPrep samples its BOLD series, with fMRIPrep's surfaces and
registration spheres.
fMRIPrep's good-voxels mask is used if it wrote one (with ``--project-goodvoxels``),
unless ``--ignore goodvoxels`` is given; it is never computed.
Series are written as functional GIFTI files and dense time series, and the 3D maps
(EPI-QSM and the fraction of volumes near wrapping) as shape GIFTI files and dense
scalar files.
The phase change itself wraps, so it is not sampled on surfaces or in CIFTI.


.. _workflows_qsm:

*************************************
Quantitative Susceptibility Mapping
*************************************

With ``--fqsm``, ``--epi-qsm`` or ``--vein-mask``, a quantitative susceptibility map is
reconstructed from every volume of a run, with QSMxT and fMRIPost-Phase's own steps, following the multi-echo
EPI-QSM pipeline of Kiersnowski et al. (2025, doi:10.1002/mrm.30267).
The echoes of a multi-echo run are combined, so the maps are built once per run, in the
workflow of its first echo, from the raw magnitude and phase of every echo
(without thermal denoising). The BOLD metadata must give ``MagneticFieldStrength``.
The phase of every echo is converted to radians with the same, fixed scale (see
:ref:`the phase units <workflows_phase_units>`); in other units, the workflow stops with
an error. All echoes must share one grid.
Without ``SliceEncodingDirection`` in the metadata, the slices are assumed to be along
the image's third axis, with a warning (an error with ``--error-on-warnings``).

Each volume is reconstructed in the run's original grid, before head-motion correction,
so that its slices are the acquired slices, and B0 has its direction in the scanner
(the voxel axes may be oblique to it):

1. **Field map**, with ``qsmxt fieldmap laplacian``: Laplacian phase unwrapping and, with
   several evenly spaced echoes, a nonlinear fit of the complex data, which also gives
   the noise of the field. With one echo, the field is the unwrapped phase divided by the
   echo time, and the noise is the inverse of the magnitude. Kiersnowski et al. found
   single-echo EPI-QSM unreliable at high acceleration factors: multi-echo data are
   strongly preferred.
2. **Background field removal**: 2D V-SHARP with discs in the slice planes (along the
   ``SliceEncodingDirection``), which also removes phase offsets that change from slice
   to slice in 2D EPI, then 3D V-SHARP, both with kernel radii from 20 mm down, then
   projection onto dipole fields (``qsmxt bgremove pdf``).
3. **Masks**: fMRIPrep's brain mask is brought onto the raw grid and eroded by one voxel.
   If fMRIPrep corrected the run's distortions with a fieldmap, its mask is on the
   corrected BOLD reference, so it is moved back into the distorted raw space, by
   inverting the mapping of the distortion correction (resampled as fMRIPrep resamples
   the BOLD series). The mask is moved with the head into each volume with the inverse
   of fMRIPrep's head-motion transform, and restricted to the voxels whose inverse noise
   is at least its mean over the field of view, and whose local field gradient is at
   most 13 standard deviations above its geometric mean.
4. **Dipole inversion**: nonlinear total variation (FANSI, ``qsmxt invert fansi``,
   regularization 2e-4, unit weights). With two-pass masking (the default), the inversion
   is repeated with the holes of the mask filled, and fills them.
   ``--qsm-one-pass`` leaves them empty, and about halves the time of the inversion.

The reconstruction takes far longer than the other derivatives: about 25 seconds of
computation per volume with a 96 x 96 x 64 matrix and 3 echoes, more with larger
matrices. The inversion scales poorly with threads, so ``--omp-nthreads`` volumes are
reconstructed at once, each on one thread (about 5.5 seconds per volume with 8 threads,
for that matrix), with about 1 kB of memory per voxel for each of them.
The susceptibility series is then resampled to each output space in a single
interpolation step, and EPI-QSM is its temporal (10% trimmed) mean there, without the
volumes whose framewise displacement exceeds ``--fd-thresh``. The mask of each volume is
resampled alike, and each voxel is averaged over the volumes whose resampled mask
contains it (above 0.5), so that the zeros outside the masks, blurred by interpolation
at their edges, are not averaged as susceptibility.


.. _workflows_veins:

*********
Vein Mask
*********

With ``--vein-mask``, veins are found in the EPI-QSM map (see :ref:`workflows_qsm`) of
each volume output space, as deoxygenated blood is paramagnetic:

1. fMRIPrep's FreeSurfer segmentation is brought onto the map, and the iron-rich deep gray
   matter (caudate, putamen, pallidum, accumbens, and ventral diencephalon), as
   paramagnetic as veins, is left out.
   Without the segmentation, it is not left out, with a warning (an error with
   ``--error-on-warnings``).
2. The background of the map is subtracted: around each voxel, a plane is fitted to the
   defined voxels, with Gaussian weights (standard deviation: 5 mm).
   Unlike an average, it follows gradients up to the edge of the brain.
   The susceptibility varies smoothly across the brain by as much as a vein changes a
   voxel, so the map itself is not thresholded.
3. The voxels whose difference is more than 3 robust standard deviations (from the median
   absolute deviation) above the median are the veins.

.. warning::

   At the usual resolutions of fMRI, most veins are smaller than a voxel, and the mask
   mostly finds the large ones, such as the internal cerebral veins, the vein of Galen and
   the straight sinus. Many pial veins are missed, as they lie at the edge of the brain
   mask, which the reconstruction erodes.
   Near air-tissue boundaries (for example, above the temporal bones), and in other iron or
   blood deposits, the mask includes voxels that are not veins.
   Compare it with the figure in the report before using it, and use ``--fd-thresh`` if
   the run has much head motion.

   The background and the threshold were chosen on 10 volumes of one subject (2 mm voxels,
   3 T, 5 echoes), without a reference segmentation of the veins, and may not suit other data.
   In that map, 17% of the voxels of the mask had a focal increase of R2*, as veins
   do, against 3% of the other voxels.

   The veins are found in each output space separately, so the masks of a run differ
   slightly between spaces, mostly by shifts of up to one voxel.
   Use the mask of the space the data are analyzed in.


*********
RETROICOR
*********


.. _workflows_regression:

****************
Phase Regression
****************

With ``--regression-method``, the signal of the magnitude that is linearly related to
the phase is removed.
Large, oriented veins change both the magnitude and the phase, while the randomly
oriented capillaries change the magnitude only, so this suppresses the signal of large
veins (Menon, 2002, doi:10.1002/mrm.10041; Stanley et al., 2021,
doi:10.1016/j.neuroimage.2020.117631), along with motion and breathing effects that both
series share.
There are two methods to fit the phase to the magnitude:

- ``ols`` (recommended): ordinary least squares.
  The fitted signal is the phase, scaled, so magnitude signal that is unrelated to the
  phase is kept.
  Where the phase is noisy, part of the signal of veins is kept too.
- ``odr``: orthogonal distance regression, which allows for noise in the phase, so it
  removes more of the signal of veins.
  It also removes magnitude signal that is unrelated to the phase, which can be nearly all
  of it (see the warning below).
  The steps follow `phaseprep <https://github.com/brettliem/phaseprep>`__ and the
  `phase-based denoising pipeline
  <https://github.com/idevicente/Phase-based_denoising_pipeline>`__.

In the BOLD reference space, for each echo and each voxel of fMRIPrep's brain mask:

1. The non-steady-state volumes are left out.
2. The magnitude (slice-timing corrected if fMRIPrep corrected the run) and the
   unwrapped phase are detrended with Legendre polynomials, of order
   1 + duration / 150 s, rounded. The phase is not slice-timing corrected, so with slice
   timing correction the two series may be offset by a fraction of the TR.
3. With ``odr``, the noise of both series is estimated as their standard deviation above
   a cutoff frequency. By default, the cutoff is 1.1 times the respiration peak of the
   phase: the most common peak frequency over voxels, from 0.25 Hz.
   It is at most 90% of the Nyquist frequency.
   With a TR of 1.8 s or more, respiration cannot be found this way, and the cutoff is
   0.15 Hz (or 90% of the Nyquist frequency, if lower).
   Use ``--noise-filter`` to set the cutoff, in Hz.
4. A line is fitted to the two series. With ``odr``, the errors of both series are
   weighted by those standard deviations.
5. The fitted magnitude (``desc-phaseNoise``) is subtracted from the magnitude
   (``desc-microvascular``).

The denoised magnitude keeps its mean and slow trends, so remove trends in later analyses
as usual. It is unchanged outside the brain mask, in the non-steady-state volumes, and in
voxels where either series does not vary or has values that are not finite.

.. note::

   Noise in the phase that is unrelated to the magnitude makes the slope of ordinary least
   squares smaller, by the share of that noise in the variance of the phase.
   If half of the variance of the phase is such noise, about half of the signal of the vein
   remains.
   ``desc-microvascular`` can therefore still have signal of large veins, mostly
   where the phase is noisy.
   Any signal in the phase that the magnitude does not share, such as breathing, counts as
   noise here.

.. warning::

   Orthogonal distance regression (``odr``) also removes magnitude signal that is
   unrelated to the phase, as the fitted points depend on both series.
   In voxels where the two series are related, with similar signal-to-noise ratios, about
   half of the unrelated magnitude signal is removed. Where only the magnitude exceeds
   its noise, most of it is.
   In one multi-echo run with a TR of 1.761 s, it removed more than half of the magnitude
   variance in 8% to 14% of the voxels, depending on the echo, and in 6% to 9% of them
   after the magnitude was shifted in time, so that it was no longer related to the phase.
   With ordinary least squares, these were at most 0.6% and 0% of the voxels.

   The result also depends strongly on the noise cutoff.
   In one run with a TR of 0.878 s, the estimated cutoff (0.33 Hz) removed 0.9% of the
   magnitude variance of the median voxel, and a cutoff of 0.15 Hz removed 28%, although
   the phase explained only 0.3% of it by ordinary correlation.
   Take particular care with long TRs, where the cutoff cannot exclude respiration,
   and compare ``desc-phaseNoise`` with the effects of interest before using the
   denoised series.


*******************
Phase Jolt and Jump
*******************


**************************************
Complex Independent Component Analysis
**************************************


*******************
Confound Extraction
*******************
