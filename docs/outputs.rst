.. include:: links.rst

.. _outputs:

---------------------------
Outputs of *fMRIPost-Phase*
---------------------------

*fMRIPost-Phase* outputs conform to the :abbr:`BIDS (brain imaging data structure)`
Derivatives specification (see `BIDS Derivatives`_, along with the
upcoming `BEP 011`_ and `BEP 012`_).
*fMRIPost-Phase* generates three broad classes of outcomes:

1.  **Visual QA (quality assessment) reports**:
    One :abbr:`HTML (hypertext markup language)` per subject,
    that allows the user a thorough visual assessment of the quality
    of processing and ensures the transparency of *fMRIPost-Phase* operation.

2.  **ICA outputs**:
    Outputs from the independent component analysis (ICA).
    For example, the mixing matrix and component weight maps.

3.  **Derivatives (denoised data)**:
    Denoised fMRI data in the requested output spaces and resolutions.

4.  **Confounds**:
    Time series of ICA components classified as noise.


Layout
------

Assuming fMRIPost-Phase is invoked with::

    fmripost_phase <input_dir>/ <output_dir>/ participant [OPTIONS]

The outputs will be a `BIDS Derivatives`_ dataset of the form::

    <output_dir>/
      logs/
      sub-<label>/
      sub-<label>.html
      dataset_description.json
      .bidsignore

For each participant in the dataset,
a directory of derivatives (``sub-<label>/``)
and a visual report (``sub-<label>.html``) are generated.
The log directory contains `citation boilerplate`_ text.
``dataset_description.json`` is a metadata file in which fMRIPost-Phase
records metadata recommended by the BIDS standard.


Visual Reports
--------------

*fMRIPost-Phase* outputs summary reports,
written to ``<output dir>/fmripost_phase/sub-<label>.html``.
These reports provide a quick way to make visual inspection of the results easy.

.. _phase_qc_reports:

**Phase quality control**.
Four figures per run (per echo, for multi-echo runs) show the quality of the phase data:

- ``desc-tsnr``: the temporal SNR of the magnitude and of the phase.
- ``desc-unwrapping``: the phase quality, the density of the phase wraps, and the voxels
  where the unwrapping is doubtful.
- ``desc-fieldDrift``: the linear drift of the magnetic field over the run, in Hz.
- ``desc-phaseOutliers``: for each volume, the percentage of outlier voxels in the phase
  and magnitude, the percentage of voxels whose unwrapping is doubtful, the median field
  change, and the framewise displacement.

See :ref:`workflows_phase_qc` for how they are computed.


Derivatives of *fMRIPost-Phase* (denoised data)
-----------------------------------------------

Derivative data are written to
``<output dir>/sub-<label>/``.
The `BIDS Derivatives`_ specification describes the naming and metadata conventions we follow.

Functional derivatives
~~~~~~~~~~~~~~~~~~~~~~

The derivatives below are written in each output space requested with ``--output-spaces``
(by default, only the BOLD reference space; see :ref:`output-spaces`).
Derivatives in the BOLD reference space have no ``space`` entity, as fMRIPrep's;
the others have the space's entities (e.g., ``space-T1w`` or
``space-MNI152NLin6Asym_res-2``) after ``<source_entities>``.
``<source_entities>`` are those of the raw magnitude series, without ``part``.
The sidecar JSON files list the files each derivative was computed from (``Sources``).

On surface output spaces (e.g., ``fsnative``, ``fsLR:den-32k``), each derivative is
written per hemisphere, with ``hemi-L`` or ``hemi-R`` before the space's entities: series
as functional GIFTI files (``.func.gii``), and 3D maps as shape GIFTI files
(``.shape.gii``).
With ``--cifti-output``, series are also written as CIFTI dense time series
(``space-fsLR_den-91k_..._bold.dtseries.nii``), and maps as dense scalar files
(``.dscalar.nii``), each with a JSON sidecar.
The phase change (``desc-deltaPhase``) wraps, so it is not written on surfaces or in CIFTI.

**Unwrapped phase data**.
Writing out unwrapped phase data (``--unwrap``) is not implemented yet.
The phase is still unwrapped internally, for the confounds and phase regression
(see :ref:`workflows_unwrap`).

**Phase regression outputs**.
With ``--regression-method``, the results of the phase regression
(see :ref:`workflows_regression`) are stored in the ``func/`` subfolder::

  sub-<label>/
    func/
      # The magnitude BOLD series without the phase-related signal,
      # attributed to large veins (macrovascular suppression)
      <source_entities>[_space-<label>]_part-mag_desc-microvascular_bold.nii.gz
      <source_entities>[_space-<label>]_part-mag_desc-microvascular_bold.json
      # The phase-related signal that was removed, in the units of the magnitude
      # This can be used as a voxelwise confound with the original magnitude
      <source_entities>_part-phase_desc-phaseNoise_bold.nii.gz
      <source_entities>_part-phase_desc-phaseNoise_bold.json

``desc-microvascular`` names the aim of the correction, not a guarantee: signal of large
veins can remain, and other signal can be removed (see :ref:`workflows_regression`).

**LayNII phase outputs**.
LayNII phase outputs are stored in the ``func/`` subfolder::

  sub-<label>/
    func/
      # If --jump is enabled
      <source_entities>_part-phase_desc-jump_bold.nii.gz
      <source_entities>_part-phase_desc-jump_bold.json

      # If --jolt is enabled
      <source_entities>_part-phase_desc-jolt_bold.nii.gz
      <source_entities>_part-phase_desc-jolt_bold.json

      # If --laplacian is enabled
      <source_entities>_part-phase_desc-laplacian_bold.nii.gz
      <source_entities>_part-phase_desc-laplacian_bold.json

**Temporal phase change**.
With ``--delta-phase``, the temporal phase change (δφ) of each volume is computed
by complex division, relative to the middle steady-state volume,
and stored in the ``func/`` subfolder::

  sub-<label>/
    func/
      <source_entities>[_space-<label>]_part-phase_desc-deltaPhase_bold.nii.gz
      <source_entities>[_space-<label>]_part-phase_desc-deltaPhase_bold.json
      <source_entities>[_space-<label>]_part-phase_desc-deltaPhaseWrap_boldmap.nii.gz
      <source_entities>[_space-<label>]_part-phase_desc-deltaPhaseWrap_boldmap.json

Following [Chen2016]_ and [Chen2018]_, δφ is the angle of the ratio of each volume
to the reference volume, as unit-magnitude complex numbers,
``Arg(exp(iφ_t) / exp(iφ_ref))``, in radians, wrapped to [-π, π].
As in [Chen2019]_, the reference is the middle volume of the series
(here, of its steady-state volumes).
The static phase of each voxel cancels in the ratio, so δφ is a derivative of the data,
not a model.
The non-steady-state volumes are kept, as in the other outputs.

δφ is not unwrapped in time, so it is a circular quantity, not a linear one.
It can be analyzed like a BOLD series (for example, with a standard GLM or for
functional connectivity) only in voxels where it stays well below π in magnitude
throughout the run, so that it never wraps.
The papers above rely on that condition, which can fail with slow field drift,
residual head motion, physiological field changes (larger at high field strength),
and in voxels near air-tissue boundaries or large veins.
Where the magnitude is low, the phase is dominated by noise and δφ is spread around
the whole circle: such voxels should be masked out in any case.
A single wrap is a jump of 2π, which overwhelms a BOLD effect in a GLM
or a correlation.

To find the voxels where δφ can be treated as a linear signal, the ``deltaPhaseWrap``
map gives, for each voxel, the fraction of the steady-state volumes in which
``|δφ| > π/2``, between 0 and 1.
Voxels where it is above 0 are near wrapping or dominated by noise,
and should be excluded (or the fraction thresholded) before a linear analysis of δφ.
The map is computed in each output space from the δφ in that space.

The division uses the phase alone, but the phase it divides has been resampled
(for head motion, distortion correction, and the output space) through the real and
imaginary parts of the magnitude and phase data, as every phase output is,
so that interpolation does not blend values across phase wraps.
Interpolation therefore weights neighboring voxels by their magnitude.
[Chen2019]_ realigned the phase with the magnitude's head-motion parameters before
the division, without stating how the phase was interpolated.

**Susceptibility maps (fQSM and EPI-QSM)**.
With ``--fqsm``, a quantitative susceptibility map is reconstructed from every volume
(functional QSM); with ``--epi-qsm``, the temporal mean of these maps is written
(EPI-QSM). Both are in ppm, and stored in the ``func/`` subfolder::

  sub-<label>/
    func/
      # If --fqsm is enabled
      <source_entities>[_space-<label>]_desc-fQSM_Chimap.nii.gz
      <source_entities>[_space-<label>]_desc-fQSM_Chimap.json

      # If --epi-qsm is enabled
      <source_entities>[_space-<label>]_Chimap.nii.gz
      <source_entities>[_space-<label>]_Chimap.json

The echoes of a multi-echo run are combined, so these outputs have neither an ``echo``
nor a ``part`` entity, unless one echo is processed on its own (``--echo-idx``), whose
maps keep its ``echo`` entity. The fQSM series is 4D (``Chimap`` is otherwise a 3D map),
and keeps the non-steady-state volumes, as the other outputs do.
EPI-QSM averages the steady-state volumes, in each voxel over the volumes whose mask
(resampled with the series) contains it, and is zero in voxels within fewer than half of
the volume masks. The average is a 10% trimmed mean: the lowest and highest 10% of the
values of each voxel are left out, so that a few volumes with artifacts (a failed
reconstruction, motion within a volume, corrupted slices) do not bias it.
With ``--fd-thresh``, the volumes whose framewise displacement (from fMRIPrep's
confounds) exceeds the threshold, in mm, are left out of the average; their indices
(counting from 0) are listed in the sidecar's ``ExcludedVolumes``.
The sidecar's ``VolumeOutlierScores`` scores how much each steady-state volume differs
from the others (the robust z-score of its root mean square difference from the
voxelwise median, null for the non-steady-state volumes): volumes with high scores are
worth inspecting in the fQSM series. In the fQSM series, voxels outside a volume's mask are zero before
resampling, and blend with their neighbors at the mask's edge after it.
The sidecars give the echo times and field strength the maps were reconstructed with.
The susceptibility is not referenced to any region: subtract the mean of a reference
region (for example, cerebrospinal fluid) before comparing absolute values across runs.
Within a run, fQSM is analyzed like a BOLD series, and a positive BOLD response is
expected to appear as a negative susceptibility change [Lancione2021]_.
See :ref:`workflows_qsm` for how the maps are reconstructed.

**Vein mask**.
With ``--vein-mask``, a mask of the veins, found in the EPI-QSM map, is stored in the
``func/`` subfolder, with the same entities as the susceptibility maps::

  sub-<label>/
    func/
      <source_entities>[_space-<label>]_desc-veinmask_mask.nii.gz
      <source_entities>[_space-<label>]_desc-veinmask_mask.json

It can be used to leave out or down-weight the voxels with large veins, without changing
the data as phase regression does.
The mask is found in the EPI-QSM map of each volume output space, and is not written on
surfaces or in CIFTI.
It does not need ``--epi-qsm``, which only controls whether the map is written.
See :ref:`workflows_veins` for how the veins are found, and the limits of the mask.

**Complex-ICA derivatives**.
GIFT complex ICA (``--gift-dimensionality``) is not implemented yet,
and the workflow stops with an error if it is requested.
When implemented, its outputs will be stored in the ``func/`` subfolder::

  sub-<label>/
    func/
      <source_entities>_part-mag_desc-gift_mixing.tsv
      <source_entities>_part-mag_desc-gift_mixing.json
      <source_entities>_part-phase_desc-gift_mixing.tsv
      <source_entities>_part-phase_desc-gift_mixing.json
      <source_entities>_part-mag_desc-gift_components.nii.gz
      <source_entities>_part-mag_desc-gift_components.json
      <source_entities>_part-phase_desc-gift_components.nii.gz
      <source_entities>_part-phase_desc-gift_components.json

**Extracted confounding time series**.
For each :abbr:`BOLD (blood-oxygen level dependent)` run processed with *fMRIPost-Phase*,
an accompanying *confounds* file will be generated.

*fMRIPost-Phase* outputs a set of confounds that can be used to denoise the data.
These are stored in a TSV file (``desc-confounds_timeseries.tsv``) and a JSON file
(``desc-confounds_timeseries.json``) that contains metadata about the confounds.
Each echo of a multi-echo run has its own confounds file, with the run's ``echo`` entity.

Confounds are saved as a :abbr:`TSV (tab-separated value)` file::

  sub-<label>/
    func/
      <source_entities>_desc-confounds_timeseries.tsv
      <source_entities>_desc-confounds_timeseries.json

**CompCor confounds**.
:abbr:`CompCor (Component Based Noise Correction)` is a :abbr:`PCA (principal component analysis)`,
hence component-based, noise pattern recognition method.
In the method, principal components are calculated within an :abbr:`ROI (Region of Interest)`
that is unlikely to include signal related to neuronal activity, such as :abbr:`CSF (cerebro-spinal fluid)`
and :abbr:`WM (white matter)` masks.
Signals extracted from CompCor components can be further regressed out from the fMRI data with a
denoising procedure [Behzadi2007]_.

- ``h_comp_cor_XX``: noise components as calculated using HighCor.
- ``highcor``: mean time series from the high-variance voxels identified by HighCor.


Confounds and "carpet"-plot on the visual reports
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The visual reports provide several sections per task and run to aid designing
a denoising strategy for subsequent analysis.
Some of the estimated confounds are plotted with a "carpet" visualization of the
:abbr:`BOLD (blood-oxygen level-dependent)` time series [Power2017]_.
An example of these plots follows:

See implementation on :func:`~fmripost_phase.workflows.confounds.init_bold_confs_wf`.


References
----------

.. [Behzadi2007] Behzadi Y, Restom K, Liau J, Liu TT (2007). A component based noise
   correction method (CompCor) for BOLD and perfusion based fMRI. *NeuroImage*
   37(1):90-101.
   doi:`10.1016/j.neuroimage.2007.04.042 <https://doi.org/10.1016/j.neuroimage.2007.04.042>`_
.. [Chen2016] Chen Z, Calhoun V (2016). T2* phase imaging and processing for brain
   functional magnetic susceptibility (χ) mapping. *Biomedical Physics & Engineering
   Express* 2(2):025015. doi:`10.1088/2057-1976/2/2/025015
   <https://doi.org/10.1088/2057-1976/2/2/025015>`_
.. [Chen2018] Chen Z, Robinson J, Calhoun V (2018). Brain functional BOLD perturbation
   modelling for forward fMRI and inverse mapping. *PLoS ONE* 13(1):e0191266.
   doi:`10.1371/journal.pone.0191266 <https://doi.org/10.1371/journal.pone.0191266>`_
.. [Chen2019] Chen Z, Fu Z, Calhoun V (2019). Phase fMRI reveals more sparseness and
   balance of rest brain functional connectivity than magnitude fMRI.
   *Frontiers in Neuroscience* 13:204.
   doi:`10.3389/fnins.2019.00204 <https://doi.org/10.3389/fnins.2019.00204>`_
.. [Lancione2021] Lancione M, Costagli M, Handjaras G, Tosetti M, Ricciardi E,
   Pietrini P, Cecchetti L (2021). Complementing canonical fMRI with functional
   Quantitative Susceptibility Mapping (fQSM) in modern neuroimaging research.
   *NeuroImage* 244:118574.
   doi:`10.1016/j.neuroimage.2021.118574 <https://doi.org/10.1016/j.neuroimage.2021.118574>`_
.. [Power2017] Power JD (2017). A simple but useful way to assess fMRI scan qualities.
   *NeuroImage* 154:150-158.
   doi:`10.1016/j.neuroimage.2016.08.009 <https://doi.org/10.1016/j.neuroimage.2016.08.009>`_
