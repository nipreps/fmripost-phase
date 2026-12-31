# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2026 The NiPreps Developers <nipreps@gmail.com>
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
"""Interfaces for quantitative susceptibility mapping (QSM)."""

import os

import nibabel as nb
import numpy as np
from nipype import logging
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)
from scipy import ndimage

LOGGER = logging.getLogger('nipype.interface')


class _VSHARPInputSpec(BaseInterfaceInputSpec):
    in_file = File(
        exists=True,
        mandatory=True,
        desc='Total field map, 3D or 4D (volumes on the last axis)',
    )
    mask_file = File(exists=True, mandatory=True, desc='3D brain mask')
    dimensions = traits.Enum(
        '3d',
        '2d',
        usedefault=True,
        desc='3D V-SHARP with spheres, or 2D V-SHARP with discs in each slice',
    )
    slice_encoding_direction = traits.Enum(
        'k',
        'k-',
        'j',
        'j-',
        'i',
        'i-',
        usedefault=True,
        desc='Slice-encoding direction (BIDS SliceEncodingDirection), for 2D V-SHARP',
    )
    radii = traits.List(
        traits.Float,
        desc='Kernel radii, in mm (default: from max_radius down, in voxel steps)',
    )
    max_radius = traits.Float(
        20.0,
        usedefault=True,
        desc='Largest kernel radius, in mm, when radii is not given',
    )
    threshold = traits.Range(
        0.0,
        1.0,
        value=0.05,
        exclude_low=True,
        exclude_high=True,
        usedefault=True,
        desc='Truncation threshold of the deconvolution, between 0 and 1 (exclusive)',
    )


class _VSHARPOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Local field map, in the units of the input')
    out_mask = File(exists=True, desc='Eroded mask, where the local field is defined')


class VSHARP(SimpleInterface):
    """Remove the background field with V-SHARP, in 3D or slice by slice in 2D.

    See :func:`fmripost_phase.utils.qsm.vsharp`. The field map should be in the
    acquisition (unresampled) space, so that its slices are the acquired slices.
    """

    input_spec = _VSHARPInputSpec
    output_spec = _VSHARPOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.utils.qsm import default_radii, vsharp

        field_img = nb.load(self.inputs.in_file)
        mask_img = nb.load(self.inputs.mask_file)
        if not np.allclose(field_img.affine, mask_img.affine, atol=1e-3):
            raise ValueError('The field map and the mask are not in the same space.')

        voxel_size = np.asarray(field_img.header.get_zooms()[:3], dtype=float)
        slice_axis = None
        if self.inputs.dimensions == '2d':
            slice_axis = 'ijk'.index(self.inputs.slice_encoding_direction[0])

        kernel_axes = [ax for ax in range(3) if ax != slice_axis]
        if isdefined(self.inputs.radii) and self.inputs.radii:
            radii = list(self.inputs.radii)
        else:
            radii = default_radii(voxel_size[kernel_axes], max_radius=self.inputs.max_radius)

        local_field, out_mask = vsharp(
            field_img.get_fdata(dtype=np.float32),
            np.asanyarray(mask_img.dataobj),
            voxel_size,
            radii=radii,
            threshold=self.inputs.threshold,
            slice_axis=slice_axis,
        )

        self._results['out_file'] = os.path.abspath('local_field.nii.gz')
        out_img = nb.Nifti1Image(
            local_field.astype(np.float32),
            field_img.affine,
            field_img.header,
        )
        out_img.set_data_dtype(np.float32)
        out_img.header.set_slope_inter(1, 0)
        out_img.to_filename(self._results['out_file'])

        self._results['out_mask'] = os.path.abspath('local_field_mask.nii.gz')
        mask_out = nb.Nifti1Image(out_mask.astype(np.uint8), mask_img.affine, mask_img.header)
        mask_out.set_data_dtype(np.uint8)
        mask_out.header.set_slope_inter(1, 0)
        mask_out.to_filename(self._results['out_mask'])
        return runtime


def _write(data, affine, path, dtype=np.float32):
    """Write ``data`` as a NIfTI image, unscaled, and return its path as a string."""
    img = nb.Nifti1Image(np.asarray(data, dtype=dtype), affine)
    img.set_data_dtype(dtype)
    img.header.set_slope_inter(1, 0)
    img.to_filename(path)
    return str(path)


def _run_qsmxt(args, n_threads, cwd):
    """Run one ``qsmxt`` subcommand, and raise its error output if it fails."""
    import shutil
    import subprocess

    qsmxt = shutil.which('qsmxt')
    if qsmxt is None:
        raise RuntimeError('qsmxt (https://github.com/QSMxT/QSMxT) is not on the PATH.')

    env = {**os.environ, 'RAYON_NUM_THREADS': str(n_threads), 'NO_COLOR': '1'}
    result = subprocess.run(
        [qsmxt, *[str(arg) for arg in args]],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f'qsmxt {" ".join(str(arg) for arg in args[:2])} failed '
            f'(exit code {result.returncode}):\n{result.stderr[-4000:]}'
        )


class _MaskToRawInputSpec(BaseInterfaceInputSpec):
    mask_file = File(
        exists=True,
        mandatory=True,
        desc="fMRIPrep's brain mask, on its (distortion-corrected) BOLD reference",
    )
    bold_file = File(exists=True, mandatory=True, desc='Raw BOLD series, for its grid')
    metadata = traits.Dict(
        mandatory=True,
        desc='Metadata of the BOLD series (phase encoding, readout time)',
    )
    run2fmap_xfm = File(exists=True, desc='Transform from the run boldref to the fieldmap')
    fmap_coeffs = InputMultiObject(
        File(exists=True),
        desc='B-spline coefficients of the fieldmap fMRIPrep corrected the run with',
    )
    fallback_trt = traits.Either(
        None,
        'estimated',
        traits.Float,
        usedefault=True,
        desc="fMRIPrep's --fallback-total-readout-time, for missing readout metadata",
    )
    erode = traits.Int(1, usedefault=True, desc='Voxels to erode the mask by')


class _MaskToRawOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Brain mask on the raw grid, with its distortions')


class MaskToRaw(SimpleInterface):
    """Bring fMRIPrep's brain mask onto the raw grid of a run, with its distortions.

    fMRIPrep's mask is on its BOLD reference, which is distortion-corrected when a
    fieldmap was applied, while QSM is reconstructed from the raw, distorted data.
    An image of its own voxel coordinates on the raw grid is resampled to the BOLD
    reference as the BOLD series is (with :class:`~.nipost.NiPostResample`, without head
    motion), which gives, for each voxel of the reference, the raw voxel it is sampled
    from. That mapping is inverted
    (:func:`~fmripost_phase.utils.qsm.invert_mapping`) to bring the mask onto the raw
    grid. Voxels whose place cannot be found accurately (where the distortion folds the
    image) are left out. Without a fieldmap, the mask is only resampled to the raw grid.
    The mask is then eroded, as in Kiersnowski et al. (2025).
    """

    input_spec = _MaskToRawInputSpec
    output_spec = _MaskToRawOutputSpec

    def _run_interface(self, runtime):
        from fmripost.interfaces.nipost import NiPostResample

        from fmripost_phase.utils.qsm import invert_mapping

        raw = nb.load(self.inputs.bold_file)
        shape = raw.shape[:3]
        mask_img = nb.load(self.inputs.mask_file)

        coordinates = np.stack(
            np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing='ij'),
            axis=-1,
        )
        coords_file = os.path.abspath('raw_coordinates.nii.gz')
        nb.Nifti1Image(coordinates, raw.affine).to_filename(coords_file)

        resample = NiPostResample(
            bold_file=coords_file,
            metadata=self.inputs.metadata,
            target_ref=self.inputs.mask_file,
            fallback_trt=self.inputs.fallback_trt,
            order=1,
        )
        if self.inputs.fmap_coeffs:
            resample.inputs.fmap_coeffs = self.inputs.fmap_coeffs
            resample.inputs.run2fmap_xfm = self.inputs.run2fmap_xfm

        mapped = nb.load(resample.run(cwd=runtime.cwd).outputs.out_file).get_fdata()
        mask, residual = invert_mapping(
            mapped,
            np.asanyarray(mask_img.dataobj) > 0,
            mask_img.affine,
            raw.affine,
            shape,
        )
        # Where the distortion folds the image, the mapping cannot be inverted: those
        # voxels are left out of the mask, as their place in the raw data is unknown
        unresolved = mask & (residual > 0.5)
        if unresolved.any():
            runtime.stdout = (
                f'{unresolved.sum()} voxels of the mask ({unresolved.mean() * 100:.2f}% of '
                'the grid) could not be mapped back to the raw grid accurately, and were '
                'left out of it.'
            )
            mask &= ~unresolved

        if self.inputs.erode:
            mask = ndimage.binary_erosion(mask, iterations=self.inputs.erode)

        self._results['out_file'] = _write(
            mask,
            raw.affine,
            os.path.abspath('qsm_raw_mask.nii.gz'),
            dtype=np.uint8,
        )
        return runtime


class _QSMSeriesInputSpec(BaseInterfaceInputSpec):
    magnitude = traits.List(
        File(exists=True),
        mandatory=True,
        minlen=1,
        desc='Magnitude series of each echo, in the native space of the run',
    )
    phase = traits.List(
        File(exists=True),
        mandatory=True,
        minlen=1,
        desc=(
            'Raw wrapped phase series of each echo, matching the magnitude, in radians or '
            'in Siemens units ([-4096, 4095], often stored as uint16 with a scale factor)'
        ),
    )
    echo_times = traits.List(
        traits.Float,
        mandatory=True,
        minlen=1,
        desc='Echo time of each echo, in seconds',
    )
    field_strength = traits.Float(mandatory=True, desc='Magnetic field strength, in tesla')
    mask_file = File(
        exists=True,
        desc='Brain mask in the native space (default: from the temporal mean magnitude)',
    )
    hmc_xfm = File(
        exists=True,
        desc=(
            "fMRIPrep's head-motion transforms (orig -> boldref), to move the brain mask "
            'with the head in each volume'
        ),
    )
    slice_encoding_direction = traits.Enum(
        'k',
        'k-',
        'j',
        'j-',
        'i',
        'i-',
        usedefault=True,
        desc='Slice-encoding direction (BIDS SliceEncodingDirection), for 2D V-SHARP',
    )
    max_radius = traits.Float(
        20.0,
        usedefault=True,
        desc='Largest V-SHARP kernel radius, in mm',
    )
    mflg_lambda = traits.Float(
        13.0,
        usedefault=True,
        desc='Threshold of the magnitude of the local field gradient, in standard deviations',
    )
    two_pass = traits.Bool(
        True,
        usedefault=True,
        desc='Fill the holes of the inversion mask from a second inversion (two-pass masking)',
    )
    n_threads = traits.Int(
        1,
        usedefault=True,
        nohash=True,
        desc='Threads in all, shared by the volumes reconstructed at once',
    )
    threads_per_volume = traits.Int(
        1,
        usedefault=True,
        nohash=True,
        desc=(
            "Threads of qsmxt for each volume: qsmxt's inversion scales poorly with threads, "
            'so one volume per thread gets the most volumes done (but needs the most memory)'
        ),
    )


class _QSMSeriesOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Susceptibility series, in ppm')
    mask_file = File(exists=True, desc='Brain mask the reconstruction started from')
    volume_masks = File(
        exists=True,
        desc='Mask of the voxels defined in each volume of the susceptibility series',
    )


class QSMSeries(SimpleInterface):
    """Reconstruct a susceptibility map from every volume of an EPI series.

    Each volume is reconstructed on its own, in the native space of the run, following
    Kiersnowski et al. (2025):

    1. Field map, with *QSMxT* (``qsmxt fieldmap laplacian``): Laplacian unwrapping and,
       with several evenly spaced echoes, MEDI's nonlinear fit of the complex data,
       which also gives a noise map. With one echo, the field is the unwrapped phase
       divided by the echo time, and the noise map is the inverse of the magnitude.
    2. Background field removal: 2D V-SHARP in the slice planes, then 3D V-SHARP
       (:func:`~fmripost_phase.utils.qsm.vsharp`), then projection onto dipole fields
       with *QSMxT* (``qsmxt bgremove pdf``) for the remaining background field.
    3. Masks: the brain mask, moved with the head in each volume (with ``hmc_xfm``), less
       the voxels with a high noise or a steep local field.
    4. Dipole inversion with *QSMxT*'s FANSI nonlinear total variation
       (``qsmxt invert fansi``, alpha 2e-4), with unit weights. With two-pass masking, it
       is run again with the mask's holes filled, and fills the holes of the first.

    The susceptibility is in ppm, and is not referenced to any region.
    """

    input_spec = _QSMSeriesInputSpec
    output_spec = _QSMSeriesOutputSpec

    def _run_interface(self, runtime):
        import shutil
        from concurrent.futures import ThreadPoolExecutor, as_completed

        from fmripost_phase.utils.qsm import (
            b0_direction,
            default_radii,
            evenly_spaced,
            phase_scale,
            qsm_workers,
            run_mask,
            to_reference,
            to_volume,
            two_pass_masks,
            vsharp,
        )

        n_echoes = len(self.inputs.magnitude)
        if len(self.inputs.phase) != n_echoes or len(self.inputs.echo_times) != n_echoes:
            raise ValueError(
                f'Got {n_echoes} magnitude series, {len(self.inputs.phase)} phase series '
                f'and {len(self.inputs.echo_times)} echo times: there must be one of each '
                'per echo.'
            )

        ref_img = nb.load(self.inputs.magnitude[0])
        affine = ref_img.affine
        # The echoes are fit voxel by voxel, so they must share a grid
        for path in [*self.inputs.magnitude, *self.inputs.phase]:
            img = nb.load(path)
            if img.shape[:3] != ref_img.shape[:3] or not np.allclose(
                img.affine,
                affine,
                atol=1e-3,
            ):
                raise ValueError(
                    f'{path} is not on the grid of {self.inputs.magnitude[0]}: every echo '
                    'of the magnitude and phase must have the same shape and affine.'
                )

        magnitude = np.stack(
            [nb.load(f).get_fdata(dtype=np.float32) for f in self.inputs.magnitude],
            axis=-1,
        )
        # Every echo with the same, fixed scale, decided from all the echoes together,
        # so the phase offsets between echoes hold
        phase = np.stack(
            [nb.load(f).get_fdata(dtype=np.float32) for f in self.inputs.phase],
            axis=-1,
        )
        phase *= np.float32(phase_scale(*np.moveaxis(phase, -1, 0)))
        if magnitude.ndim != 5 or phase.shape != magnitude.shape:
            raise ValueError(
                f'The magnitude ({magnitude.shape[:-1]}) and phase ({phase.shape[:-1]}) '
                'series must be 4D, with the same shape.'
            )

        n_vols = magnitude.shape[3]
        motion = None
        if isdefined(self.inputs.hmc_xfm):
            import nitransforms as nt

            motion = np.asarray(nt.linear.load(self.inputs.hmc_xfm).matrix).reshape(-1, 4, 4)
            if len(motion) != n_vols:
                raise ValueError(
                    f'{self.inputs.hmc_xfm} has {len(motion)} head-motion transforms, '
                    f'for {n_vols} volumes.'
                )

        if isdefined(self.inputs.mask_file):
            mask = np.asanyarray(nb.load(self.inputs.mask_file).dataobj) > 0
        elif motion is not None:
            # From the motion-corrected mean, so the mask is not blurred by motion
            mean = np.mean(
                [
                    to_reference(magnitude[:, :, :, i_vol, 0], motion[i_vol], affine)
                    for i_vol in range(n_vols)
                ],
                axis=0,
            )
            mask = run_mask(mean, affine)
        else:
            mask = run_mask(magnitude[..., 0].mean(axis=3), affine)

        self._results['mask_file'] = _write(
            mask,
            affine,
            os.path.abspath('qsm_mask.nii.gz'),
            dtype=np.uint8,
        )

        voxel_size = np.asarray(ref_img.header.get_zooms()[:3], dtype=float)
        slice_axis = 'ijk'.index(self.inputs.slice_encoding_direction[0])
        in_plane = [ax for ax in range(3) if ax != slice_axis]
        radii_2d = default_radii(voxel_size[in_plane], max_radius=self.inputs.max_radius)
        radii_3d = default_radii(voxel_size, max_radius=self.inputs.max_radius)
        b0 = [f'{value:.6f}' for value in b0_direction(affine)]
        tes = [f'{te:.6f}' for te in self.inputs.echo_times]
        complex_fit = evenly_spaced(self.inputs.echo_times)
        threads, n_workers = qsm_workers(
            self.inputs.n_threads,
            self.inputs.threads_per_volume,
            n_vols,
        )

        work = os.path.abspath('qsm_volumes')
        os.makedirs(work, exist_ok=True)
        # Unit weights for the inversion, as in Kiersnowski et al. (2025)
        ones_file = _write(np.ones(mask.shape), affine, os.path.join(work, 'ones.nii'))
        # The echo time the inversion converts the field to phase at: the echo spacing
        # matches the complex fit's phase per echo spacing
        fansi_te = 'spacing' if n_echoes > 1 else 'first'

        def reconstruct(i_vol):
            """Reconstruct one volume, in a folder of its own, removed once it is done."""
            vol_dir = os.path.join(work, f'vol-{i_vol:05d}')
            os.makedirs(vol_dir, exist_ok=True)

            def path(name):
                return os.path.join(vol_dir, name)

            # The brain mask, where the head is in this volume
            volume_mask = mask if motion is None else to_volume(mask, motion[i_vol], affine)
            mask_file = _write(volume_mask, affine, path('mask.nii'), dtype=np.uint8)
            magnitude_file = _write(magnitude[:, :, :, i_vol], affine, path('magnitude.nii'))
            phase_file = _write(phase[:, :, :, i_vol], affine, path('phase.nii'))

            # 1. Field map, in ppm
            args = [
                'fieldmap',
                'laplacian',
                phase_file,
                '--mask',
                mask_file,
                '--output',
                path('field.nii'),
                '--magnitude',
                magnitude_file,
                '--tes',
                *tes,
                '--b0',
                self.inputs.field_strength,
                '--field-mask-output',
                path('field_mask.nii'),
            ]
            if complex_fit:
                args += [
                    '--b0-estimation',
                    'complex-fit',
                    '--complex-fit-noise-output',
                    path('noise.nii'),
                ]

            _run_qsmxt(args, threads, vol_dir)
            field = nb.load(path('field.nii')).get_fdata()
            field_mask = np.asanyarray(nb.load(path('field_mask.nii')).dataobj) > 0
            field_mask &= volume_mask
            if complex_fit:
                noise = nb.load(path('noise.nii')).get_fdata()
            else:
                # Phase noise is inversely proportional to the magnitude
                combined = np.sqrt((magnitude[:, :, :, i_vol] ** 2).sum(axis=-1))
                with np.errstate(divide='ignore'):
                    noise = np.where(combined > 0, 1 / combined, np.inf)

            # 2. Background field removal: 2D V-SHARP, 3D V-SHARP, then PDF
            local, local_mask = vsharp(
                field,
                field_mask,
                voxel_size,
                radii=radii_2d,
                slice_axis=slice_axis,
            )
            local, local_mask = vsharp(local, local_mask, voxel_size, radii=radii_3d)
            _run_qsmxt(
                [
                    'bgremove',
                    'pdf',
                    _write(local, affine, path('vsharp.nii')),
                    '--mask',
                    _write(local_mask, affine, path('vsharp_mask.nii'), dtype=np.uint8),
                    '--output',
                    path('local.nii'),
                    '--b0-direction',
                    *b0,
                    '--field-strength',
                    self.inputs.field_strength,
                    '--echo-times',
                    *tes,
                    '--magnitude',
                    magnitude_file,
                ],
                threads,
                vol_dir,
            )
            local = nb.load(path('local.nii')).get_fdata()

            # 3. Masks of the inversion
            tight, filled = two_pass_masks(
                local_mask,
                noise=noise,
                local_field=local,
                voxel_size=voxel_size,
                lam=self.inputs.mflg_lambda,
            )
            if not tight.any():
                raise RuntimeError(f'Volume {i_vol} has no voxel left in its QSM mask.')

            # 4. Dipole inversion
            passes = [(tight, 'chi_tight.nii')]
            if self.inputs.two_pass:
                passes.append((filled, 'chi_filled.nii'))

            maps = []
            for i_pass, (pass_mask, out_name) in enumerate(passes):
                _run_qsmxt(
                    [
                        'invert',
                        'fansi',
                        path('local.nii'),
                        '--mask',
                        _write(
                            pass_mask,
                            affine,
                            path(f'pass{i_pass}_mask.nii'),
                            dtype=np.uint8,
                        ),
                        '--output',
                        path(out_name),
                        '--b0-direction',
                        *b0,
                        '--field-strength',
                        self.inputs.field_strength,
                        '--echo-times',
                        *tes,
                        '--magnitude',
                        ones_file,
                        '--fansi-te',
                        fansi_te,
                    ],
                    threads,
                    vol_dir,
                )
                maps.append(nb.load(path(out_name)).get_fdata())

            volume = np.where(tight, maps[0], 0)
            volume_defined = tight.copy()
            if self.inputs.two_pass:
                volume = np.where(filled & ~tight, maps[1], volume)
                volume_defined |= filled

            # The intermediate files of hundreds of volumes would fill the disk
            shutil.rmtree(vol_dir)
            return volume, volume_defined

        chi = np.zeros(magnitude.shape[:4], dtype=np.float32)
        defined = np.zeros(magnitude.shape[:4], dtype=np.uint8)
        # The volumes are independent, and qsmxt's inversion scales poorly with threads,
        # so several volumes are reconstructed at once. The work is done in subprocesses
        # and NumPy, which release the GIL.
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(reconstruct, i_vol): i_vol for i_vol in range(n_vols)}
            try:
                for future in as_completed(futures):
                    volume, volume_defined = future.result()
                    chi[:, :, :, futures[future]] = volume
                    defined[:, :, :, futures[future]] = volume_defined
            except BaseException:
                executor.shutdown(wait=True, cancel_futures=True)
                raise

        out_img = nb.Nifti1Image(chi, affine, ref_img.header)
        out_img.set_data_dtype(np.float32)
        out_img.header.set_slope_inter(1, 0)
        self._results['out_file'] = os.path.abspath('qsm.nii.gz')
        out_img.to_filename(self._results['out_file'])

        mask_img = nb.Nifti1Image(defined, affine, ref_img.header)
        mask_img.set_data_dtype(np.uint8)
        mask_img.header.set_slope_inter(1, 0)
        self._results['volume_masks'] = os.path.abspath('qsm_volume_masks.nii.gz')
        mask_img.to_filename(self._results['volume_masks'])
        return runtime


class _QSMTemporalMeanInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='Susceptibility series, in ppm')
    mask_file = File(
        exists=True,
        desc=(
            'Mask of the voxels defined in each volume, resampled with the series '
            '(default: the nonzero voxels)'
        ),
    )
    skip_vols = traits.Int(0, usedefault=True, desc='Number of non-steady-state volumes')
    min_fraction = traits.Range(
        0.0,
        1.0,
        value=0.5,
        usedefault=True,
        desc='Fraction of the volumes a voxel must be defined in to be averaged',
    )
    trim = traits.Range(
        0.0,
        0.5,
        value=0.1,
        usedefault=True,
        exclude_high=True,
        desc='Fraction of the values of each voxel to leave out at each end (trimmed mean)',
    )
    confounds_file = File(
        exists=True,
        desc="fMRIPrep's confounds, with the framewise displacement, for fd_thresh",
    )
    fd_thresh = traits.Float(
        desc='Leave out the volumes with a framewise displacement above this, in mm',
    )
    metadata = traits.Dict(usedefault=True, desc='Sidecar metadata, to add to')


class _QSMTemporalMeanOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Temporal mean susceptibility map, in ppm')
    out_meta = traits.Dict(
        desc='The metadata, with the trimming, the excluded volumes and outlier scores',
    )


class QSMTemporalMean(SimpleInterface):
    """Average a susceptibility series over its steady-state volumes (EPI-QSM).

    The average is a voxelwise trimmed mean, without the volumes whose framewise
    displacement exceeds ``fd_thresh``. Each steady-state volume is scored by how much
    it differs from the voxelwise median, as a robust z-score, in the metadata
    (``VolumeOutlierScores``, null for the non-steady-state volumes).
    See :func:`fmripost_phase.utils.qsm.temporal_mean`.
    """

    input_spec = _QSMTemporalMeanInputSpec
    output_spec = _QSMTemporalMeanOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.utils.qsm import robust_z, temporal_mean

        img = nb.load(self.inputs.in_file)
        n_vols = img.shape[3]
        skip_vols = self.inputs.skip_vols
        masks = None
        if isdefined(self.inputs.mask_file):
            masks = nb.load(self.inputs.mask_file).get_fdata(dtype=np.float32)

        metadata = {**self.inputs.metadata, 'TrimFraction': self.inputs.trim}
        exclude = None
        if isdefined(self.inputs.fd_thresh):
            if not isdefined(self.inputs.confounds_file):
                raise ValueError('fd_thresh needs the confounds_file.')

            import pandas as pd

            confounds = pd.read_table(self.inputs.confounds_file)
            if 'framewise_displacement' not in confounds:
                raise ValueError(
                    f'{self.inputs.confounds_file} has no framewise_displacement column.'
                )

            fd = confounds['framewise_displacement'].to_numpy(dtype=float)
            if fd.size != n_vols:
                raise ValueError(
                    f'{self.inputs.confounds_file} has {fd.size} rows, for {n_vols} volumes.'
                )

            # The first volume has no displacement (n/a), and is kept
            exclude = np.nan_to_num(fd, nan=0.0) > self.inputs.fd_thresh
            metadata['FramewiseDisplacementThreshold'] = self.inputs.fd_thresh
            metadata['ExcludedVolumes'] = [
                int(i) for i in np.flatnonzero(exclude) if i >= skip_vols
            ]

        mean, deviation = temporal_mean(
            img.get_fdata(dtype=np.float32),
            skip_vols=skip_vols,
            min_fraction=self.inputs.min_fraction,
            masks=masks,
            trim=self.inputs.trim,
            exclude=exclude,
            return_deviation=True,
        )
        scores = robust_z(deviation)
        metadata['VolumeOutlierScores'] = [None] * skip_vols + [
            None if not np.isfinite(score) else round(float(score), 3) for score in scores
        ]
        self._results['out_meta'] = metadata
        header = img.header.copy()
        header.set_data_shape(mean.shape)
        out_img = nb.Nifti1Image(mean.astype(np.float32), img.affine, header)
        out_img.set_data_dtype(np.float32)
        out_img.header.set_slope_inter(1, 0)
        self._results['out_file'] = os.path.abspath('qsm_mean.nii.gz')
        out_img.to_filename(self._results['out_file'])
        return runtime


class _VeinMaskInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='Susceptibility map (EPI-QSM), in ppm')
    segmentation = File(
        exists=True,
        desc=(
            'FreeSurfer segmentation (aseg) on the grid of the map, to leave out the '
            'iron-rich deep gray matter'
        ),
    )
    metadata = traits.Dict(usedefault=True, desc='Sidecar metadata, to add to')
    average_metadata = traits.Dict(
        usedefault=True,
        desc='Metadata of the map (QSMTemporalMean.out_meta), to say what was averaged',
    )


class _VeinMaskOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Mask of the venous voxels')
    out_meta = traits.Dict(desc='The metadata, with how the volumes were averaged')


#: Metadata of the EPI-QSM map that also describe the vein mask found in it
_AVERAGE_FIELDS = ('TrimFraction', 'FramewiseDisplacementThreshold', 'ExcludedVolumes')


class VeinMask(SimpleInterface):
    """Find the veins of an EPI-QSM map (see :func:`fmripost_phase.utils.qsm.vein_mask`)."""

    input_spec = _VeinMaskInputSpec
    output_spec = _VeinMaskOutputSpec

    def _run_interface(self, runtime):
        from fmripost_phase.utils.qsm import IRON_RICH_LABELS, vein_mask

        img = nb.load(self.inputs.in_file)
        exclude = None
        if isdefined(self.inputs.segmentation):
            labels = np.asanyarray(nb.load(self.inputs.segmentation).dataobj)
            if labels.shape != img.shape:
                raise ValueError(
                    f'The segmentation {labels.shape} is not on the grid of the '
                    f'susceptibility map {img.shape}.'
                )

            exclude = np.isin(labels, IRON_RICH_LABELS)

        average = self.inputs.average_metadata
        self._results['out_meta'] = {
            **self.inputs.metadata,
            **{key: average[key] for key in _AVERAGE_FIELDS if key in average},
        }
        veins = vein_mask(img.get_fdata(), img.header.get_zooms()[:3], exclude=exclude)
        if not veins.any():
            LOGGER.warning('No veins were found in %s.', self.inputs.in_file)

        self._results['out_file'] = os.path.join(runtime.cwd, 'veins.nii.gz')
        _write(veins, img.affine, self._results['out_file'], dtype=np.uint8)
        return runtime
