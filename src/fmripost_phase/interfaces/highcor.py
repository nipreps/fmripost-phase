# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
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
"""HighCor: noise components from voxels whose magnitude and phase are correlated.

Curtis & Menon (2014), *NeuroImage* 98:184-194, doi:10.1016/j.neuroimage.2014.05.013.
Motion, cardiac and respiratory effects, and flow in large veins change both the
magnitude and the phase of a voxel, so voxels whose magnitude and phase time series are
highly correlated hold mostly confounds. The algorithm (their p. 186):

1.  For task data, ignore voxels whose magnitude correlates with the design
    (|r| > 0.2). This step is not implemented, as there is no design in
    postprocessing.
2.  Correlate the magnitude and phase time series of every voxel (Pearson, zero lag).
3.  Select the top 2% of the brain voxels by absolute correlation.
4.  Run a PCA on these voxels, keeping the components that explain up to 80% of the
    variance.

As in the paper, the phase is unwrapped in time in every voxel and linearly detrended,
and both series are high-pass filtered in the same way before the correlation. The
paper does not say whether the PCA is run on the magnitude or the phase of the
selected voxels; its regressors are used to clean the magnitude, so the magnitude is
used here, with the same filtering and variance normalization as CompCor.
"""

import numpy as np
from nipype.algorithms.confounds import (
    CompCor,
    CompCorInputSpec,
    CompCorOutputSpec,
    cosine_filter,
)
from nipype.interfaces.base import File, OutputMultiPath, isdefined, traits

PERCENTILE = 0.02  # fraction of the brain voxels selected (Curtis & Menon, 2014)
VARIANCE = 0.8  # variance explained by the retained components (Curtis & Menon, 2014)
# Most components retained. Curtis & Menon (2014) needed 3 to 15 components (mean 13.5)
# to reach 80% of the variance at 7 T, but on thermal-noise-dominated data (e.g.,
# multiband at 3 T) 80% can take ~100 components, costing as many degrees of freedom.
MAX_COMPONENTS = 15


class _HighCorInputSpec(CompCorInputSpec):
    phase_file = File(
        exists=True,
        mandatory=True,
        desc=(
            'Phase series (radians), aligned with realigned_file (the magnitude). '
            'It is unwrapped in time here, so spatially unwrapped phase is not required.'
        ),
    )
    percentile_threshold = traits.Range(
        low=0.0,
        high=1.0,
        value=PERCENTILE,
        exclusive_low=True,
        exclusive_high=True,
        usedefault=True,
        desc='Fraction of the mask voxels with the highest |correlation| to select',
    )
    max_components = traits.Int(
        MAX_COMPONENTS,
        usedefault=True,
        desc=(
            'Most components retained when variance_threshold is used '
            '(0 for no limit); ignored with num_components'
        ),
    )


class _HighCorOutputSpec(CompCorOutputSpec):
    high_variance_masks = OutputMultiPath(
        File(exists=True),
        desc='Voxels selected by their magnitude-phase correlation',
    )
    correlation_file = File(exists=True, desc='Map of the magnitude-phase correlation')


class HighCor(CompCor):
    """Noise components from voxels with highly correlated magnitude and phase.

    ``realigned_file`` is the magnitude series, on which the PCA is run, and
    ``phase_file`` the phase series on the same grid. ``mask_files`` restricts the
    selection (e.g., to the brain mask). The outputs match those of
    :class:`~nipype.algorithms.confounds.TCompCor`, with ``high_variance_masks``
    holding the selected voxels.
    """

    input_spec = _HighCorInputSpec
    output_spec = _HighCorOutputSpec

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._header = 'HighCor'
        self._mask_files = []
        self._correlation_file = None

    def _run_interface(self, runtime):
        runtime = super()._run_interface(runtime)
        if isdefined(self.inputs.variance_threshold) and self.inputs.max_components > 0:
            self._cap_components(self.inputs.max_components)

        return runtime

    def _cap_components(self, max_components):
        """Keep at most ``max_components`` of the components retained by variance."""
        import pandas as pd

        components = pd.read_table(self._results['components_file'])
        if components.shape[1] <= max_components:
            return

        components.iloc[:, :max_components].to_csv(
            self._results['components_file'],
            sep='\t',
            index=False,
            float_format='%.10f',
        )
        metadata_file = self._results.get('metadata_file')
        if not metadata_file:
            return

        metadata = pd.read_table(metadata_file)
        retained = metadata['retained'].astype(str) == 'True'
        retained &= retained.cumsum() <= max_components
        metadata['retained'] = retained
        # Rename as CompCor does: retained components, then the dropped ones in order
        names = list(components.columns[:max_components])
        n_dropped = 0
        for i, keep in enumerate(retained):
            if not keep:
                names.insert(i, f'dropped{n_dropped}')
                n_dropped += 1

        metadata['component'] = names
        metadata.to_csv(metadata_file, sep='\t', index=False, float_format='%.10f')

    def _process_masks(self, mask_images, timeseries=None):
        import os

        import nibabel as nb

        phase_img = nb.load(self.inputs.phase_file)
        skip_vols = self.inputs.ignore_initial_volumes
        t_r = self._repetition_time(phase_img)
        out_images = []
        self._mask_files = []
        for i, img in enumerate(mask_images):
            mask = np.asanyarray(nb.squeeze_image(img).dataobj).astype(bool)
            magnitude = np.asanyarray(timeseries)[mask, :].astype(np.float32)
            phase = np.asanyarray(phase_img.dataobj)[..., skip_vols:][mask, :]
            r = magnitude_phase_correlation(
                magnitude,
                phase.astype(np.float32),
                t_r,
                self.inputs.high_pass_cutoff,
            )
            threshold = np.percentile(np.abs(r), 100 * (1 - self.inputs.percentile_threshold))
            mask_data = np.zeros(mask.shape, dtype=np.uint8)
            mask_data[mask] = np.abs(r) >= threshold
            out_image = nb.Nifti1Image(mask_data, affine=img.affine, header=img.header)
            out_image.set_data_dtype(np.uint8)
            out_file = os.path.abspath(f'mask_{i:03d}.nii.gz')
            out_image.to_filename(out_file)
            self._mask_files.append(out_file)
            out_images.append(out_image)

            if i == 0:
                r_map = np.zeros(mask.shape, dtype=np.float32)
                r_map[mask] = r
                self._correlation_file = os.path.abspath('magnitude_phase_correlation.nii.gz')
                r_img = nb.Nifti1Image(r_map, img.affine, img.header)
                r_img.to_filename(self._correlation_file)

        return out_images

    def _repetition_time(self, img):
        if isdefined(self.inputs.repetition_time):
            return self.inputs.repetition_time

        t_r = float(img.header.get_zooms()[3])
        if img.header.get_xyzt_units()[1] == 'msec':
            t_r /= 1000

        if not t_r:
            raise ValueError('HighCor needs the repetition time: set repetition_time.')

        return t_r

    def _list_outputs(self):
        outputs = super()._list_outputs()
        outputs['high_variance_masks'] = self._mask_files
        outputs['correlation_file'] = self._correlation_file
        return outputs


def magnitude_phase_correlation(magnitude, phase, t_r, period_cut=128):
    """Pearson correlation of every voxel's magnitude and phase time series.

    Following Curtis & Menon (2014), the phase is unwrapped in time and linearly
    detrended. Both series are then high-pass filtered with the same discrete cosine
    basis (``period_cut`` seconds) and correlated at zero lag. Voxels with a constant
    series get a correlation of 0.

    Parameters
    ----------
    magnitude, phase : (n_voxels, n_volumes) arrays
        The phase is in radians.
    t_r : float
        Repetition time, in seconds.
    period_cut : float
        Longest period kept by the high-pass filter, in seconds.

    Returns
    -------
    (n_voxels,) array

    >>> t = np.arange(100) * 2.0
    >>> drift = np.sin(2 * np.pi * t / 20)
    >>> magnitude = np.stack([1000 + drift, 1000 + np.cos(2 * np.pi * t / 7)])
    >>> phase = np.stack([3.0 + 0.5 * drift, 3.0 + 0.5 * drift])
    >>> phase = np.angle(np.exp(1j * (phase + np.linspace(0, 20, 100))))  # wraps
    >>> r = magnitude_phase_correlation(magnitude, phase, 2.0)
    >>> bool(r[0] > 0.99), bool(abs(r[1]) < 0.05)
    (True, True)
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    constant = np.ptp(magnitude, axis=-1) == 0
    phase = np.unwrap(np.asarray(phase, dtype=np.float64), axis=-1)
    constant |= np.ptp(phase, axis=-1) == 0
    n_vols = phase.shape[-1]
    design = np.stack([np.ones(n_vols), np.linspace(-1, 1, n_vols)], axis=1)
    phase = phase - (phase @ np.linalg.pinv(design).T) @ design.T

    filtered = []
    for data in (magnitude, phase):
        data, _ = cosine_filter(data, t_r, period_cut, remove_mean=True, axis=-1)
        filtered.append(data - data.mean(axis=-1, keepdims=True))

    mag, ph = filtered
    denom = np.sqrt((mag**2).sum(axis=-1) * (ph**2).sum(axis=-1))
    r = np.zeros(len(mag), dtype=np.float32)
    valid = (denom > 0) & ~constant
    r[valid] = (mag[valid] * ph[valid]).sum(axis=-1) / denom[valid]
    return r
