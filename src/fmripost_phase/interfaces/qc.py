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
"""Interfaces for the quality control of phase series."""

import os

import nibabel as nb
import numpy as np
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)


class _PhaseQCInputSpec(BaseInterfaceInputSpec):
    magnitude = File(exists=True, mandatory=True, desc='Magnitude series')
    phase = File(exists=True, mandatory=True, desc='Wrapped phase series, in radians')
    phase_unwrapped = File(exists=True, mandatory=True, desc='Unwrapped phase, in radians')
    mask_file = File(exists=True, mandatory=True, desc='Brain mask, on the same grid')
    echo_time = traits.Float(mandatory=True, desc='Echo time, in seconds')
    skip_vols = traits.Int(0, usedefault=True, desc='Number of non-steady-state volumes')


class _PhaseQCOutputSpec(TraitedSpec):
    magnitude_tsnr = File(exists=True, desc='Temporal SNR of the magnitude')
    phase_tsnr = File(exists=True, desc='Temporal SNR of the phase')
    phase_variance = File(exists=True, desc='Phase derivative variance, averaged over time')
    wrap_density = File(exists=True, desc='Fraction of the volumes with a wrap at each voxel')
    unwrap_errors = File(
        exists=True,
        desc='Fraction of the volumes in which the unwrapping of each voxel is doubtful',
    )
    field_drift = File(exists=True, desc='Linear drift of the field over the run, in Hz')
    volumes_file = File(exists=True, desc='TSV file with one row per volume')


class PhaseQC(SimpleInterface):
    """Compute quality metrics of the phase of one echo, within the brain mask.

    The non-steady-state volumes are left out of every metric.

    * The temporal SNR of the magnitude is its mean over its standard deviation. The mean
      of the phase is arbitrary, so the temporal SNR of the phase is the inverse of its
      standard deviation, in radians. Both would be equal if there were thermal noise
      only. Both series are linearly detrended.
    * The phase derivative variance (:func:`~fmripost_phase.utils.qc.phase_derivative_variance`)
      and the wrap density, from the wrapped phase, are averaged over the volumes.
    * The unwrapping of a voxel is doubtful in a volume if the unwrapped phase still
      changes by more than pi to a neighbor, or from the previous volume.
    * The field drift is the slope of the phase, over the length of the run, divided by
      2 pi and the echo time.

    Each voxel is unwrapped in time before its standard deviation, trend, and outliers
    are computed, so that the errors of the unwrapping are not also counted there.
    """

    input_spec = _PhaseQCInputSpec
    output_spec = _PhaseQCOutputSpec

    def _run_interface(self, runtime):
        import pandas as pd

        from fmripost_phase.utils import qc

        mask_img = nb.load(self.inputs.mask_file)
        mask = np.asanyarray(mask_img.dataobj).reshape(mask_img.shape[:3]) > 0
        phase_img = nb.load(self.inputs.phase)
        unwrapped_img = nb.load(self.inputs.phase_unwrapped)
        magnitude_img = nb.load(self.inputs.magnitude)
        for img in (phase_img, unwrapped_img, magnitude_img):
            if img.ndim != 4 or img.shape != (*mask.shape, phase_img.shape[-1]):
                raise ValueError(
                    f'{img.get_filename()} (shape {img.shape}) does not match the phase '
                    f'series (shape {phase_img.shape}) and the mask (shape {mask.shape}).'
                )

        n_volumes = phase_img.shape[3]
        skip_vols = self.inputs.skip_vols
        first = qc.steady_state(n_volumes, skip_vols)
        n_steady = n_volumes - first
        maps = {}

        # One series in memory at a time
        phase = np.asanyarray(phase_img.dataobj, dtype=np.float32)
        variance = np.zeros(mask.shape)
        wraps = np.zeros(mask.shape)
        for i_vol in range(first, n_volumes):
            variance += qc.phase_derivative_variance(phase[..., i_vol])
            wraps += qc.neighbor_jumps(phase[..., i_vol], mask)

        del phase
        maps['phase_variance'] = variance / n_steady
        maps['wrap_density'] = wraps / n_steady

        unwrapped = np.asanyarray(unwrapped_img.dataobj, dtype=np.float32)
        errors = np.zeros(mask.shape)
        error_fraction = np.full(n_volumes, np.nan)
        for i_vol in range(first, n_volumes):
            doubtful = qc.neighbor_jumps(unwrapped[..., i_vol], mask)
            if i_vol > first:
                change = np.abs(unwrapped[..., i_vol] - unwrapped[..., i_vol - 1])
                doubtful |= (change > np.pi) & mask

            errors += doubtful
            error_fraction[i_vol] = doubtful.sum() / max(mask.sum(), 1)

        maps['unwrap_errors'] = errors / n_steady

        series = np.unwrap(unwrapped[mask].astype(np.float64), axis=-1)
        del unwrapped
        metrics = qc.temporal_metrics(series, skip_vols)
        # Hz per radian
        to_field = 1 / (2 * np.pi * self.inputs.echo_time)
        field = np.full(n_volumes, np.nan)
        if series.size:
            baseline = series[:, first:].mean(axis=1, keepdims=True)
            field[first:] = np.median(series[:, first:] - baseline, axis=0) * to_field

        del series
        phase_outliers = metrics['outliers']
        maps['phase_tsnr'] = self._to_map(qc.safe_ratio(1.0, metrics['std']), mask)
        maps['field_drift'] = self._to_map(
            metrics['slope'] * (n_steady - 1) * to_field,
            mask,
        )

        magnitude = np.asanyarray(magnitude_img.dataobj, dtype=np.float32)[mask]
        metrics = qc.temporal_metrics(magnitude.astype(np.float64), skip_vols)
        del magnitude
        maps['magnitude_tsnr'] = self._to_map(
            qc.safe_ratio(metrics['mean'], metrics['std']),
            mask,
        )

        for name, data in maps.items():
            header = mask_img.header.copy()
            header.set_data_dtype(np.float32)
            header.set_slope_inter(1, 0)
            out_file = os.path.join(runtime.cwd, f'{name}.nii.gz')
            nb.Nifti1Image(
                np.where(mask, data, 0).astype(np.float32),
                mask_img.affine,
                header,
            ).to_filename(out_file)
            self._results[name] = out_file

        volumes = pd.DataFrame(
            {
                'field_change': field,
                'phase_outliers': phase_outliers,
                'magnitude_outliers': metrics['outliers'],
                'unwrap_errors': error_fraction,
            }
        )
        self._results['volumes_file'] = os.path.join(runtime.cwd, 'volumes.tsv')
        volumes.to_csv(
            self._results['volumes_file'],
            sep='\t',
            index=False,
            na_rep='n/a',
        )
        return runtime

    @staticmethod
    def _to_map(values, mask):
        """Put the values of the voxels of a mask back on its grid."""
        data = np.zeros(mask.shape)
        data[mask] = values
        return data


class _PhaseQCPlotInputSpec(BaseInterfaceInputSpec):
    boldref = File(exists=True, mandatory=True, desc='Reference image (background)')
    mask_file = File(exists=True, mandatory=True, desc='Brain mask')
    magnitude_tsnr = File(exists=True, mandatory=True, desc='See PhaseQC')
    phase_tsnr = File(exists=True, mandatory=True, desc='See PhaseQC')
    phase_variance = File(exists=True, mandatory=True, desc='See PhaseQC')
    wrap_density = File(exists=True, mandatory=True, desc='See PhaseQC')
    unwrap_errors = File(exists=True, mandatory=True, desc='See PhaseQC')
    field_drift = File(exists=True, mandatory=True, desc='See PhaseQC')
    volumes_file = File(exists=True, mandatory=True, desc='See PhaseQC')
    confounds_file = File(exists=True, desc="fMRIPrep's confounds, for the FD trace")
    n_cuts = traits.Int(9, usedefault=True, desc='Number of slices')


class _PhaseQCPlotOutputSpec(TraitedSpec):
    tsnr_report = File(exists=True, desc='SVG figure of the magnitude and phase tSNR')
    unwrap_report = File(exists=True, desc='SVG figure of the phase quality and unwrapping')
    drift_report = File(exists=True, desc='SVG figure of the field drift')
    outliers_report = File(exists=True, desc='SVG figure of the traces over the volumes')


class PhaseQCPlot(SimpleInterface):
    """Draw the figures of the metrics of :class:`PhaseQC`."""

    input_spec = _PhaseQCPlotInputSpec
    output_spec = _PhaseQCPlotOutputSpec

    def _run_interface(self, runtime):
        import matplotlib as mpl

        mpl.use('Agg')

        self._cwd = runtime.cwd
        self._mask = self._load(self.inputs.mask_file) > 0
        self._plot_tsnr()
        self._plot_unwrapping()
        self._plot_drift()
        self._plot_volumes()
        return runtime

    def _load(self, in_file):
        """Load a map with its axes closest to RAS, so the slices are upright."""
        img = nb.as_closest_canonical(nb.load(in_file))
        self._zooms = img.header.get_zooms()[:3]
        return np.asanyarray(img.dataobj, dtype=np.float32).reshape(img.shape[:3])

    def _masked(self, in_file):
        return np.ma.masked_where(~self._mask, self._load(in_file))

    def _percentile(self, data, percentile):
        values = np.abs(np.asarray(data)[self._mask])
        return max(float(np.percentile(values, percentile)), 1e-3) if values.size else 1.0

    def _median(self, data):
        values = np.asarray(data)[self._mask]
        return float(np.median(values)) if values.size else 0.0

    def _save(self, fig, name):
        import matplotlib.pyplot as plt

        out_file = os.path.join(self._cwd, f'{name}.svg')
        fig.savefig(out_file, format='svg', facecolor=fig.get_facecolor())
        plt.close(fig)
        return out_file

    def _mosaic(self, rows, title):
        """Draw one row of axial slices per map, each with its color bar.

        Each row is a dictionary with ``data`` (a masked array), ``label``, ``cmap``,
        ``vmin`` and ``vmax``, and optionally ``background``, drawn below in gray.
        """
        import matplotlib as mpl
        import matplotlib.pyplot as plt

        n_cuts = self.inputs.n_cuts
        slices = np.flatnonzero(self._mask.any(axis=(0, 1)))
        low, high = (slices[0], slices[-1]) if slices.size else (0, self._mask.shape[2] - 1)
        cuts = np.linspace(low, high, n_cuts + 2)[1:-1].round().astype(int)

        # Crop the slices to the brain, with a margin of 2 voxels
        crop = []
        for axis in (0, 1):
            inside = np.flatnonzero(self._mask.any(axis=(1 - axis, 2)))
            if inside.size:
                crop.append(slice(max(inside[0] - 2, 0), inside[-1] + 3))
            else:
                crop.append(slice(None))

        fig = plt.figure(figsize=(15, 2.3 * len(rows) + 0.5), facecolor='k')
        grid = fig.add_gridspec(
            len(rows),
            n_cuts + 1,
            width_ratios=[1] * n_cuts + [0.08],
            left=0.005,
            right=0.94,
            bottom=0.02,
            top=1 - 0.4 / (2.3 * len(rows) + 0.5),
            wspace=0.02,
            hspace=0.08,
        )
        for i_row, row in enumerate(rows):
            # Voxels outside the maps are transparent, as masked arrays are by default
            cmap = mpl.colormaps[row['cmap']]
            for i_cut, cut in enumerate(cuts):
                ax = fig.add_subplot(grid[i_row, i_cut])
                kwargs = {
                    'origin': 'lower',
                    'interpolation': 'nearest',
                    'aspect': self._zooms[1] / self._zooms[0],
                }
                if 'background' in row:
                    ax.imshow(
                        row['background'][*crop, cut].T,
                        cmap='gray',
                        vmin=0,
                        vmax=1.3 * self._percentile(row['background'], 98),
                        **kwargs,
                    )

                image = ax.imshow(
                    row['data'][*crop, cut].T,
                    cmap=cmap,
                    vmin=row['vmin'],
                    vmax=row['vmax'],
                    **kwargs,
                )
                ax.set_axis_off()

            cbar = fig.colorbar(image, cax=fig.add_subplot(grid[i_row, n_cuts]))
            cbar.set_label(row['label'], color='w', fontsize=9)
            cbar.ax.tick_params(colors='w', labelsize=8)

        fig.suptitle(title, color='w', fontsize=11, y=0.995, va='top')
        return fig

    def _plot_tsnr(self):
        magnitude = self._masked(self.inputs.magnitude_tsnr)
        phase = self._masked(self.inputs.phase_tsnr)
        medians = [self._median(data) for data in (magnitude, phase)]
        fig = self._mosaic(
            [
                {
                    'data': data,
                    'label': label,
                    'cmap': 'viridis',
                    'vmin': 0,
                    'vmax': self._percentile(data, 98),
                }
                for data, label in ((magnitude, 'magnitude tSNR'), (phase, 'phase tSNR (1/rad)'))
            ],
            f'Median tSNR in the brain mask: magnitude {medians[0]:.1f}, phase {medians[1]:.1f}',
        )
        self._results['tsnr_report'] = self._save(fig, 'tsnr')

    def _plot_unwrapping(self):
        from fmripost_phase.utils.qc import LOW_CONFIDENCE_FRACTION

        wraps = self._masked(self.inputs.wrap_density)
        errors = self._load(self.inputs.unwrap_errors)
        low_confidence = self._mask & (errors > LOW_CONFIDENCE_FRACTION)
        n_low = int(low_confidence.sum())
        fig = self._mosaic(
            [
                {
                    'data': self._masked(self.inputs.phase_variance),
                    'label': 'phase derivative\nvariance (rad²)',
                    'cmap': 'magma',
                    'vmin': 0,
                    'vmax': 1,
                },
                {
                    'data': wraps,
                    'label': 'wrap density\n(fraction of volumes)',
                    'cmap': 'magma',
                    'vmin': 0,
                    'vmax': 1,
                },
                {
                    'data': np.ma.masked_where(~low_confidence, errors),
                    'background': self._load(self.inputs.boldref),
                    'label': 'doubtful unwrapping\n(fraction of volumes)',
                    'cmap': 'autumn',
                    'vmin': LOW_CONFIDENCE_FRACTION,
                    'vmax': 1,
                },
            ],
            (
                f'Low-confidence voxels (unwrapping doubtful in more than '
                f'{LOW_CONFIDENCE_FRACTION:.0%} of the volumes): {n_low}, or '
                f'{n_low / max(int(self._mask.sum()), 1):.1%} of the brain mask'
            ),
        )
        self._results['unwrap_report'] = self._save(fig, 'unwrapping')

    def _plot_drift(self):
        from fmripost_phase.utils.qc import LOW_CONFIDENCE_FRACTION

        # Noise makes the unwrapped phase wander, which would hide the drift elsewhere
        errors = self._load(self.inputs.unwrap_errors)
        reliable = self._mask & (errors <= LOW_CONFIDENCE_FRACTION)
        drift = self._load(self.inputs.field_drift)
        values = drift[reliable]
        vmax = max(float(np.percentile(np.abs(values), 98)), 1e-3) if values.size else 1.0
        # Adding 0 turns -0.0 into 0.0
        median = round(float(np.median(values)), 2) + 0.0 if values.size else 0.0
        fig = self._mosaic(
            [
                {
                    'data': np.ma.masked_where(~reliable, drift),
                    'background': self._load(self.inputs.boldref),
                    'label': 'field drift (Hz)',
                    'cmap': 'RdBu_r',
                    'vmin': -vmax,
                    'vmax': vmax,
                },
            ],
            (
                f'Linear drift of the field over the run: median {median:+.2f} Hz, without '
                'the low-confidence voxels'
            ),
        )
        self._results['drift_report'] = self._save(fig, 'field_drift')

    def _plot_volumes(self):
        import matplotlib.pyplot as plt
        import pandas as pd

        volumes = pd.read_csv(self.inputs.volumes_file, sep='\t', na_values='n/a')
        fd = None
        if isdefined(self.inputs.confounds_file):
            confounds = pd.read_csv(self.inputs.confounds_file, sep='\t', na_values='n/a')
            if 'framewise_displacement' in confounds:
                fd = confounds['framewise_displacement'].to_numpy(float)

        n_voxels = int(self._mask.sum())
        fig, axes = plt.subplots(
            3 if fd is None else 4,
            1,
            figsize=(15, 6 if fd is None else 7.5),
            sharex=True,
            layout='constrained',
        )
        axes[0].plot(volumes['phase_outliers'] * 100, color='C3', lw=1.2, label='phase')
        axes[0].plot(volumes['magnitude_outliers'] * 100, color='0.5', lw=1, label='magnitude')
        axes[0].set_ylabel('outliers\n(% of voxels)')
        axes[0].legend(loc='upper right', fontsize=9)
        axes[1].plot(volumes['unwrap_errors'] * 100, color='C1', lw=1.2)
        axes[1].set_ylabel('doubtful unwrapping\n(% of voxels)')
        axes[2].plot(volumes['field_change'], color='C0', lw=1.2)
        axes[2].axhline(0, color='0.7', lw=0.8)
        axes[2].set_ylabel('median field\nchange (Hz)')
        if fd is not None:
            axes[3].plot(fd, color='k', lw=1)
            axes[3].set_ylabel('FD (mm)')

        for ax in axes:
            for i_vol in np.flatnonzero(volumes['phase_outliers'].isna()):
                ax.axvspan(i_vol - 0.5, i_vol + 0.5, color='0.85', lw=0)

            ax.grid(alpha=0.3)

        for ax in axes[:2]:
            ax.set_ylim(0, max(1.1 * ax.dataLim.y1, 0.1))

        axes[-1].set(xlabel='volume', xlim=(-0.5, len(volumes) - 0.5))

        outliers = volumes['phase_outliers']
        title = f'{n_voxels} voxels in the brain mask'
        if outliers.notna().any():
            worst = int(outliers.idxmax())
            title += (
                f'; most phase outliers in volume {worst} (counting from 0): '
                f'{round(outliers[worst] * n_voxels)} voxels ({outliers[worst]:.1%})'
            )

        fig.suptitle(title, fontsize=11)
        self._results['outliers_report'] = self._save(fig, 'volumes')
