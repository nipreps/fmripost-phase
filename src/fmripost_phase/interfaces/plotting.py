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
"""Reportlets for the HighCor confounds and EPI-QSM."""

import os

import numpy as np
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    traits,
)


class _HighCorROIPlotInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='Reference image (background)')
    in_mask = File(exists=True, mandatory=True, desc='Brain mask')
    in_rois = InputMultiObject(File(exists=True), mandatory=True, desc='HighCor mask(s)')
    n_cuts = traits.Int(6, usedefault=True, desc='Number of slices per view')


class _HighCorROIPlotOutputSpec(TraitedSpec):
    out_report = File(exists=True, desc='SVG figure')


class HighCorROIPlot(SimpleInterface):
    """Show the HighCor voxels as a filled overlay, with the brain mask as a contour.

    HighCor voxels are often scattered single voxels, so outlining each one
    (as ROI contour plots do) hides their distribution.
    The figure title gives the number of voxels and the fraction near the mask edge.
    """

    input_spec = _HighCorROIPlotInputSpec
    output_spec = _HighCorROIPlotOutputSpec

    def _run_interface(self, runtime):
        import matplotlib as mpl

        mpl.use('Agg')
        import matplotlib.pyplot as plt
        import nibabel as nb
        from matplotlib.colors import ListedColormap
        from nilearn import plotting
        from scipy import ndimage

        mask = np.asanyarray(nb.load(self.inputs.in_mask).dataobj) > 0
        rois_img = nb.load(self.inputs.in_rois[0])
        rois = np.asanyarray(rois_img.dataobj) > 0
        if rois.ndim == 4:
            rois = rois.any(axis=-1)

        rois_img = nb.Nifti1Image(rois.astype(np.uint8), rois_img.affine)
        edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
        n_rois = int(rois.sum())
        edge_frac = (rois & edge).sum() / max(n_rois, 1)

        fig = plt.figure(figsize=(15, 6.5))
        n_cuts = self.inputs.n_cuts
        for i, mode in enumerate(('z', 'x')):
            ax = fig.add_axes([0, 0.5 - 0.48 * i, 1, 0.45])
            # A darkened background, so that the single HighCor voxels stand out
            display = plotting.plot_anat(
                self.inputs.in_file,
                display_mode=mode,
                cut_coords=n_cuts,
                axes=ax,
                figure=fig,
                annotate=i == 0,
                draw_cross=False,
                # The intensities of the reference image mean nothing here
                colorbar=False,
                dim=1,
            )
            # The mask contour goes below the voxels, which mostly lie on the mask edge
            display.add_contours(
                self.inputs.in_mask,
                levels=[0.5],
                colors='#ff4040',
                linewidths=1.0,
            )
            display.add_overlay(
                rois_img,
                cmap=ListedColormap(['#00e0ff']),
                vmin=0.5,
                vmax=1,
                threshold=0.5,
            )

        fig.suptitle(
            (
                f'HighCor voxels (highest |magnitude-phase correlation|; cyan): {n_rois} voxels '
                f'({n_rois / max(int(mask.sum()), 1):.1%} of the brain mask, red contour); '
                f'{edge_frac:.0%} lie within 2 voxels of the mask edge'
            ),
            color='w',
            fontsize=11,
        )
        fig.patch.set_facecolor('k')
        out_report = os.path.join(runtime.cwd, 'highcor_rois.svg')
        fig.savefig(out_report, format='svg', facecolor='k')
        plt.close(fig)
        self._results['out_report'] = out_report
        return runtime


class _HighCorVariancePlotInputSpec(BaseInterfaceInputSpec):
    metadata_file = File(exists=True, mandatory=True, desc='TCompCor component metadata')
    variance_thresholds = traits.Tuple(
        (0.5, 0.8, 0.9),
        traits.Float,
        traits.Float,
        traits.Float,
        usedefault=True,
        desc='Cumulative variance levels to mark',
    )


class _HighCorVariancePlotOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='SVG figure')


class HighCorVariancePlot(SimpleInterface):
    """Cumulative variance explained by the HighCor components.

    The component axis is logarithmic, so that the few components needed to reach the
    marked variance levels are spread out, and the levels are labeled in the legend,
    so their labels cannot overlap.
    """

    input_spec = _HighCorVariancePlotInputSpec
    output_spec = _HighCorVariancePlotOutputSpec

    def _run_interface(self, runtime):
        import matplotlib as mpl

        mpl.use('Agg')
        import matplotlib.pyplot as plt
        import pandas as pd

        meta = pd.read_csv(self.inputs.metadata_file, sep='\t')
        cumulative = meta['cumulative_variance_explained'].to_numpy(float)
        n_comps = np.arange(1, len(cumulative) + 1)
        retained = int(meta['retained'].astype(bool).sum()) if 'retained' in meta else None

        # As wide as the other reportlets, which the report scales to the same width
        fig, ax = plt.subplots(figsize=(15, 4.5), layout='constrained')
        ax.plot(n_comps, cumulative * 100, color='C4', lw=2)
        colors = ('C0', 'C1', 'C2')
        for level, color in zip(self.inputs.variance_thresholds, colors, strict=False):
            n_needed = int(np.searchsorted(cumulative, level) + 1)
            ax.axhline(level * 100, color=color, ls=':', lw=1)
            ax.plot(
                [n_needed],
                [cumulative[n_needed - 1] * 100],
                'o',
                color=color,
                label=f'{level:.0%} of the variance: {n_needed} components',
            )

        if retained:
            ax.axvline(
                retained,
                color='0.3',
                ls='--',
                lw=1,
                label=f'retained as confounds: {retained} components',
            )

        ax.set(
            xscale='log',
            xlim=(1, len(cumulative)),
            ylim=(0, 100),
            xlabel='number of HighCor components (log scale)',
            ylabel='cumulative variance explained (%)',
            title=f'HighCor: variance explained by {len(cumulative)} components',
        )
        ax.grid(alpha=0.3, which='both')
        ax.legend(loc='lower right', fontsize=9)
        out_file = os.path.join(runtime.cwd, 'highcor_variance.svg')
        fig.savefig(out_file, format='svg')
        plt.close(fig)
        self._results['out_file'] = out_file
        return runtime


class _EPIQSMPlotInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='EPI-QSM map (ppm)')
    metadata = traits.Dict(
        mandatory=True,
        desc=(
            'Metadata of the average (QSMTemporalMean.out_meta), with '
            'VolumeOutlierScores, ExcludedVolumes and TrimFraction'
        ),
    )
    confounds_file = File(exists=True, desc="fMRIPrep's confounds, for the FD trace")
    fd_thresh = traits.Float(desc='The FD threshold (mm) of the excluded volumes')
    segmentation = File(
        exists=True,
        desc="fMRIPrep's FreeSurfer segmentation (desc-aseg_dseg), on the grid of in_file",
    )
    vein_mask = File(exists=True, desc='Vein mask, on the grid of in_file')
    vmax = traits.Float(0.1, usedefault=True, desc='Display range: +/- vmax ppm')
    n_cuts = traits.Int(8, usedefault=True, desc='Number of slices per view')


class _EPIQSMPlotOutputSpec(TraitedSpec):
    out_report = File(exists=True, desc='SVG figure')


#: FreeSurfer (aseg) labels of the regions outlined on the EPI-QSM map: deep gray matter,
#: whose iron makes it paramagnetic (most of all the globus pallidus), and the lateral
#: ventricles, whose CSF is close to zero and often serves as the reference
QSM_REGIONS = (
    ('globus pallidus', (13, 52), '#ff4040'),
    ('putamen', (12, 51), '#ffa040'),
    ('caudate', (11, 50), '#ffe040'),
    ('thalamus', (10, 49), '#e070ff'),
    ('lateral ventricles', (4, 43), '#40d0ff'),
)
#: Color of the vein mask on the EPI-QSM map
VEIN_COLOR = '#40ff40'


class EPIQSMPlot(SimpleInterface):
    """Show the EPI-QSM map and the volumes that went into it.

    Above, axial and sagittal slices of the map, with a fixed, symmetric gray scale.
    With fMRIPrep's FreeSurfer segmentation, the deep gray matter and the lateral
    ventricles are outlined (see :data:`QSM_REGIONS`), the slices are centered on them,
    and the legend gives the median susceptibility in each. The vein mask, if given, is
    filled in.
    Below, the robust z-score of each volume's difference from the voxelwise median
    (the outlier score in the sidecar), with the framewise displacement when the
    confounds are given, the non-steady-state volumes shaded, and the volumes left out
    for head motion marked.
    """

    input_spec = _EPIQSMPlotInputSpec
    output_spec = _EPIQSMPlotOutputSpec

    def _run_interface(self, runtime):
        import matplotlib as mpl

        mpl.use('Agg')
        import matplotlib.pyplot as plt
        import nibabel as nb
        from nipype.interfaces.base import isdefined

        img = nb.as_closest_canonical(nb.load(self.inputs.in_file))
        chi = img.get_fdata(dtype=np.float32)
        defined = np.isfinite(chi) & (chi != 0)
        shown = np.ma.masked_where(~defined, chi)
        vmax = self.inputs.vmax

        meta = self.inputs.metadata
        scores = np.array(
            [np.nan if score is None else score for score in meta.get('VolumeOutlierScores', [])],
            dtype=float,
        )
        n_vols = len(scores)
        excluded = [int(i) for i in meta.get('ExcludedVolumes') or []]
        dummies = np.flatnonzero(np.isnan(scores))
        n_used = n_vols - len(dummies) - len(set(excluded) - set(dummies.tolist()))

        fd = None
        if isdefined(self.inputs.confounds_file):
            import pandas as pd

            confounds = pd.read_csv(self.inputs.confounds_file, sep='\t')
            if 'framewise_displacement' in confounds:
                fd = confounds['framewise_displacement'].to_numpy(float)

        fig = plt.figure(figsize=(15, 9))
        fig.patch.set_facecolor('k')
        n_cuts = self.inputs.n_cuts
        regions = []
        if isdefined(self.inputs.segmentation):
            labels = np.asanyarray(
                nb.as_closest_canonical(nb.load(self.inputs.segmentation)).dataobj
            ).astype(int)
            for name, codes, color in QSM_REGIONS:
                region = np.isin(labels, codes)
                if region.any():
                    inside = region & defined
                    median = float(np.median(chi[inside])) if inside.any() else np.nan
                    regions.append((name, region, color, median))

        veins = None
        if isdefined(self.inputs.vein_mask):
            veins_img = nb.as_closest_canonical(nb.load(self.inputs.vein_mask))
            veins = np.asanyarray(veins_img.dataobj) > 0

        # The slices cover the outlined regions if any, the whole map otherwise
        extent = np.argwhere(np.any([r[1] for r in regions], axis=0) if regions else defined)
        if extent.size:
            low, high = extent.min(axis=0), extent.max(axis=0)
        else:
            low, high = np.zeros(3, int), np.array(chi.shape) - 1

        def take_mask(volume, axis, k):
            return (volume[:, :, k] if axis == 2 else volume[k, :, :]).T

        views = (
            # Axial slices, then sagittal slices
            (2, lambda k: shown[:, :, k].T),
            (0, lambda k: shown[k, :, :].T),
        )
        cmap = mpl.colormaps['gray'].copy()
        cmap.set_bad('k')
        for row, (axis, take) in enumerate(views):
            cuts = np.linspace(low[axis], high[axis], n_cuts + 2)[1:-1].round().astype(int)
            for col, k in enumerate(cuts):
                ax = fig.add_axes([col / n_cuts, 0.66 - 0.3 * row, 1 / n_cuts, 0.28])
                image = ax.imshow(
                    take(k),
                    origin='lower',
                    cmap=cmap,
                    vmin=-vmax,
                    vmax=vmax,
                    interpolation='nearest',
                )
                for _, region, color, _ in regions:
                    outline = take_mask(region, axis, k)
                    if outline.any():
                        ax.contour(outline, levels=[0.5], colors=color, linewidths=0.8)

                if veins is not None:
                    filled = take_mask(veins, axis, k)
                    ax.imshow(
                        np.ma.masked_where(~filled, filled),
                        origin='lower',
                        cmap=mpl.colors.ListedColormap([VEIN_COLOR]),
                        interpolation='nearest',
                    )

                ax.set_axis_off()
                ax.set_facecolor('k')

        if regions or veins is not None:
            from matplotlib.lines import Line2D

            handles = [
                Line2D(
                    [],
                    [],
                    color=color,
                    lw=2,
                    label=f'{name}: median {round(median, 3) + 0.0:+.3f} ppm',
                )
                for name, _, color, median in regions
            ]
            if veins is not None:
                label = f'veins: {int(veins.sum())} voxels'
                handles.append(Line2D([], [], color=VEIN_COLOR, lw=5, label=label))

            fig.legend(
                handles=handles,
                loc='upper center',
                bbox_to_anchor=(0.5, 0.955),
                ncol=len(handles),
                fontsize=9,
                frameon=False,
                labelcolor='w',
            )

        cax = fig.add_axes([0.35, 0.335, 0.3, 0.012])
        cbar = fig.colorbar(image, cax=cax, orientation='horizontal')
        cbar.set_label('magnetic susceptibility (ppm)', color='w')
        cbar.ax.tick_params(colors='w')

        ax = fig.add_axes([0.06, 0.06, 0.88, 0.22])
        volumes = np.arange(n_vols)
        for i in dummies:
            ax.axvspan(i - 0.5, i + 0.5, color='0.35', lw=0)

        ax.plot(volumes, scores, color='w', lw=1)
        ax.plot(
            excluded,
            scores[excluded] if excluded else [],
            'x',
            color='#ff4040',
            ms=7,
            label='left out for head motion',
        )
        ax.set(xlim=(-0.5, n_vols - 0.5), xlabel='volume', ylabel='outlier score (robust z)')
        if fd is not None:
            ax_fd = ax.twinx()
            ax_fd.plot(np.arange(len(fd)), fd, color='#40a0ff', lw=1, alpha=0.8)
            if isdefined(self.inputs.fd_thresh):
                ax_fd.axhline(self.inputs.fd_thresh, color='#40a0ff', ls='--', lw=1)

            ax_fd.set_ylabel('framewise displacement (mm)', color='#40a0ff')
            ax_fd.tick_params(colors='#40a0ff')
            ax_fd.set_facecolor('none')

        ax.set_facecolor('k')
        ax.tick_params(colors='w')
        ax.xaxis.label.set_color('w')
        ax.yaxis.label.set_color('w')
        for spine in ax.spines.values():
            spine.set_color('0.6')

        if excluded:
            ax.legend(loc='upper right', fontsize=9, facecolor='k', labelcolor='w')

        trim = meta.get('TrimFraction')
        how = f'{trim:.0%} trimmed mean' if trim else 'mean'
        reasons = [f'{len(dummies)} non-steady-state']
        if isdefined(self.inputs.fd_thresh):
            reasons.append(f'{len(excluded)} with FD > {self.inputs.fd_thresh:g} mm')

        outlines = (
            "outlines: fMRIPrep's FreeSurfer segmentation"
            if regions
            else 'no outlines: no FreeSurfer segmentation from fMRIPrep'
        )
        fig.suptitle(
            (
                f'EPI-QSM: {how} of {n_used} of {n_vols} volumes '
                f'(left out: {", ".join(reasons)}); {outlines}'
            ),
            color='w',
            fontsize=12,
        )
        out_report = os.path.join(runtime.cwd, 'epi_qsm.svg')
        fig.savefig(out_report, format='svg', facecolor='k')
        plt.close(fig)
        self._results['out_report'] = out_report
        return runtime
