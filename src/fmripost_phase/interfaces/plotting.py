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
"""Reportlets for the HighCor confounds."""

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

        fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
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
