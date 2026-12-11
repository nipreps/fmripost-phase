"""Interfaces for thermal denoising with svht_denoise.

`svht_denoise <https://github.com/PennLINC/svht_denoise>`_ denoises a series by local PCA,
shrinking the singular values of each patch with the optimal rule of Gavish and Donoho
(2017), against a noise level from their median estimator (Gavish and Donoho, 2014).
Unlike MRtrix3's ``dwidenoise``, it is not restricted to non-commercial use.
"""

import os

import numpy as np
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    CommandLine,
    CommandLineInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    traits,
)


class _SVHTDenoiseInputSpec(CommandLineInputSpec):
    in_file = File(
        exists=True,
        argstr='%s',
        position=0,
        mandatory=True,
        desc='Input series',
    )
    out_file = File(
        name_template='%s_denoised.nii.gz',
        name_source=['in_file'],
        keep_extension=False,
        argstr='%s',
        position=1,
        desc='Denoised series',
    )
    noise_image = File(
        name_template='%s_noise.nii.gz',
        name_source=['in_file'],
        keep_extension=False,
        argstr='-noise %s',
        desc='Noise map (the standard deviation of the noise in each voxel)',
    )
    rank_image = File(
        name_template='%s_rank.nii.gz',
        name_source=['in_file'],
        keep_extension=False,
        argstr='-rank %s',
        desc='Number of components retained in each voxel',
    )
    vst = traits.Bool(
        argstr='-vst %s',
        desc=(
            'Variance-stabilize the input before denoising. '
            'Only for magnitude data, whose noise is Rician.'
        ),
    )
    nthreads = traits.Int(argstr='-nthreads %d', nohash=True, desc='Number of threads')


class _SVHTDenoiseOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Denoised series')
    noise_image = File(exists=True, desc='Noise map')
    rank_image = File(exists=True, desc='Number of components retained in each voxel')


class SVHTDenoise(CommandLine):
    """Denoise a series with svht_denoise, writing its noise and rank maps."""

    _cmd = 'svht_denoise'
    input_spec = _SVHTDenoiseInputSpec
    output_spec = _SVHTDenoiseOutputSpec

    def _format_arg(self, name, spec, value):
        if name == 'vst':
            # svht_denoise spells its switches y/n
            return spec.argstr % ('y' if value else 'n')

        return super()._format_arg(name, spec, value)


class _ThermalNoisePlotInputSpec(BaseInterfaceInputSpec):
    noise_files = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='Noise maps of the real and imaginary parts',
    )
    rank_files = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='Maps of the number of components retained in the real and imaginary parts',
    )
    out_file = File('thermal_noise.svg', usedefault=True, desc='Output figure')


class _ThermalNoisePlotOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Output figure')


class ThermalNoisePlot(SimpleInterface):
    """Plot the noise level and the number of retained components of svht_denoise.

    Each map is averaged over the real and imaginary parts.
    """

    input_spec = _ThermalNoisePlotInputSpec
    output_spec = _ThermalNoisePlotOutputSpec

    def _run_interface(self, runtime):
        import matplotlib as mpl

        mpl.use('Agg')
        import matplotlib.pyplot as plt
        import nibabel as nb
        from nilearn.plotting import plot_img

        def _mean_image(files):
            imgs = [nb.load(f) for f in files]
            data = np.mean([img.get_fdata(dtype=np.float32) for img in imgs], axis=0)
            return nb.Nifti1Image(data, imgs[0].affine)

        noise = _mean_image(self.inputs.noise_files)
        rank = _mean_image(self.inputs.rank_files)
        # The same slices in both rows, spanning the voxels with a noise estimate
        z = np.flatnonzero(noise.get_fdata().any(axis=(0, 1)))
        slices = np.linspace(z[0], z[-1], 9)[1:-1] if z.size else [0]
        cut_coords = [float((noise.affine @ [0, 0, k, 1])[2]) for k in slices]
        fig, axes = plt.subplots(2, 1, figsize=(14, 5.5))
        for ax, img, title, cmap in (
            (axes[0], noise, 'Noise level (standard deviation)', 'viridis'),
            (axes[1], rank, 'Number of components retained', 'magma'),
        ):
            data = img.get_fdata()
            positive = data[data > 0]
            vmax = float(np.percentile(positive, 99)) if positive.size else 1.0
            plot_img(
                img,
                display_mode='z',
                cut_coords=cut_coords,
                cmap=cmap,
                vmin=0,
                vmax=vmax,
                colorbar=True,
                cbar_tick_format='%.0f',
                black_bg=True,
                axes=ax,
                title=title,
            )

        self._results['out_file'] = os.path.abspath(self.inputs.out_file)
        fig.savefig(self._results['out_file'], bbox_inches='tight')
        plt.close(fig)
        return runtime
