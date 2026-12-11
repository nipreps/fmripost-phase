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
"""Estimate the respiratory waveform from the phase data."""

import os

import numpy as np
import pandas as pd
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    traits,
)


class _PhaseRespirationInputSpec(BaseInterfaceInputSpec):
    magnitude = File(exists=True, mandatory=True, desc='Magnitude series (unrealigned)')
    phase = File(exists=True, mandatory=True, desc='Phase series in radians (unrealigned)')
    echo_time = traits.Float(mandatory=True, desc='Echo time, in seconds')
    repetition_time = traits.Float(mandatory=True, desc='Repetition time, in seconds')
    slice_timing = traits.List(traits.Float, mandatory=True, desc='BIDS SliceTiming')
    slice_encoding_direction = traits.Str(
        'k',
        usedefault=True,
        desc='BIDS SliceEncodingDirection',
    )
    skip_vols = traits.Int(0, usedefault=True, desc='Non-steady-state volumes to leave out')
    hp_window = traits.Int(
        21,
        usedefault=True,
        desc='Volumes in the complex moving average used as the phase reference',
    )
    band = traits.Tuple(
        (0.08, 1.0),
        traits.Float,
        traits.Float,
        usedefault=True,
        desc='Respiratory band, in Hz',
    )


class _PhaseRespirationOutputSpec(TraitedSpec):
    confounds_file = File(exists=True, desc='TSV with one row per volume')
    confounds_metadata = traits.Dict(desc='Metadata of the confounds columns')
    physio_file = File(exists=True, desc='Slice-wise waveform, BIDS physio style (tsv.gz)')
    physio_metadata = traits.Dict(desc='Sidecar metadata of the physio file')
    out_report = File(exists=True, desc='SVG figure of the waveform and its quality')


class PhaseRespiration(SimpleInterface):
    """Estimate the respiratory waveform from single-echo phase, slice by slice.

    See :mod:`fmripost_phase.utils.respiration` for the method.
    """

    input_spec = _PhaseRespirationInputSpec
    output_spec = _PhaseRespirationOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb

        from fmripost_phase.utils.respiration import estimate_respiration

        mag_img = nb.load(self.inputs.magnitude)
        phase_img = nb.load(self.inputs.phase)
        res = estimate_respiration(
            magnitude=mag_img.get_fdata(dtype=np.float32),
            phase=phase_img.get_fdata(dtype=np.float32),
            echo_time=self.inputs.echo_time,
            repetition_time=self.inputs.repetition_time,
            slice_timing=self.inputs.slice_timing,
            slice_encoding_direction=self.inputs.slice_encoding_direction,
            skip_vols=self.inputs.skip_vols,
            hp_window=self.inputs.hp_window,
            band=self.inputs.band,
            affine=mag_img.affine,
        )
        metrics = res['metrics']

        confounds = pd.DataFrame(
            {
                'phase_resp': res['volume_waveform'],
                'phase_resp_rv': res['volume_rv'],
            }
        )
        confounds_file = os.path.join(runtime.cwd, 'phase_respiration.tsv')
        confounds.to_csv(confounds_file, sep='\t', index=False, na_rep='n/a')
        self._results['confounds_file'] = confounds_file
        self._results['confounds_metadata'] = {
            'phase_resp': {
                'Description': (
                    'Respiratory waveform estimated from the phase data, slice by slice, '
                    'and averaged over the acquisition of each volume. '
                    'Arbitrary units; positive is a field increase in most of the head. '
                    'n/a for non-steady-state volumes.'
                ),
                'Method': 'PhaseRespiration',
                **metrics,
            },
            'phase_resp_rv': {
                'Description': (
                    'Respiration variation: the standard deviation of the slice-wise '
                    'respiratory waveform in a 6 s window around the middle of each volume. '
                    'n/a for non-steady-state volumes.'
                ),
                'Method': 'PhaseRespiration',
            },
        }

        physio_file = os.path.join(runtime.cwd, 'phase_respiration_physio.tsv.gz')
        pd.DataFrame({'respiratory': res['waveform']}).to_csv(
            physio_file,
            sep='\t',
            index=False,
            header=False,
            float_format='%.6g',
        )
        self._results['physio_file'] = physio_file
        self._results['physio_metadata'] = {
            'SamplingFrequency': metrics['SliceSamplingFrequency'],
            'StartTime': float(res['time'][0]),
            'Columns': ['respiratory'],
            'Description': (
                'Respiratory waveform estimated from the phase data on the slice-acquisition '
                'grid (one sample per slice group), band-passed, with unit standard '
                'deviation. StartTime is relative to the first volume.'
            ),
            **metrics,
        }

        out_report = os.path.join(runtime.cwd, 'phase_respiration.svg')
        plot_respiration(res, self.inputs.repetition_time, self.inputs.skip_vols, out_report)
        self._results['out_report'] = out_report
        return runtime


def plot_respiration(res, t_r, skip_vols, out_file):
    """Plot the respiratory waveform and its belt-free quality measures."""
    import matplotlib as mpl

    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import signal

    from fmripost_phase.utils.respiration import (
        RATE_WINDOW,
        SPLIT_R_THRESHOLD,
    )

    t, r = res['time'], res['waveform']
    metrics = res['metrics']
    fs = metrics['SliceSamplingFrequency']
    vol_t = np.arange(len(res['volume_waveform'])) * t_r

    fig = plt.figure(figsize=(12, 10), layout='constrained')
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1])

    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, r, color='C0', lw=0.5, label='slice-wise waveform')
    ax.step(
        vol_t,
        res['volume_waveform'],
        where='post',
        color='C3',
        lw=0.8,
        label='volume average (confound phase_resp)',
    )
    if skip_vols:
        ax.axvspan(0, skip_vols * t_r, color='0.85', label='non-steady-state volumes')

    ax.set(xlabel='time (s)', ylabel='waveform (z)', title='Whole run', xlim=(0, vol_t[-1] + t_r))
    ax.legend(fontsize=8, loc='upper right', ncol=3)

    ax = fig.add_subplot(gs[1, :])
    t0 = t[0] + min(60.0, max(0.0, (t[-1] - t[0] - 60.0) / 2))
    sel = (t >= t0) & (t < t0 + 60.0)
    vsel = (vol_t >= t0 - t_r) & (vol_t < t0 + 60.0)
    ax.plot(t[sel], r[sel], 'o-', color='C0', ms=2, lw=1, label='slice-wise waveform')
    ax.step(
        vol_t[vsel],
        res['volume_waveform'][vsel],
        where='post',
        color='C3',
        lw=1.2,
        label='volume average',
    )
    ax.set(
        xlabel='time (s)',
        ylabel='waveform (z)',
        title=(
            f'60 s excerpt: {metrics["SliceGroups"]} slice groups per TR '
            f'({fs:.1f} Hz sampling, versus {1 / t_r:.2f} Hz for one sample per volume)'
        ),
        xlim=(t0, t0 + 60.0),
    )
    ax.legend(fontsize=8, loc='upper right', ncol=2)

    ax = fig.add_subplot(gs[2, 0])
    freqs, power = signal.welch(r, fs=fs, nperseg=min(len(r), int(RATE_WINDOW * fs)))
    ax.plot(freqs * 60, power / power.max(), color='C0')
    ax.axvline(
        metrics['RepetitionTimeNyquistRate'],
        color='0.4',
        ls=':',
        label=f'TR Nyquist rate ({metrics["RepetitionTimeNyquistRate"]:.1f}/min)',
    )
    ax.axvline(
        metrics['BreathingRate'],
        color='C3',
        ls='--',
        label=f'breathing rate ({metrics["BreathingRate"]:.1f}/min)',
    )
    ax.set(
        xlim=(0, 60),
        xlabel='frequency (breaths/min)',
        ylabel='normalized power',
        title='Spectrum',
    )
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[2, 1])
    ax.plot(vol_t + t_r / 2, res['volume_rv'], color='C0', lw=1)
    ax.set(
        xlabel='time (s)',
        ylabel='RV (z)',
        title='Respiration variation (6 s window; confound phase_resp_rv)',
        xlim=(0, vol_t[-1] + t_r),
    )

    ax = fig.add_subplot(gs[3, :])
    win = res['windows']
    mid = win['start_s'] + RATE_WINDOW / 2
    ax.plot(mid, win['qc_split_r'], 's-', color='C4', ms=3, label='split-half |r|')
    ax.plot(mid, win['qc_peak_frac'], 'o-', color='C0', ms=3, label='spectral peak fraction')
    ax.axhline(SPLIT_R_THRESHOLD, color='C4', ls=':', lw=1)
    ax.set(
        ylim=(0, 1.02),
        xlim=(0, vol_t[-1] + t_r),
        xlabel='window center (s)',
        ylabel='quality',
        title='Quality and breathing rate in 60 s windows',
    )
    ax2 = ax.twinx()
    ax2.plot(mid, win['rate_bpm'], color='0.3', lw=1, ls='--', label='breathing rate')
    ax2.axhline(metrics['RepetitionTimeNyquistRate'], color='0.6', ls=':', lw=1)
    ax2.set_ylabel('breaths/min')
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, fontsize=8, loc='lower right', ncol=3)

    status = 'reliable' if metrics['Reliable'] else 'UNRELIABLE'
    fig.suptitle(
        (
            f'Respiration from phase ({status}): split-half |r| = {metrics["QCSplitR"]:.3f}, '
            f'pattern sign agreement = {metrics["QCPatternSign"]:.3f}, '
            f'median peak fraction = {metrics["QCPeakFraction"]:.2f}'
        ),
        fontsize=11,
    )
    fig.savefig(out_file, format='svg')
    plt.close(fig)
