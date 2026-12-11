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
"""Estimate the respiratory waveform from the phase of slice-wise (multiband) EPI.

Breathing moves the chest and abdomen, which changes the magnetic field in the head
by a fraction of a hertz to a few hertz. The field change shifts the image phase in
proportion to echo time, so the phase of every EPI volume carries a respiratory
signal (Cheng & Li, 2010; Bancelin et al., 2023; Jaffray et al., 2024).

The method was developed and validated against respiration belts on the DIVA data
(OpenNeuro ds002278; 48 runs, multiband 3, TR = 1.5 s) in
https://github.com/PennLINC/fMRI-phase-sandbox/tree/main/ds002278-phase-respiration,
where the slice-wise estimate tracked the belt with a median zero-lag |r| of 0.94 and
a median breathing-rate error of 0.1 breaths/min, from a single echo as well as from
all four. This module ports that study's primary estimator (``slice-rank1``) and its
belt-free quality measures:

1.  Temporal phase change. The complex signal is divided by its complex moving average
    over ``hp_window`` volumes, so that the remaining phase is the fast change around a
    local reference. This removes the static phase, the receiver phase and slow drift
    without spatial or temporal unwrapping (respiratory phase changes are far below pi).
    The phase change is converted to a field change in hertz, ``dphi / (2 pi TE)``.
    Unlike the sandbox, each voxel's field change is then high-passed at the lower edge
    of the respiratory band (see :func:`voxel_highpass` for why).
2.  A rank-one model ``df(v, t) = P(v) r(t + tau_v)``, where ``tau_v`` is the
    acquisition time of voxel ``v``'s slice within the TR, is fitted by alternating
    least squares. The waveform ``r`` lives on a regular grid of TR / n_groups (one
    sample per slice group) and is band-passed at every iteration. Because every slice
    group is sampled at its own time, the waveform is not limited by the Nyquist
    frequency of the TR, which is often close to normal breathing rates (cf. the
    slice-wise sampling of PREPAIR; Bancelin et al., 2023). This is why the method
    needs ``SliceTiming`` and is most useful for multiband acquisitions, whose short
    TRs give many slice groups per TR.
3.  Belt-free quality measures:

    - ``qc_split_r``: the absolute correlation between the waveforms fitted separately
      to the left and right halves of the brain (split-half reliability); in the
      validation, values of at least 0.95 marked reliable estimates;
    - ``qc_peak_frac``: in 60 s windows, the fraction of the waveform's band power
      within 3 breaths/min of its spectral peak, i.e., how regular the breathing is,
      and so how reliable the breathing rate is;
    - ``qc_pattern_sign``: the weighted fraction of the spatial pattern that has the
      majority sign; respiratory field changes are smooth and mostly one-signed across
      the head (Raj et al., 2001), so values below about 0.9 suggest that the signal is
      not a field change;
    - ``qc_rank1_r2``: the weighted fraction of the voxels' variance explained by the
      rank-one model (descriptive; it depends on TE and voxel noise).

The raw, unrealigned images are used, as phase resampling and slice-wise sampling do
not mix well; head motion therefore stays in the estimate.
"""

import numpy as np
import pandas as pd
from scipy import ndimage, signal

RV_WINDOW = 6.0  # s, window for the respiration variation (Chang et al., 2009)
RATE_WINDOW = 60.0  # s
RATE_STEP = 15.0  # s
RATE_BAND = (0.08, 0.7)  # Hz, range searched for the breathing rate
PEAK_HALFWIDTH = 0.05  # Hz (3 breaths/min), half-width of the peak for qc_peak_frac
SPLIT_R_THRESHOLD = 0.95  # qc_split_r below this marks an unreliable estimate
PATTERN_SIGN_THRESHOLD = 0.9  # qc_pattern_sign below this marks a non-field signal


def bandpass(x, fs, band, order=2):
    """Zero-phase Butterworth band-pass (a high-pass if the upper edge >= Nyquist)."""
    nyq = fs / 2
    if band[1] >= nyq:
        b, a = signal.butter(order, band[0] / nyq, 'high')
    else:
        b, a = signal.butter(order, [band[0] / nyq, band[1] / nyq], 'band')

    return signal.filtfilt(b, a, x - x.mean())


def brain_mask(magnitude_mean):
    """Mask of voxels with signal: above 10% of the 99th percentile, opened once."""
    mask = magnitude_mean > 0.1 * np.percentile(magnitude_mean, 99)
    return ndimage.binary_opening(mask, iterations=1)


def field_change(magnitude, phase, echo_time, hp_window):
    """Field change (Hz) around a complex moving-average reference.

    Parameters
    ----------
    magnitude, phase : (n_vox, n_vols) arrays
        Magnitude and phase (radians) of the masked voxels.
    echo_time : float
        Echo time, in seconds.
    hp_window : int
        Number of volumes in the complex moving average.

    Returns
    -------
    df : (n_vox, n_vols) float32 array
        Field change, in Hz.
    weights : (n_vox,) float64 array
        Inverse noise variance of each voxel (``m^2 TE^2``, with ``m`` the mean
        magnitude), clipped at the 99.5th percentile.
    """
    z = magnitude * np.exp(1j * phase)
    zref = ndimage.uniform_filter1d(z.real, hp_window, axis=1, mode='nearest') + 1j * (
        ndimage.uniform_filter1d(z.imag, hp_window, axis=1, mode='nearest')
    )
    dphi = np.angle(z * np.conj(zref)).astype(np.float32)
    df = dphi / np.float32(2 * np.pi * echo_time)
    weights = (magnitude.mean(axis=1).astype(np.float64) * echo_time) ** 2
    weights = np.minimum(weights, np.percentile(weights, 99.5))
    return df, weights


def voxel_highpass(df, t_r, cutoff, order=4):
    """High-pass every voxel's field change on the TR grid, in place of slow drift.

    A waveform at ``k / TR + d`` takes, at each slice group, the same values from volume
    to volume as a slow signal at ``d``, so the rank-one fit can explain slow drift that
    the moving-average reference leaves (its cutoff is about ``1 / (hp_window TR)``)
    with a waveform near a multiple of the TR's frequency. On ds006131 (TR 1.761 s),
    without this filter, the fit converged on drift at 31 breaths/min, with a split-half
    |r| of 0.001 and no relation to the belt; with it, the split-half |r| was 0.85, and
    the |r| with the belt rose from 0.05 to 0.5. Breathing within ``cutoff`` of a
    multiple of the TR's frequency is removed too, but it cannot be told apart from
    drift in any case.
    """
    sos = signal.butter(order, cutoff, btype='highpass', fs=1 / t_r, output='sos')
    return signal.sosfiltfilt(sos, df, axis=1).astype(np.float32)


def slice_rank1(data, w, groups, taus, t_r, band, n_iter=100, tol=1e-7):
    """Rank-one model with slice-time sampling, fitted by alternating least squares.

    Parameters
    ----------
    data : (n_vox, n_vols) array
    w : (n_vox,) voxel weights
    groups : (n_vox,) slice-group index of every voxel
    taus : (n_groups,) acquisition time of each slice group within the TR
    t_r : float
        Repetition time, in seconds.
    band : tuple of float
        Respiratory band (Hz) for the waveform.

    Returns
    -------
    grid : times of the waveform samples (s, from the first volume)
    r : the waveform (unit standard deviation)
    pattern : the spatial pattern (input units per unit of ``r``)
    r2 : weighted fraction of the voxels' variance explained by the model
    """
    n_vols = data.shape[1]
    n_groups = len(taus)
    fs = n_groups / t_r
    grid = np.arange(n_vols * n_groups) / fs
    samp_t = (np.arange(n_vols)[None] * t_r + taus[:, None]).ravel(order='F')
    order = np.argsort(samp_t)
    # Sort the voxels by slice group so that each group is a contiguous view
    vox_order = np.argsort(groups, kind='stable')
    data, w = data[vox_order], w[vox_order]
    bounds = np.searchsorted(groups[vox_order], np.arange(n_groups + 1))
    members = [slice(bounds[g], bounds[g + 1]) for g in range(n_groups)]
    pattern = np.ones(len(w))
    pattern /= np.sqrt(w @ pattern**2)
    raw_pattern = pattern.copy()
    prev = None
    for _ in range(n_iter):
        # Waveform samples: weighted LS projection of each group's voxels on the pattern
        samples = np.zeros((n_groups, n_vols))
        for g, idx in enumerate(members):
            wp = w[idx] * pattern[idx]
            denom = wp @ pattern[idx]
            samples[g] = (wp @ data[idx]) / denom if denom > 0 else 0

        series = samples.ravel(order='F')
        r = bandpass(np.interp(grid, samp_t[order], series[order]), fs, band)
        r /= r.std()
        # Spatial pattern: per-voxel LS regression on the waveform at its slice times
        r_at = np.stack([np.interp(np.arange(n_vols) * t_r + tau, grid, r) for tau in taus])
        for g, idx in enumerate(members):
            pattern[idx] = data[idx] @ r_at[g] / (r_at[g] @ r_at[g])

        # Unnormalized pattern: input units per unit (SD) of the waveform
        raw_pattern = pattern.copy()
        pattern /= np.sqrt(w @ pattern**2)
        if prev is not None and 1 - abs(np.corrcoef(prev, r)[0, 1]) < tol:
            break

        prev = r

    ss_res = ss_tot = 0.0
    for g, idx in enumerate(members):
        x = data[idx] - data[idx].mean(axis=1, keepdims=True)
        res = x - np.outer(raw_pattern[idx], r_at[g])
        ss_res += w[idx] @ (res**2).sum(axis=1)
        ss_tot += w[idx] @ (x**2).sum(axis=1)

    out = np.empty_like(raw_pattern)
    out[vox_order] = raw_pattern
    return grid, r, out, float(1 - ss_res / ss_tot)


def spectrum(x, fs):
    """Periodogram of the detrended, Hann-windowed signal."""
    nfft = max(4096, 1 << int(np.ceil(np.log2(len(x)))))
    return signal.periodogram(signal.detrend(x) * np.hanning(len(x)), fs=fs, nfft=nfft)


def peak_fraction(x, fs, band):
    """Breathing rate (breaths/min) and the fraction of the band power near it."""
    freqs, power = spectrum(x, fs)
    search = (freqs >= RATE_BAND[0]) & (freqs <= min(RATE_BAND[1], fs / 2))
    peak = freqs[search][np.argmax(power[search])]
    total = power[(freqs >= band[0]) & (freqs <= min(band[1], fs / 2))].sum()
    near = power[np.abs(freqs - peak) <= PEAK_HALFWIDTH].sum()
    return 60 * peak, float(near / total)


def pattern_sign_agreement(pattern, w):
    """Weighted fraction of the absolute pattern that has the majority sign."""
    a = w * np.abs(pattern)
    pos = a[pattern > 0].sum()
    return float(max(pos, a.sum() - pos) / a.sum())


def abs_corr(a, b):
    """Absolute Pearson correlation."""
    return float(abs(np.corrcoef(a, b)[0, 1]))


def rolling_std(t, x, centers, window):
    """Standard deviation of ``x`` in windows of ``window`` seconds around ``centers``."""
    half = window / 2
    return np.array([x[(t >= c - half) & (t < c + half)].std() for c in centers])


def window_table(t, x, fs, t_start, t_end, band, halves=None):
    """Breathing rate and belt-free quality measures in 60 s windows (15 s step)."""
    rows = []
    for s in np.arange(t_start, t_end - RATE_WINDOW + 1e-6, RATE_STEP):
        sel = (t >= s) & (t < s + RATE_WINDOW)
        rate, frac = peak_fraction(x[sel], fs, band)
        row = {'start_s': s, 'rate_bpm': rate, 'qc_peak_frac': frac}
        if halves is not None:
            row['qc_split_r'] = abs_corr(halves[0][sel], halves[1][sel])

        rows.append(row)

    return pd.DataFrame(rows, columns=['start_s', 'rate_bpm', 'qc_peak_frac', 'qc_split_r'])


def slice_groups(slice_timing, n_slices, decimals=4):
    """Slice-group times and the group of every slice index.

    Slices acquired at the same time (by multiband) form one group.
    """
    slice_timing = np.round(np.asarray(slice_timing, dtype=float), decimals)
    if len(slice_timing) != n_slices:
        raise ValueError(
            f'SliceTiming has {len(slice_timing)} entries, but the image has {n_slices} slices.'
        )

    return np.unique(slice_timing, return_inverse=True)


def slice_axis(slice_encoding_direction):
    """Array axis of the slices and whether ``SliceTiming`` runs from the last slice.

    In BIDS, with a negative ``SliceEncodingDirection`` (e.g., ``k-``), the first entry
    of ``SliceTiming`` is the slice with the highest index.
    """
    direction = slice_encoding_direction or 'k'
    axis = 'ijk'.index(direction[0])
    return axis, direction.endswith('-')


def estimate_respiration(
    magnitude,
    phase,
    echo_time,
    repetition_time,
    slice_timing,
    slice_encoding_direction='k',
    skip_vols=0,
    hp_window=21,
    band=(0.08, 1.0),
    affine=None,
):
    """Estimate the respiratory waveform from single-echo magnitude and phase.

    Parameters
    ----------
    magnitude, phase : 4D arrays
        Magnitude and phase (radians) series, unrealigned.
    echo_time, repetition_time : float
        In seconds.
    slice_timing : list of float
        BIDS ``SliceTiming``, in seconds.
    slice_encoding_direction : str
        BIDS ``SliceEncodingDirection`` (default ``k``).
    skip_vols : int
        Non-steady-state volumes at the start, left out of the estimate.
    hp_window : int
        Volumes in the complex moving average used as the phase reference.
    band : tuple of float
        Respiratory band, in Hz.
    affine : (4, 4) array, optional
        Image affine, to find the left-right axis for the split-half fits.
        Defaults to the first array axis.

    Returns
    -------
    dict
        ``time`` and ``waveform`` (slice-wise grid, seconds from the first volume),
        ``volume_waveform`` and ``volume_rv`` (one value per volume, NaN for the
        skipped volumes), ``windows`` (a DataFrame), ``metrics`` (a dict),
        ``pattern`` (3D array) and ``mask`` (3D boolean array).
    """
    magnitude = np.asarray(magnitude, dtype=np.float32)
    phase = np.asarray(phase, dtype=np.float32)
    if magnitude.shape != phase.shape or magnitude.ndim != 4:
        raise ValueError('Magnitude and phase must be 4D arrays of the same shape.')

    n_vols_all = magnitude.shape[-1]
    magnitude = magnitude[..., skip_vols:]
    phase = phase[..., skip_vols:]
    n_vols = magnitude.shape[-1]
    if n_vols < 2 * hp_window:
        raise ValueError(f'Too few volumes ({n_vols}) for a {hp_window}-volume reference.')

    axis, reverse = slice_axis(slice_encoding_direction)
    taus, slice_group = slice_groups(slice_timing, magnitude.shape[axis])
    if reverse:
        slice_group = slice_group[::-1]

    mask = brain_mask(magnitude.mean(axis=-1))
    vox = np.nonzero(mask)
    groups = slice_group[vox[axis]]
    df, w = field_change(magnitude[mask], phase[mask], echo_time, hp_window)
    del magnitude, phase

    t_r = float(repetition_time)
    df = voxel_highpass(df, t_r, band[0])
    fs = len(taus) / t_r
    t, r, pattern, r2 = slice_rank1(df, w, groups, taus, t_r, band)
    # The sign of a rank-one fit is arbitrary: make the weighted pattern positive,
    # so that a positive waveform is a field increase in most of the head.
    if (w * pattern).sum() < 0:
        r, pattern = -r, -pattern

    # Split-half reliability, from the left and right halves of the brain
    lr_axis = 0 if affine is None else int(np.argmax(np.abs(np.asarray(affine)[0, :3])))
    left = vox[lr_axis] < np.median(vox[lr_axis])
    halves = [slice_rank1(df[s], w[s], groups[s], taus, t_r, band)[1] for s in (left, ~left)]

    # Times from the first volume of the series, including the skipped volumes
    t0 = skip_vols * t_r
    t = t + t0
    windows = window_table(t, r, fs, t0, t0 + n_vols * t_r, band, halves=halves)
    rate, peak_frac = peak_fraction(r, fs, band)

    # One value per volume: the waveform averaged over the volume's acquisition
    # (as every volume combines slices acquired across the TR),
    # and the respiration variation in a 6 s window around the volume's middle.
    vol_start = np.arange(n_vols_all) * t_r
    vol_waveform = np.full(n_vols_all, np.nan)
    vol_rv = np.full(n_vols_all, np.nan)
    for i in range(skip_vols, n_vols_all):
        sel = (t >= vol_start[i]) & (t < vol_start[i] + t_r)
        vol_waveform[i] = r[sel].mean()

    vol_rv[skip_vols:] = rolling_std(t, r, vol_start[skip_vols:] + t_r / 2, RV_WINDOW)

    split_r = abs_corr(*halves)
    pattern_sign = pattern_sign_agreement(pattern, w)
    reliable = split_r >= SPLIT_R_THRESHOLD and pattern_sign >= PATTERN_SIGN_THRESHOLD
    metrics = {
        'BreathingRate': float(rate),
        'QCSplitR': split_r,
        'QCPeakFraction': float(np.median(windows['qc_peak_frac'])) if len(windows) else peak_frac,
        'QCPatternSign': pattern_sign,
        'QCRankOneR2': r2,
        'Reliable': bool(reliable),
        'SliceGroups': int(len(taus)),
        'SliceSamplingFrequency': float(fs),
        'RepetitionTimeNyquistRate': float(60 / (2 * t_r)),
        'EchoTime': float(echo_time),
        'Band': [float(b) for b in band],
        'ReferenceWindowVolumes': int(hp_window),
        'MaskVoxels': int(mask.sum()),
    }
    pattern_img = np.zeros(mask.shape, dtype=np.float32)
    pattern_img[mask] = pattern
    return {
        'time': t,
        'waveform': r,
        'halves': halves,
        'volume_waveform': vol_waveform,
        'volume_rv': vol_rv,
        'windows': windows,
        'metrics': metrics,
        'pattern': pattern_img,
        'mask': mask,
    }
