# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2024 The NiPreps Developers <nipreps@gmail.com>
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
"""Parser."""

import sys

from fmripost_phase import config


def _build_parser(**kwargs):
    """Build parser object.

    ``kwargs`` are passed to ``argparse.ArgumentParser`` (mainly useful for debugging).
    """

    from argparse import Action, ArgumentDefaultsHelpFormatter, ArgumentParser
    from functools import partial
    from pathlib import Path

    from niworkflows.utils.spaces import OutputReferencesAction
    from packaging.version import Version

    from fmripost_phase.cli.version import check_latest, is_flagged

    class ToDict(Action):
        def __call__(self, parser, namespace, values, option_string=None):
            d = {}
            for spec in values:
                try:
                    name, loc = spec.split('=')
                    loc = Path(loc)
                except ValueError:
                    loc = Path(spec)
                    name = loc.name

                if name in d:
                    raise ValueError(f'Received duplicate derivative name: {name}')

                d[name] = loc
            setattr(namespace, self.dest, d)

    def _path_exists(path, parser):
        """Ensure a given path exists."""
        if path is None or not Path(path).exists():
            raise parser.error(f'Path does not exist: <{path}>.')
        return Path(path).absolute()

    def _is_file(path, parser):
        """Ensure a given path exists and it is a file."""
        path = _path_exists(path, parser)
        if not path.is_file():
            raise parser.error(f'Path should point to a file (or symlink of file): <{path}>.')
        return path

    def _min_one(value, parser):
        """Ensure an argument is not lower than 1."""
        value = int(value)
        if value < 1:
            raise parser.error("Argument can't be less than one.")
        return value

    def _non_negative_int(value, parser):
        """Ensure an argument is an integer that is not lower than 0."""
        try:
            value = int(value)
        except ValueError:
            raise parser.error(f'Argument must be an integer. Received {value}.') from None

        if value < 0:
            raise parser.error(f"Argument can't be negative. Received {value}.")

        return value

    def _positive_float(value, parser):
        """Ensure an argument is a finite number above 0."""
        try:
            value = float(value)
        except ValueError:
            raise parser.error(f'Argument must be a number. Received {value}.') from None

        if not 0 < value < float('inf'):
            raise parser.error(f'Argument must be a finite number above 0. Received {value}.')

        return value

    def _slice_time_ref(value, parser):
        """Parse a slice-time reference, as fMRIPrep's ``--slice-time-ref`` does."""
        value = {'start': 0, 'middle': 0.5}.get(value, value)
        try:
            value = float(value)
        except ValueError:
            raise parser.error(
                f"Slice time reference must be number, 'start', or 'middle'. Received {value}."
            ) from None

        if not 0 <= value <= 1:
            raise parser.error(f'Slice time reference must be in range 0-1. Received {value}.')

        return value

    def _to_gb(value):
        scale = {'G': 1, 'T': 10**3, 'M': 1e-3, 'K': 1e-6, 'B': 1e-9}
        digits = ''.join([c for c in value if c.isdigit()])
        units = value[len(digits) :] or 'M'
        return int(digits) * scale[units[0]]

    def _drop_sub(value):
        return value[4:] if value.startswith('sub-') else value

    def _drop_ses(value):
        return value.removeprefix('ses-')

    def _filter_pybids_none_any(dct):
        """Convert ``null`` and ``"*"`` to PyBIDS ``Query`` values, also inside lists."""
        from bids.layout import Query

        def _convert(value):
            if isinstance(value, list):
                return [_convert(val) for val in value]

            if value is None:
                return Query.NONE

            if value == '*':
                return Query.ANY

            return value

        return {k: _convert(v) for k, v in dct.items()}

    def _bids_filter(value, parser):
        from json import JSONDecodeError, loads

        if value:
            if not Path(value).exists():
                raise parser.error(f'Path does not exist: <{value}>.')

            try:
                filters = loads(Path(value).read_text(), object_hook=_filter_pybids_none_any)
            except JSONDecodeError as e:
                raise parser.error(f'JSON syntax error in: <{value}>.') from e

            if not isinstance(filters, dict):
                raise parser.error(
                    f'BIDS filter file <{value}> must contain a JSON object of entity filters, '
                    'e.g., {"task": "rest", "run": 1}.'
                )

            nested = sorted(key for key, val in filters.items() if isinstance(val, dict))
            if nested:
                raise parser.error(
                    f'BIDS filter file <{value}> has nested filters for {", ".join(nested)}. '
                    'fMRIPost-Phase only selects BOLD runs, so its filter file is a single '
                    'flat object of entity filters, e.g., {"task": "rest", "run": 1}, '
                    'not fMRIPrep\'s format keyed by data type (e.g., {"bold": {...}}).'
                )

            return filters

    verstr = f'fMRIPost-Phase v{config.environment.version}'
    currentv = Version(config.environment.version)
    is_release = not any(
        (currentv.is_devrelease, currentv.is_prerelease, currentv.is_postrelease),
    )

    parser = ArgumentParser(
        description=(
            f'fMRIPost-Phase: fMRI POSTprocessing of Phase workflow v{config.environment.version}'
        ),
        formatter_class=ArgumentDefaultsHelpFormatter,
        **kwargs,
    )
    PathExists = partial(_path_exists, parser=parser)
    IsFile = partial(_is_file, parser=parser)
    PositiveInt = partial(_min_one, parser=parser)
    PositiveFloat = partial(_positive_float, parser=parser)
    NonNegativeInt = partial(_non_negative_int, parser=parser)
    BIDSFilter = partial(_bids_filter, parser=parser)
    SliceTimeRef = partial(_slice_time_ref, parser=parser)

    # Arguments as specified by BIDS-Apps
    # required, positional arguments
    # IMPORTANT: they must go directly with the parser object
    parser.add_argument(
        'bids_dir',
        action='store',
        type=PathExists,
        help=(
            'The root folder of a BIDS-valid raw dataset '
            '(sub-XXXXX folders should be found at the top level in this folder).'
        ),
    )
    parser.add_argument(
        'output_dir',
        action='store',
        type=Path,
        help='The output path for the outcomes of preprocessing and visual reports',
    )
    parser.add_argument(
        'analysis_level',
        choices=['participant'],
        help=(
            "Processing stage to be run, only 'participant' in the case of "
            'fMRIPost-Phase (see BIDS-Apps specification).'
        ),
    )

    g_phase = parser.add_argument_group('Options for processing phase data')
    g_phase.add_argument(
        '--unwrap',
        dest='unwrap_phase',
        action='store_true',
        default=False,
        help=(
            'Write out unwrapped phase data. Not implemented yet: the phase is only '
            'unwrapped internally (across echoes and over time), for the confounds and '
            'phase regression.'
        ),
    )
    g_phase.add_argument(
        '--jump',
        dest='jump',
        action='store_true',
        default=False,
        help='Calculate and output phase jump file.',
    )
    g_phase.add_argument(
        '--jolt',
        dest='jolt',
        action='store_true',
        default=False,
        help='Calculate and output phase jolt file.',
    )
    g_phase.add_argument(
        '--laplacian',
        dest='laplacian',
        action='store_true',
        default=False,
        help='Calculate and output phase Laplacian file.',
    )
    g_phase.add_argument(
        '--delta-phase',
        dest='delta_phase',
        action='store_true',
        default=False,
        help=(
            'Calculate and output the temporal phase change (delta phi) of each volume '
            'relative to the middle steady-state volume, by complex division, in radians.'
        ),
    )
    g_phase.add_argument(
        '--fqsm',
        dest='fqsm',
        action='store_true',
        default=False,
        help=(
            'Reconstruct a quantitative susceptibility map (QSM) from every volume, with QSMxT, '
            'and output the susceptibility time series (functional QSM), in ppm. '
            'The echoes of a multi-echo run are combined. '
            'This needs MagneticFieldStrength in the BOLD metadata, and takes far longer '
            'than the other derivatives.'
        ),
    )
    g_phase.add_argument(
        '--epi-qsm',
        dest='epi_qsm',
        action='store_true',
        default=False,
        help=(
            'Output the temporal mean of the susceptibility maps of the steady-state volumes '
            '(EPI-QSM), in ppm. It is computed from the same per-volume reconstructions '
            'as --fqsm.'
        ),
    )
    g_phase.add_argument(
        '--vein-mask',
        dest='vein_mask',
        action='store_true',
        default=False,
        help=(
            'Output a mask of the veins, found as focal increases of the temporal mean of '
            'the susceptibility maps (EPI-QSM), in each volume output space. '
            'It is computed from the same per-volume reconstructions as --fqsm.'
        ),
    )
    g_phase.add_argument(
        '--qsm-one-pass',
        dest='qsm_one_pass',
        action='store_true',
        default=False,
        help=(
            'Invert each volume once, with the mask without its noisy or steep voxels, '
            'leaving them empty, instead of filling them from a second inversion '
            '(two-pass masking). This about halves the time of the dipole inversion.'
        ),
    )
    g_phase.add_argument(
        '--fd-thresh',
        dest='fd_thresh',
        type=float,
        default=None,
        metavar='MM',
        help=(
            'With --epi-qsm or --vein-mask, leave out of the average the volumes whose framewise '
            "displacement (from fMRIPrep's confounds) exceeds this threshold, in mm "
            '(default: none are left out).'
        ),
    )
    g_phase.add_argument(
        '--respiration',
        dest='respiration',
        action='store_true',
        default=False,
        help=(
            'Estimate the respiratory waveform from the phase data, slice by slice, '
            'and add it to the confounds. '
            'This needs multiband data with SliceTiming in the BOLD metadata.'
        ),
    )
    g_phase.add_argument(
        '--regression-method',
        action='store',
        choices=['ols', 'odr'],
        default=None,
        dest='regression_method',
        help=(
            'Remove the signal related to the phase, attributed to large veins, from the '
            'magnitude. "ols" (recommended) fits the phase to the magnitude in each voxel '
            'with ordinary least squares, which keeps the signal unrelated to the phase, '
            'but leaves some signal of veins where the phase is noisy. '
            '"odr" uses orthogonal distance regression, which allows for noise in the '
            'phase, but also removes magnitude signal unrelated to it.'
        ),
    )
    g_phase.add_argument(
        '--noise-filter',
        action='store',
        type=PositiveFloat,
        default=None,
        dest='noise_filter',
        metavar='HZ',
        help=(
            'With --regression-method odr, the frequency (in Hz) above which the magnitude '
            'and phase are considered noise, to weight their errors in the fit '
            '(default: 1.1 times the respiration peak of the phase, '
            'or 0.15 if the TR is too long to find it).'
        ),
    )
    g_phase.add_argument(
        '--gift-dimensionality',
        action='store',
        default=0,
        type=int,
        help=(
            'Exact or maximum number of GIFT components to estimate '
            '(positive = exact, negative = maximum). '
            'GIFT is only applied if this is set to something other than 0.'
        ),
    )
    g_phase.add_argument(
        '--retroicor',
        action='store_true',
        default=False,
        help='Apply RETROICOR to complex-valued data.',
    )
    g_phase.add_argument(
        '--thermal-denoise-method',
        action='store',
        dest='thermal_denoise_method',
        default=None,
        choices=['svht'],
        help=(
            'Remove thermal noise from the magnitude and phase data. '
            '"svht" denoises their real and imaginary parts with svht_denoise.'
        ),
    )
    g_phase.add_argument(
        '--return-all-components',
        dest='regressors_all_comps',
        required=False,
        action='store_true',
        default=False,
        help=(
            'Include all components estimated in the HighCor decomposition in the confounds '
            'file, instead of only the components needed to explain 80 percent of the '
            'variance (up to a maximum of 15 components)'
        ),
    )

    g_bids = parser.add_argument_group('Options for filtering BIDS queries')
    g_bids.add_argument(
        '--skip_bids_validation',
        '--skip-bids-validation',
        action='store_true',
        default=False,
        help='Assume the input dataset is BIDS compliant and skip the validation',
    )
    g_bids.add_argument(
        '--participant-label',
        '--participant_label',
        action='store',
        nargs='+',
        type=_drop_sub,
        help=(
            'A space delimited list of participant identifiers or a single '
            'identifier (the sub- prefix can be removed)'
        ),
    )
    g_bids.add_argument(
        '--session-label',
        '--session_label',
        action='store',
        nargs='+',
        type=_drop_ses,
        help=(
            'A space delimited list of session identifiers or a single '
            'identifier (the ses- prefix can be removed)'
        ),
    )
    g_bids.add_argument(
        '-t',
        '--task-id',
        action='store',
        help='Select a specific task to be processed',
    )
    g_bids.add_argument(
        '--echo-idx',
        action='store',
        type=PositiveInt,
        help=(
            'Select a specific echo to be processed in a multi-echo series. '
            'Only runs with this echo are processed. The echo is unwrapped, and its '
            'susceptibility maps are reconstructed, without the other echoes, and '
            'every output is named with its ``echo`` entity.'
        ),
    )
    g_bids.add_argument(
        '--bids-filter-file',
        dest='bids_filters',
        action='store',
        type=BIDSFilter,
        metavar='FILE',
        help=(
            'A JSON file of PyBIDS entity filters used to select the BOLD runs to process, '
            'as a single flat object mapping entity names to values, '
            'e.g., {"task": "rest", "run": 1}. '
            'A value may be a string, a number, a list of accepted values, '
            'null (the entity must be absent) or "*" (the entity must be present). '
            "Unlike fMRIPrep's filter file, it is not keyed by data type "
            '(e.g., {"bold": {...}}).'
        ),
    )
    g_bids.add_argument(
        '-d',
        '--derivatives',
        action=ToDict,
        metavar='PACKAGE=PATH',
        nargs='+',
        help=(
            "Search PATH(s) for pre-computed derivatives: fMRIPrep's outputs for the raw "
            'dataset given as ``bids_dir``. fMRIPost-Phase processes the raw magnitude and '
            'phase data, so they are required. '
            'These may be provided as named folders '
            '(e.g., `--derivatives fmriprep=/path/to/fmriprep`).'
        ),
    )
    g_bids.add_argument(
        '--bids-database-dir',
        metavar='PATH',
        type=Path,
        help=(
            'Path to a PyBIDS database folder, for faster indexing '
            '(especially useful for large datasets). '
            'Will be created if not present.'
        ),
    )

    g_perfm = parser.add_argument_group('Options to handle performance')
    g_perfm.add_argument(
        '--nprocs',
        '--nthreads',
        '--n_cpus',
        '--n-cpus',
        dest='nprocs',
        action='store',
        type=PositiveInt,
        help='Maximum number of threads across all processes',
    )
    g_perfm.add_argument(
        '--omp-nthreads',
        action='store',
        type=PositiveInt,
        help='Maximum number of threads per-process',
    )
    g_perfm.add_argument(
        '--mem',
        '--mem_mb',
        '--mem-mb',
        dest='memory_gb',
        action='store',
        type=_to_gb,
        metavar='MEMORY_MB',
        help='Upper bound memory limit for fMRIPost-Phase processes',
    )
    g_perfm.add_argument(
        '--low-mem',
        action='store_true',
        help='Attempt to reduce memory usage (will increase disk usage in working directory)',
    )
    g_perfm.add_argument(
        '--use-plugin',
        '--nipype-plugin-file',
        action='store',
        metavar='FILE',
        type=IsFile,
        help='Nipype plugin configuration file',
    )
    g_perfm.add_argument(
        '--sloppy',
        action='store_true',
        default=False,
        help='Use low-quality tools for speed - TESTING ONLY',
    )

    g_subset = parser.add_argument_group('Options for performing only a subset of the workflow')
    g_subset.add_argument(
        '--boilerplate-only',
        '--boilerplate_only',
        action='store_true',
        default=False,
        help='Generate boilerplate only',
    )
    g_subset.add_argument(
        '--reports-only',
        action='store_true',
        default=False,
        help=(
            "Only generate reports, don't run workflows. "
            'This will only rerun report aggregation, not reportlet generation for specific '
            'nodes.'
        ),
    )

    g_conf = parser.add_argument_group('Workflow configuration')
    g_conf.add_argument(
        '--output-spaces',
        nargs='*',
        action=OutputReferencesAction,
        help=(
            'Spaces to write the phase derivatives in. Standard spaces take the form '
            '``<SPACE>[:cohort-<label>][:res-<resolution>]``, where ``<SPACE>`` is a '
            'TemplateFlow template; without ``res``, the template is sampled at the '
            'resolution of the BOLD series. The nonstandard spaces ``T1w``/``anat`` (the '
            'anatomical reference) and ``func``/``run``/``boldref`` (the BOLD reference) '
            'are also supported. The derivatives are computed from the raw magnitude and '
            'phase data with fMRIPrep\'s transforms (see "Options for resampling the raw '
            'BOLD series"). By default, outputs are written in the BOLD reference space '
            'only. '
            'For details, see https://fmriprep.readthedocs.io/en/'
            f'{currentv.base_version if is_release else "latest"}/spaces.html'
        ),
    )
    g_conf.add_argument(
        '--cifti-output',
        nargs='?',
        const='91k',
        default=False,
        choices=('91k', '170k'),
        type=str,
        help=(
            'Write CIFTI outputs at this number of grayordinates (default: 91k): the '
            'derivatives are sampled on the cortical surface, as fMRIPrep samples its '
            'BOLD series. The phase change (desc-deltaPhase), which wraps, is not.'
        ),
    )
    g_conf.add_argument(
        '--error-on-warnings',
        dest='err_on_warn',
        action='store_true',
        default=False,
        help=(
            "Raise an error, instead of a warning, when fMRIPost-Phase's checks of "
            'its inputs or outputs fail'
        ),
    )

    g_resample = parser.add_argument_group(
        'Options for resampling the raw BOLD series',
        description=(
            'fMRIPost-Phase resamples the raw magnitude and phase data with the transforms '
            "fMRIPrep estimated, reproducing fMRIPrep's processing as recorded in its "
            'outputs.'
        ),
    )
    g_resample.add_argument(
        '--ignore',
        required=False,
        action='store',
        nargs='+',
        default=[],
        choices=['slicetiming', 'fmap-jacobian', 'goodvoxels'],
        help=(
            "Skip selected processing steps, whatever fMRIPrep's records say "
            '(a space delimited list).\n'
            ' * slicetiming: do not slice-timing correct the raw magnitude data\n'
            ' * fmap-jacobian: do not modulate fieldmap correction by the Jacobian\n'
            ' * goodvoxels: do not use the good-voxels mask fMRIPrep wrote (with its '
            '--project-goodvoxels) when sampling onto surfaces and CIFTI grayordinates'
        ),
    )
    g_resample.add_argument(
        '--force',
        required=False,
        action='store',
        nargs='+',
        default=[],
        choices=['resample', 'slicetiming', 'fmap-jacobian'],
        help=(
            'Force selected processing choices, overriding automatic selections '
            '(a space delimited list).\n'
            ' * resample: no effect, as fMRIPost-Phase always generates its outputs from '
            'the raw data\n'
            ' * slicetiming: slice-timing correct the raw magnitude data to '
            '--slice-time-ref\n'
            ' * fmap-jacobian: modulate fieldmap correction by the Jacobian'
        ),
    )
    g_resample.add_argument(
        '--slice-time-ref',
        required=False,
        action='store',
        default=0.5,
        type=SliceTimeRef,
        help=(
            'With --force slicetiming, or when fMRIPrep left no record of its slice-timing '
            'correction: the time of the reference slice to correct BOLD values to, as a '
            'fraction of acquisition time. 0 indicates the start, 0.5 the midpoint, and 1 '
            'the end of acquisition. The alias `start` corresponds to 0, and `middle` to '
            '0.5. The default value is 0.5.'
        ),
    )
    g_conf.add_argument(
        '--dummy-scans',
        required=False,
        action='store',
        default=None,
        type=NonNegativeInt,
        help='Number of nonsteady-state volumes. Overrides automatic detection.',
    )
    g_conf.add_argument(
        '--random-seed',
        dest='_random_seed',
        action='store',
        type=int,
        default=None,
        help='Initialize the random seed for the workflow',
    )

    g_outputs = parser.add_argument_group('Options for modulating outputs')
    g_outputs.add_argument(
        '--md-only-boilerplate',
        action='store_true',
        default=False,
        help='Skip generation of HTML and LaTeX formatted citation with pandoc',
    )
    g_outputs.add_argument(
        '--aggregate-session-reports',
        dest='aggr_ses_reports',
        action='store',
        type=PositiveInt,
        default=4,
        help=(
            "Maximum number of sessions aggregated in one subject's visual report. "
            'If exceeded, visual reports are split by session.'
        ),
    )

    g_carbon = parser.add_argument_group('Options for carbon usage tracking')
    g_carbon.add_argument(
        '--track-carbon',
        action='store_true',
        help='Tracks power draws using CodeCarbon package',
    )
    g_carbon.add_argument(
        '--country-code',
        action='store',
        default='CAN',
        type=str,
        help='Country ISO code used by carbon trackers',
    )

    g_other = parser.add_argument_group('Other options')
    g_other.add_argument('--version', action='version', version=verstr)
    g_other.add_argument(
        '-v',
        '--verbose',
        dest='verbose_count',
        action='count',
        default=0,
        help='Increases log verbosity for each occurrence, debug level is -vvv',
    )
    g_other.add_argument(
        '-w',
        '--work-dir',
        action='store',
        type=Path,
        default=Path('work').absolute(),
        help='Path where intermediate results should be stored',
    )
    g_other.add_argument(
        '--clean-workdir',
        action='store_true',
        default=False,
        help='Clears working directory of contents. Use of this flag is not '
        'recommended when running concurrent processes of fMRIPost-Phase.',
    )
    g_other.add_argument(
        '--resource-monitor',
        action='store_true',
        default=False,
        help="Enable Nipype's resource monitoring to keep track of memory and CPU usage",
    )
    g_other.add_argument(
        '--config-file',
        action='store',
        metavar='FILE',
        help='Use pre-generated configuration file. Values in file will be overridden '
        'by command-line arguments.',
    )
    g_other.add_argument(
        '--write-graph',
        action='store_true',
        default=False,
        help='Write workflow graph.',
    )
    g_other.add_argument(
        '--stop-on-first-crash',
        action='store_true',
        default=False,
        help='Force stopping on first crash, even if a work directory was specified.',
    )
    g_other.add_argument(
        '--notrack',
        action='store_true',
        default=False,
        help='Opt out of sending tracking information of this run to '
        'the NiPreps developers. This information helps to '
        'improve NiPreps and provides an indicator of real '
        'world usage crucial for obtaining funding.',
    )
    g_other.add_argument(
        '--debug',
        action='store',
        nargs='+',
        choices=config.DEBUG_MODES + ('all',),
        help="Debug mode(s) to enable. 'all' is alias for all available modes.",
    )

    latest = check_latest()
    if latest is not None and currentv < latest:
        print(
            f"""\
You are using fMRIPost-Phase-{currentv},
and a newer version of fMRIPost-Phase is available: {latest}.
Please check out our documentation about how and when to upgrade:
https://fmriprep.readthedocs.io/en/latest/faq.html#upgrading""",
            file=sys.stderr,
        )

    _blist = is_flagged()
    if _blist[0]:
        _reason = _blist[1] or 'unknown'
        print(
            f"""\
WARNING: Version {config.environment.version} of fMRIPost-Phase (current) has been FLAGGED
(reason: {_reason}).
That means some severe flaw was found in it and we strongly
discourage its usage.""",
            file=sys.stderr,
        )

    return parser


def _explicit_dests(parser, args=None, namespace=None):
    """Return the destinations of the options given explicitly on the command line.

    The arguments are parsed a second time with every default suppressed, so only
    options (and positional arguments) that were actually passed, or preset on
    ``namespace``, end up in the namespace. The parser's defaults are restored afterwards.

    Custom actions may read their destination (or another one) from the namespace
    before setting it, e.g., niworkflows' ``OutputReferencesAction`` does
    ``getattr(namespace, self.dest)``. So reading a destination that was not set
    returns (a copy of) its original default, without adding it to the namespace.
    """
    from argparse import SUPPRESS, Namespace
    from copy import deepcopy

    defaults = {action: action.default for action in parser._actions}
    fallbacks = {
        action.dest: default
        for action, default in defaults.items()
        if action.dest is not SUPPRESS and default is not SUPPRESS
    }

    class _ExplicitNamespace(Namespace):
        def __getattr__(self, name):
            # Only called for attributes that are not set
            if name in fallbacks:
                return deepcopy(fallbacks[name])

            raise AttributeError(name)

    explicit = _ExplicitNamespace(**vars(namespace or Namespace()))
    try:
        for action in defaults:
            action.default = SUPPRESS

        parser.parse_args(args, explicit)
    finally:
        for action, default in defaults.items():
            action.default = default

    return set(vars(explicit))


def parse_args(args=None, namespace=None):
    """Parse args and run further checks on the command line."""

    import logging
    from copy import copy

    # Arguments are parsed twice with --config-file, so neither may be used up by the first parse
    if args is not None:
        args = list(args)

    explicit_namespace = copy(namespace)

    parser = _build_parser()
    opts = parser.parse_args(args, namespace)
    settings = vars(opts)

    if opts.config_file:
        new_run_uuid = config.execution.run_uuid
        config.load(opts.config_file, init=False)
        config.loggers.cli.info(f'Loaded previous configuration file {opts.config_file}')

        # Only options given on the command line override the file, not argparse defaults
        explicit = _explicit_dests(parser, args, explicit_namespace)
        settings = {k: v for k, v in settings.items() if k in explicit}

        # Reports-only runs (set on the command line or in the file) reuse the file's run UUID
        if not settings.get('reports_only', config.execution.reports_only):
            config.execution.run_uuid = new_run_uuid

    if not opts.config_file or 'verbose_count' in settings:
        config.execution.log_level = int(max(25 - 5 * opts.verbose_count, logging.DEBUG))

    config.from_dict(settings, init=['nipype'])

    # Consistency checks
    conflicts = set(config.workflow.force or ()) & set(config.workflow.ignore or ())
    if conflicts:
        names = ', '.join(f'`{name}`' for name in sorted(conflicts))
        parser.error(
            f'Cannot force and ignore {names} at the same time. '
            'Remove them from either the `--force` or the `--ignore` option.'
        )

    if config.workflow.fd_thresh is not None:
        import math

        if not (math.isfinite(config.workflow.fd_thresh) and config.workflow.fd_thresh > 0):
            parser.error(
                f'--fd-thresh must be a finite, positive number, not {config.workflow.fd_thresh}.'
            )

        if not (config.workflow.epi_qsm or config.workflow.vein_mask):
            parser.error('--fd-thresh only applies to EPI-QSM: add --epi-qsm or --vein-mask.')

    if config.workflow.noise_filter is not None and config.workflow.regression_method == 'ols':
        parser.error('--noise-filter only applies to --regression-method odr.')

    if not config.execution.notrack:
        import importlib.util

        if importlib.util.find_spec('sentry_sdk') is None:
            config.execution.notrack = True
            config.loggers.cli.warning('Telemetry disabled because sentry_sdk is not installed.')
        else:
            config.loggers.cli.info(
                'Telemetry system to collect crashes and errors is enabled '
                '- thanks for your feedback!. Use option ``--notrack`` to opt out.'
            )

    # Retrieve logging level
    build_log = config.loggers.cli

    # Load base plugin_settings from file if --use-plugin
    if opts.use_plugin is not None:
        import yaml

        with open(opts.use_plugin) as f:
            plugin_settings = yaml.safe_load(f)
        _plugin = plugin_settings.get('plugin')
        if _plugin:
            config.nipype.plugin = _plugin
            config.nipype.plugin_args = plugin_settings.get('plugin_args', {})
            config.nipype.nprocs = opts.nprocs or config.nipype.plugin_args.get(
                'n_procs', config.nipype.nprocs
            )

    # Resource management options
    # Note that we're making strong assumptions about valid plugin args
    # This may need to be revisited if people try to use batch plugins
    if 1 < config.nipype.nprocs < config.nipype.omp_nthreads:
        build_log.warning(
            f'Per-process threads (--omp-nthreads={config.nipype.omp_nthreads}) exceed '
            f'total threads (--nthreads/--n_cpus={config.nipype.nprocs})'
        )

    bids_dir = config.execution.bids_dir
    output_dir = config.execution.output_dir
    derivatives = config.execution.derivatives
    work_dir = config.execution.work_dir
    version = config.environment.version

    # Wipe out existing work_dir
    if opts.clean_workdir and work_dir.exists():
        from niworkflows.utils.misc import clean_directory

        build_log.info(f'Clearing previous fMRIPost-Phase working directory: {work_dir}')
        if not clean_directory(work_dir):
            build_log.warning(f'Could not clear all contents of working directory: {work_dir}')

    # Update the config with an empty dict to trigger initialization of all config
    # sections (we used `init=False` above).
    # This must be done after cleaning the work directory, or we could delete an
    # open SQLite database
    config.from_dict({})

    # Ensure input and output folders are not the same
    if output_dir == bids_dir:
        recommended_path = bids_dir / 'derivatives' / f'fmripost_phase-{version.split("+")[0]}'
        parser.error(
            'The selected output folder is the same as the input BIDS folder. '
            f'Please modify the output path (suggestion: {recommended_path}.'
        )

    if bids_dir in work_dir.parents:
        parser.error(
            'The selected working directory is a subdirectory of the input BIDS folder. '
            'Please modify the output path.'
        )

    # Validate raw inputs if running in raw+derivatives mode.
    if derivatives and not opts.skip_bids_validation:
        from fmripost_phase.utils.bids import validate_input_dir

        build_log.info(
            'Making sure the input data is BIDS compliant (warnings can be ignored in most cases).'
        )
        validate_input_dir(
            config.environment.exec_env,
            bids_dir,
            config.execution.participant_label,
        )

    # Setup directories
    config.execution.log_dir = config.execution.output_dir / 'logs'
    # Check and create output and working directories
    config.execution.log_dir.mkdir(exist_ok=True, parents=True)
    work_dir.mkdir(exist_ok=True, parents=True)

    # Force initialization of the BIDSLayout
    config.execution.init()
    all_subjects = config.execution.layout.get_subjects()
    if config.execution.participant_label is None:
        config.execution.participant_label = all_subjects

    participant_label = set(config.execution.participant_label)
    missing_subjects = participant_label - set(all_subjects)
    if missing_subjects:
        parser.error(
            'One or more participant labels were not found in the BIDS directory: '
            f'{", ".join(missing_subjects)}.'
        )

    config.execution.participant_label = sorted(participant_label)
