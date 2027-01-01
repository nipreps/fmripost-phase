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
"""Tests for the command-line parser."""

import pytest

from fmripost_phase.cli.parser import _build_parser


def _base_args(tmp_path):
    """The positional arguments, and the derivatives that fMRIPost-Phase requires."""
    return [str(tmp_path), str(tmp_path / 'out'), 'participant', '-d', f'fmriprep={tmp_path}']


def _parse(tmp_path, *args):
    return _build_parser().parse_args([*_base_args(tmp_path), *args])


def test_bids_filter_file(tmp_path):
    from bids.layout import Query

    filter_file = tmp_path / 'filters.json'
    filter_file.write_text('{"task": "rest", "run": 1, "acquisition": null, "echo": "*"}')
    opts = _parse(tmp_path, '--bids-filter-file', str(filter_file))
    assert opts.bids_filters == {
        'task': 'rest',
        'run': 1,
        'acquisition': Query.NONE,
        'echo': Query.ANY,
    }


def test_bids_filter_file_lists(tmp_path):
    """``null`` and ``"*"`` inside lists are converted to ``Query`` values too."""
    from bids.layout import Query

    filter_file = tmp_path / 'filters.json'
    filter_file.write_text('{"run": [1, "*"], "session": ["01", null]}')
    filters = _parse(tmp_path, '--bids-filter-file', str(filter_file)).bids_filters
    assert filters == {'run': [1, Query.ANY], 'session': ['01', Query.NONE]}
    assert filters['run'][1] is Query.ANY
    assert filters['session'][1] is Query.NONE


def test_respiration_is_opt_in(tmp_path):
    assert _parse(tmp_path).respiration is False
    assert _parse(tmp_path, '--respiration').respiration is True


def test_delta_phase(tmp_path):
    """--delta-phase is opt-in, and its reference volume cannot be chosen."""
    assert _parse(tmp_path).delta_phase is False
    assert _parse(tmp_path, '--delta-phase').delta_phase is True
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--delta-phase-reference', 'mean')


def test_qsm_options(tmp_path):
    """fQSM and EPI-QSM are opt-in, with two-pass masking unless --qsm-one-pass."""
    opts = _parse(tmp_path)
    assert opts.fqsm is False
    assert opts.epi_qsm is False
    assert opts.vein_mask is False
    assert opts.qsm_one_pass is False
    opts = _parse(tmp_path, '--fqsm', '--epi-qsm', '--vein-mask', '--qsm-one-pass')
    assert opts.fqsm is True
    assert opts.epi_qsm is True
    assert opts.vein_mask is True
    assert opts.qsm_one_pass is True


def test_fd_thresh(tmp_path):
    assert _parse(tmp_path).fd_thresh is None
    assert _parse(tmp_path, '--epi-qsm', '--fd-thresh', '0.5').fd_thresh == 0.5


@pytest.mark.parametrize(
    ('args', 'message'),
    [
        (['--fd-thresh', '0.5'], 'add --epi-qsm'),
        (['--epi-qsm', '--fd-thresh', '0'], 'finite, positive'),
        (['--epi-qsm', '--fd-thresh', 'nan'], 'finite, positive'),
        (['--epi-qsm', '--fd-thresh', 'inf'], 'finite, positive'),
    ],
)
def test_fd_thresh_checks(tmp_path, restore_config, capsys, args, message):
    with pytest.raises(SystemExit):
        _config_parse(tmp_path, *args)

    assert message in capsys.readouterr().err


def test_fd_thresh_vein_mask(tmp_path, restore_config):
    """--fd-thresh also applies to the average that the vein mask is found in."""
    _config_parse(tmp_path, '--vein-mask', '--fd-thresh', '0.5')
    assert restore_config.workflow.fd_thresh == 0.5


def test_unwrap(tmp_path):
    """--unwrap is accepted; building the workflow refuses it (not implemented yet)."""
    assert _parse(tmp_path).unwrap_phase is False
    assert _parse(tmp_path, '--unwrap').unwrap_phase is True


def test_derivatives_optional(tmp_path):
    """--derivatives is checked when the workflow is built, as the common options are."""
    opts = _build_parser().parse_args([str(tmp_path), str(tmp_path / 'out'), 'participant'])
    assert opts.derivatives is None


def test_gift_dimensionality_default(tmp_path):
    """By default, GIFT is not applied."""
    assert _parse(tmp_path).gift_dimensionality == 0


def test_thermal_denoise_method(tmp_path):
    """svht is the only thermal denoising method."""
    assert _parse(tmp_path).thermal_denoise_method is None
    opts = _parse(tmp_path, '--thermal-denoise-method', 'svht')
    assert opts.thermal_denoise_method == 'svht'
    for removed in ('nordic', 'mppca'):
        with pytest.raises(SystemExit):
            _parse(tmp_path, '--thermal-denoise-method', removed)


@pytest.mark.parametrize(('value', 'expected'), [('0', 0), ('4', 4)])
def test_dummy_scans(tmp_path, value, expected):
    assert _parse(tmp_path, '--dummy-scans', value).dummy_scans == expected


@pytest.mark.parametrize('value', ['-1', 'two', '1.5'])
def test_dummy_scans_invalid(tmp_path, value):
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--dummy-scans', value)


@pytest.mark.parametrize(
    'content',
    [
        # fMRIPrep's format, keyed by data type
        '{"bold": {"task": "rest"}}',
        '["task", "rest"]',
        '{"task": ',
    ],
)
def test_bids_filter_file_invalid(tmp_path, content):
    filter_file = tmp_path / 'filters.json'
    filter_file.write_text(content)
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--bids-filter-file', str(filter_file))


def test_explicit_dests(tmp_path):
    from fmripost_phase.cli.parser import _explicit_dests

    parser = _build_parser()
    args = [*_base_args(tmp_path), '--ignore', 'slicetiming']
    assert _explicit_dests(parser, args) == {
        'bids_dir',
        'output_dir',
        'analysis_level',
        'derivatives',
        'ignore',
    }
    # Defaults are restored after the second parse
    assert parser.get_default('ignore') == []
    assert parser.get_default('work_dir') is not None


@pytest.mark.parametrize(
    ('args', 'dests'),
    [
        # Repeated options read their earlier values
        (['-vv', '-v'], {'verbose_count'}),
        # ToDict reads its destination from the namespace
        (['--derivatives', 'fmriprep=/data/fmriprep'], {'derivatives'}),
        (['--debug', 'all'], {'debug'}),
    ],
)
def test_explicit_dests_custom_actions(tmp_path, args, dests):
    """Actions that read the namespace work while the explicit options are detected."""
    from argparse import Namespace

    from fmripost_phase.cli.parser import _explicit_dests

    parser = _build_parser()
    args = [*_base_args(tmp_path), *args]
    expected = vars(parser.parse_args(args))
    explicit = _explicit_dests(parser, args, Namespace(dummy_scans=2))
    assert explicit == {
        'bids_dir',
        'output_dir',
        'analysis_level',
        'derivatives',
        'dummy_scans',
        *dests,
    }
    # The values of the second parse are not used, but the defaults must be untouched
    assert vars(parser.parse_args(args)).keys() == expected.keys()
    assert parser.get_default('derivatives') is None
    assert parser.get_default('verbose_count') == 0


def _config_parse(tmp_path, *args, execution='', namespace=None, wrap=list):
    """Run ``parse_args`` on a minimal BIDS dataset with a config file.

    ``execution`` adds TOML lines to the file's execution section, and ``wrap``
    converts the argument list before it is passed (e.g., to a one-shot iterator).
    """
    import json

    from fmripost_phase.cli.parser import parse_args

    bids_dir = tmp_path / 'bids'
    bids_dir.mkdir(exist_ok=True)
    (bids_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'test', 'BIDSVersion': '1.9.0'}),
    )
    fmriprep_dir = tmp_path / 'fmriprep'
    fmriprep_dir.mkdir(exist_ok=True)
    (fmriprep_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'fMRIPrep', 'BIDSVersion': '1.9.0', 'DatasetType': 'derivative'}),
    )
    if '-d' not in args:
        args = (*args, '-d', f'fmriprep={fmriprep_dir}')

    config_file = tmp_path / 'config.toml'
    config_file.write_text(
        '[execution]\n'
        f'work_dir = "{(tmp_path / "file_work").as_posix()}"\n'
        'log_level = 20\n'
        f'{execution}'
        '[workflow]\n'
        'ignore = ["slicetiming"]\n'
        'dummy_scans = 2\n'
    )
    parse_args(
        wrap(
            [
                str(bids_dir),
                str(tmp_path / 'out'),
                'participant',
                '--notrack',
                '--config-file',
                str(config_file),
                *args,
            ],
        ),
        namespace,
    )


def test_config_file_values_kept(tmp_path, restore_config):
    """Values in the config file are not overwritten by argparse defaults."""
    config = restore_config
    _config_parse(tmp_path)
    assert config.workflow.ignore == ['slicetiming']
    assert config.workflow.dummy_scans == 2
    assert config.execution.work_dir == tmp_path / 'file_work'
    assert config.execution.log_level == 20
    assert config.execution.output_dir == tmp_path / 'out'


def test_config_file_cli_overrides(tmp_path, restore_config):
    """Options given on the command line override the config file."""
    config = restore_config
    _config_parse(
        tmp_path,
        '--ignore',
        'fmap-jacobian',
        '-w',
        str(tmp_path / 'cli_work'),
        '-vv',
    )
    assert config.workflow.ignore == ['fmap-jacobian']
    assert config.workflow.dummy_scans == 2
    assert config.execution.work_dir == tmp_path / 'cli_work'
    assert config.execution.log_level == 15


FILE_RUN_UUID = '20200101-000000_00000000-0000-0000-0000-000000000000'


@pytest.mark.parametrize(
    ('execution', 'args', 'reuses_uuid'),
    [
        # Reports-only set in the file reuses the file's run UUID
        (f'run_uuid = "{FILE_RUN_UUID}"\nreports_only = true\n', (), True),
        # Reports-only set on the command line does too
        (f'run_uuid = "{FILE_RUN_UUID}"\n', ('--reports-only',), True),
        # A full run gets a new run UUID
        (f'run_uuid = "{FILE_RUN_UUID}"\n', (), False),
    ],
)
def test_config_file_run_uuid(tmp_path, restore_config, execution, args, reuses_uuid):
    config = restore_config
    new_run_uuid = config.execution.run_uuid
    _config_parse(tmp_path, *args, execution=execution)
    assert config.execution.reports_only is reuses_uuid
    assert config.execution.run_uuid == (FILE_RUN_UUID if reuses_uuid else new_run_uuid)


def test_config_file_namespace_overrides(tmp_path, restore_config):
    """Values preset on the namespace passed to ``parse_args`` override the file."""
    from argparse import Namespace

    config = restore_config
    _config_parse(tmp_path, namespace=Namespace(dummy_scans=5))
    assert config.workflow.dummy_scans == 5
    assert config.workflow.ignore == ['slicetiming']


def test_config_file_iterator_args(tmp_path, restore_config):
    """A one-shot iterator of arguments works with a config file."""
    config = restore_config
    _config_parse(tmp_path, '--dummy-scans', '5', wrap=iter)
    assert config.workflow.dummy_scans == 5
    assert config.workflow.ignore == ['slicetiming']


def test_config_file_end_to_end(tmp_path, restore_config):
    """Options given with a config file survive writing and reloading ``config.toml``.

    This is what ``fmripost-phase`` does: ``parse_args``, then ``config.to_filename``
    and ``config.load`` (in the workflow-building process and after it).
    """
    from bids.layout import Query

    config = restore_config
    filter_file = tmp_path / 'filters.json'
    filter_file.write_text('{"task": "rest", "run": [1, "*"], "session": ["01", null]}')
    _config_parse(
        tmp_path,
        '--bids-filter-file',
        str(filter_file),
        '--dummy-scans',
        '3',
    )

    def _check():
        filters = config.execution.bids_filters
        assert filters == {
            'task': 'rest',
            'run': [1, Query.ANY],
            'session': ['01', Query.NONE],
        }
        assert type(filters['run'][0]) is int
        assert filters['run'][1] is Query.ANY
        assert filters['session'][1] is Query.NONE
        assert config.workflow.dummy_scans == 3
        # Kept from the original config file
        assert config.workflow.ignore == ['slicetiming']

    _check()

    config_file = tmp_path / 'written.toml'
    config.to_filename(config_file)

    config.execution.bids_filters = None
    config.workflow.dummy_scans = None
    config.workflow.ignore = ['fmap-jacobian']
    config.load(config_file, init=('execution',))
    _check()


def test_raw_derivatives_validation_no_t1w(tmp_path, restore_config, monkeypatch):
    """Raw+derivatives mode validates the raw dataset without requiring a T1w.

    Anatomical inputs come from the derivatives. The BIDS validator has no T1w
    requirement, and the configuration that ``parse_args`` passes on must not promote
    any issue to an error.
    """
    import json
    import subprocess
    from pathlib import Path

    fmriprep_dir = tmp_path / 'fmriprep'
    fmriprep_dir.mkdir()
    (fmriprep_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'fMRIPrep', 'BIDSVersion': '1.9.0', 'DatasetType': 'derivative'}),
    )

    validator_configs = []

    def _check_call(cmd, *args, **kwargs):
        # The validator configuration is a temporary file, so read it while it exists
        assert cmd[0] == 'bids-validator-deno'
        validator_configs.append(json.loads(Path(cmd[cmd.index('--config') + 1]).read_text()))
        return 0

    monkeypatch.setattr(subprocess, 'check_call', _check_call)
    _config_parse(tmp_path, '-d', f'fmriprep={fmriprep_dir}')
    assert len(validator_configs) == 1
    assert not validator_configs[0].get('error')


def test_session_label(tmp_path):
    """Sessions are given with or without their prefix."""
    assert _parse(tmp_path).session_label is None
    opts = _parse(tmp_path, '--session-label', 'ses-pre', 'post')
    assert opts.session_label == ['pre', 'post']


def test_echo_idx(tmp_path):
    assert _parse(tmp_path).echo_idx is None
    assert _parse(tmp_path, '--echo-idx', '2').echo_idx == 2
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--echo-idx', '0')


def test_regression_method(tmp_path):
    """Phase regression is opt-in, with one of two methods."""
    assert _parse(tmp_path).regression_method is None
    for method in ('ols', 'odr'):
        assert _parse(tmp_path, '--regression-method', method).regression_method == method

    with pytest.raises(SystemExit):
        _parse(tmp_path, '--regression-method', 'tls')


def test_noise_filter_needs_odr(tmp_path, restore_config, capsys):
    """Ordinary least squares does not use the noise cutoff, so it is not ignored silently."""
    with pytest.raises(SystemExit):
        _config_parse(tmp_path, '--regression-method', 'ols', '--noise-filter', '0.2')

    assert '--noise-filter only applies to' in capsys.readouterr().err


def test_noise_filter(tmp_path):
    """The noise cutoff is estimated from the phase, unless a frequency is given."""
    parser = _build_parser()
    args = [*_base_args(tmp_path), '--regression-method', 'odr']
    assert parser.parse_args(args).noise_filter is None
    assert parser.parse_args([*args, '--noise-filter', '0.2']).noise_filter == 0.2


@pytest.mark.parametrize('value', ['0', '-0.1', 'inf', 'nan', 'auto'])
def test_noise_filter_invalid(tmp_path, value):
    """The noise cutoff must be a finite frequency above 0."""
    with pytest.raises(SystemExit):
        _build_parser().parse_args([*_base_args(tmp_path), f'--noise-filter={value}'])
