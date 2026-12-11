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


def test_unwrap_is_disabled(tmp_path, capsys):
    """--unwrap is refused, with the reason, and unwrapped phase is not written."""
    assert _parse(tmp_path).unwrap_phase is False
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--unwrap')

    assert '--unwrap is disabled for now' in capsys.readouterr().err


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


@pytest.fixture
def restore_config():
    """Restore the global config sections that ``parse_args`` modifies.

    Settings that ``parse_args`` checks against the input dataset start from their
    defaults, since earlier tests (e.g., ``mock_config``) may leave others behind.
    """
    from fmripost_phase import config

    sections = (config.execution, config.workflow, config.nipype, config.seeds)
    saved = {
        section: {k: v for k, v in vars(section).items() if not k.startswith('__')}
        for section in sections
    }
    for name, value in (
        ('participant_label', None),
        ('task_id', None),
        ('bids_filters', None),
        ('derivatives', {}),
        ('bids_database_dir', None),
        ('layout', None),
        ('_layout', None),
        ('reports_only', False),
    ):
        setattr(config.execution, name, value)

    yield config
    for section, attrs in saved.items():
        for name in set(vars(section)) - set(attrs):
            if not name.startswith('__'):
                delattr(section, name)

        for name, value in attrs.items():
            setattr(section, name, value)

    config.loggers.init()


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
    config.workflow.ignore = ['fieldmaps']
    config.load(config_file, init=('execution',))
    _check()


def test_raw_derivatives_validation_no_t1w(tmp_path, restore_config, monkeypatch):
    """Raw+derivatives mode does not require a T1w in the raw dataset.

    Anatomical inputs come from the derivatives, so ``NO_T1W`` must not be an error
    in the BIDS validator configuration that ``parse_args`` passes on.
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
        validator_configs.append(json.loads(Path(cmd[cmd.index('-c') + 1]).read_text()))
        return 0

    monkeypatch.setattr(subprocess, 'check_call', _check_call)
    _config_parse(tmp_path, '-d', f'fmriprep={fmriprep_dir}')
    assert len(validator_configs) == 1
    assert 'NO_T1W' not in validator_configs[0]['error']
