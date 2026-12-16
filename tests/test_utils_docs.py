"""Tests for fmripost_phase.utils.docs."""

from fmripost_phase.utils.docs import mock_config


def test_mock_config_builds_documented_workflows():
    """The ``.. workflow::`` directives of the documentation build without real data."""
    from fmripost_phase import config
    from fmripost_phase.workflows.base import (
        init_fmripost_phase_wf,
        init_single_subject_wf,
    )

    with mock_config():
        temp_dirs = [
            config.execution.bids_dir,
            config.execution.output_dir,
            config.execution.work_dir,
            config.execution.log_dir,
        ]
        assert all(temp_dir.is_dir() for temp_dir in temp_dirs)

        subject_wf = init_single_subject_wf('01')
        assert subject_wf.name == 'sub_01_wf'

        wf = init_fmripost_phase_wf()
        assert wf.list_node_names()

    assert not any(temp_dir.exists() for temp_dir in temp_dirs)


def test_mock_config_restores_config(monkeypatch, tmp_path):
    """On exit, the config is as before: no setting points to a removed directory."""
    from fmripost_phase import config

    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)
    monkeypatch.setattr(config.workflow, 'dummy_scans', 3)
    with mock_config():
        assert config.execution.output_dir != tmp_path
        config.workflow.dummy_scans = 5
        config.workflow.mock_config_extra = True

    assert config.execution.output_dir == tmp_path
    assert config.workflow.dummy_scans == 3
    assert not hasattr(config.workflow, 'mock_config_extra')
