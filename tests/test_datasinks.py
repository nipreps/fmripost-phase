"""Tests of the datasinks: they are scheduled as other nodes, with memory estimates."""

import ast
from pathlib import Path

from fmripost.workflows.runs import estimate_datasink_mem_gb

import fmripost_phase
from fmripost_phase.interfaces.bids import DerivativesDataSink

WORKFLOWS = Path(fmripost_phase.__file__).parent / 'workflows'


def _is_datasink(call):
    return isinstance(call, ast.Call) and getattr(call.func, 'id', None) == 'DerivativesDataSink'


def test_datasink_nodes_have_estimates():
    """Every node that writes a derivative has an estimate, and runs as other nodes do.

    With ``run_without_submitting``, Nipype would write one file at a time in its main
    process, and start nothing meanwhile.
    """
    nodes = [
        (path.name, call.lineno, {keyword.arg for keyword in call.keywords})
        for path in sorted(WORKFLOWS.glob('*.py'))
        for call in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
        if isinstance(call, ast.Call) and call.args and _is_datasink(call.args[0])
    ]
    assert nodes
    assert [node for node in nodes if 'mem_gb' not in node[2]] == []
    assert [node for node in nodes if 'run_without_submitting' in node[2]] == []


def _datasinks(workflow):
    nodes = [workflow.get_node(name) for name in workflow.list_node_names()]
    return {node.name: node for node in nodes if isinstance(node.interface, DerivativesDataSink)}


def test_single_subject_wf_datasinks():
    """The datasinks of a whole workflow are scheduled with their estimates."""
    from fmripost_phase.utils.docs import mock_config
    from fmripost_phase.workflows.base import init_single_subject_wf

    with mock_config():
        datasinks = _datasinks(init_single_subject_wf('01'))

    base = estimate_datasink_mem_gb()
    assert datasinks
    for name, node in datasinks.items():
        assert not node.run_without_submitting, name
        assert node.mem_gb >= base, name
