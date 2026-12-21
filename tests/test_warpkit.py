"""Tests for the warpkit interfaces."""

import json

from fmripost_phase.interfaces.warpkit import WarpkitUnwrap


def test_warpkit_unwrap_cmdline(tmp_path):
    """The interface uses warpkit >= 1.5's wk-unwrap-phase options and output names."""
    files = {}
    for kind in ('mag', 'phase', 'json'):
        files[kind] = []
        for echo in (1, 2):
            path = tmp_path / f'echo-{echo}_{kind}.{"json" if kind == "json" else "nii"}'
            path.write_text(json.dumps({'EchoTime': 0.01 * echo}) if kind == 'json' else '')
            files[kind].append(str(path))

    unwrap = WarpkitUnwrap(
        magnitude=files['mag'],
        phase=files['phase'],
        metadata=files['json'],
        n_cpus=2,
    )
    cmdline = unwrap.cmdline
    assert cmdline.startswith('wk-unwrap-phase ')
    assert '--out-prefix warpkit' in cmdline
    assert '--n-cpus 2' in cmdline
    assert '--noiseframes 0' in cmdline
    assert '--wrap_limit' not in cmdline
    assert f'--phase {" ".join(files["phase"])}' in cmdline

    outputs = unwrap._list_outputs()
    assert [p.rsplit('/', 1)[-1] for p in outputs['unwrapped']] == [
        'warpkit_unwrapped_echo-01.nii',
        'warpkit_unwrapped_echo-02.nii',
    ]
    assert outputs['masks'].endswith('warpkit_masks.nii')


def test_warpkit_unwrap_warns_on_narrow_phase(tmp_path, monkeypatch, caplog):
    """A phase series that does not span 2*pi is flagged before warpkit rescales it."""
    import logging

    import nibabel as nb
    import numpy as np
    from nipype.interfaces.base import CommandLine

    rng = np.random.default_rng(0)
    files = {'mag': [], 'phase': [], 'json': []}
    for echo, scale in ((1, 1.0), (2, 0.5)):
        phase = rng.uniform(-np.pi, np.pi, size=(6, 6, 6, 2)).astype(np.float32) * scale
        for kind, data in (('mag', np.abs(phase)), ('phase', phase)):
            files[kind].append(str(tmp_path / f'echo-{echo}_{kind}.nii'))
            nb.Nifti1Image(data, np.eye(4)).to_filename(files[kind][-1])

        files['json'].append(str(tmp_path / f'echo-{echo}.json'))
        (tmp_path / f'echo-{echo}.json').write_text(json.dumps({'EchoTime': 0.01 * echo}))

    # Stop before running warpkit itself
    monkeypatch.setattr(CommandLine, '_run_interface', lambda self, runtime: runtime)
    unwrap = WarpkitUnwrap(
        magnitude=files['mag'],
        phase=files['phase'],
        metadata=files['json'],
    )
    with caplog.at_level(logging.WARNING, logger='nipype.interface'):
        unwrap._run_interface(None)

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert files['phase'][1] in warnings[0]
