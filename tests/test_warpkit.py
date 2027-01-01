"""Tests for the warpkit interfaces."""

import json

from fmripost_phase.interfaces.warpkit import ROMEOUnwrap, WarpkitUnwrap


def test_warpkit_unwrap_cmdline(tmp_path):
    """The interface uses warpkit's wk-unwrap-phase options and output names."""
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
    assert '--phase-in-radians' not in cmdline
    assert f'--phase {" ".join(files["phase"])}' in cmdline

    unwrap.inputs.phase_in_radians = True
    assert '--phase-in-radians' in unwrap.cmdline

    outputs = unwrap._list_outputs()
    assert [p.rsplit('/', 1)[-1] for p in outputs['unwrapped']] == [
        'warpkit_unwrapped_echo-01.nii',
        'warpkit_unwrapped_echo-02.nii',
    ]
    assert outputs['masks'].endswith('warpkit_masks.nii')


def test_romeo_unwrap_cmdline(tmp_path):
    """ROMEO unwraps a series over time: its volumes are not unwrapped one by one."""
    files = {}
    for kind in ('magnitude', 'phase'):
        files[kind] = tmp_path / f'{kind}.nii'
        files[kind].touch()

    unwrap = ROMEOUnwrap(
        magnitude=str(files['magnitude']),
        phase=str(files['phase']),
        echo_times=30.0,
        no_scale=True,
    )
    cmdline = unwrap.cmdline
    assert cmdline.startswith('romeo ')
    assert '--echo-times epi 30.0' in cmdline
    assert '--mask nomask' in cmdline
    assert '--no-rescale' in cmdline
    assert '--individual-unwrapping' not in cmdline
