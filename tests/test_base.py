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
"""Tests for fmripost_phase.workflows."""

import json

import nibabel as nb
import numpy as np
import pytest
from fmripost.workflows.runs import estimate_datasink_mem_gb
from nipype.interfaces.base import isdefined

from fmripost_phase import config
from fmripost_phase.utils.docs import mock_config
from fmripost_phase.utils.utils import _get_wf_name
from fmripost_phase.workflows.base import (
    _run_echoes_selected,
    collect_bold_files,
    init_fmripost_phase_wf,
    init_run_wf,
    init_thermal_denoise_wf,
)

RUN_WF = 'sub_01_wf.run_task_rest_part_mag_wf'
ECHO_WF = f'{RUN_WF}.postproc_wf.postproc_task_rest_part_mag_wf'


def _run_wf(bold_file, selected=None):
    """The workflow of the run of ``bold_file``, with its echoes in ``selected``."""
    return init_run_wf(_run_echoes_selected(bold_file, selected))


def _post(run_wf, bold_file):
    """The postprocessing workflow of one echo, in the workflow of its run."""
    return run_wf.get_node(f'postproc_wf.{_get_wf_name(bold_file, "postproc")}')


def _echo_wf(bold_file, selected=None):
    """The postprocessing workflow of one echo, built with the workflow of its run."""
    return _post(_run_wf(bold_file, selected), bold_file)


@pytest.fixture
def phase_config(monkeypatch):
    """The mock configuration, with the settings tests change restored afterwards."""
    with mock_config():
        for name in (
            'force',
            'ignore',
            'err_on_warn',
            'slice_time_ref',
            'regression_method',
            'noise_filter',
            'delta_phase',
            'fqsm',
            'epi_qsm',
            'vein_mask',
            'qsm_one_pass',
            'fd_thresh',
            'respiration',
            'retroicor',
            'unwrap_phase',
            'gift_dimensionality',
            'cifti_output',
            'dummy_scans',
        ):
            monkeypatch.setattr(config.workflow, name, getattr(config.workflow, name))

        yield config


def _reset_layout():
    config.execution.bids_database_dir = None
    config.execution._layout = None
    config.execution.init()


def _bold_file():
    return str(
        config.execution.bids_dir / 'sub-01' / 'func' / 'sub-01_task-rest_part-mag_bold.nii.gz'
    )


def _set_metadata(**metadata):
    """Add metadata to the raw magnitude of the mock run."""
    sidecar = config.execution.bids_dir / 'sub-01' / 'func' / 'sub-01_task-rest_part-mag_bold.json'
    sidecar.write_text(json.dumps({**json.loads(sidecar.read_text()), **metadata}))
    _reset_layout()


def _write_multi_echo_raw(raw_dir, echoes=(1, 2, 3), parts=('mag', 'phase')):
    """Write a raw dataset with one multi-echo run of magnitude and phase data."""
    func_dir = raw_dir / 'sub-01' / 'func'
    func_dir.mkdir(parents=True)
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    img = nb.Nifti1Image(np.zeros((2, 2, 2, 10), dtype=np.int16), np.eye(4))
    for echo in echoes:
        for part in parts:
            stem = f'sub-01_task-rest_echo-{echo}_part-{part}_bold'
            img.to_filename(func_dir / f'{stem}.nii.gz')
            (func_dir / f'{stem}.json').write_text(
                json.dumps({'RepetitionTime': 2.0, 'EchoTime': 0.015 * echo}),
            )

    return func_dir


def _write_fieldmap(deriv_dir, coeffs=True):
    """Add an fMRIPrep fieldmap that was applied to the skeleton's run."""
    import shutil

    func_dir = deriv_dir / 'sub-01' / 'func'
    fmap_dir = deriv_dir / 'sub-01' / 'fmap'
    fmap_dir.mkdir()
    (func_dir / 'sub-01_task-rest_from-boldref_to-auto00000_mode-image_xfm.txt').write_text('')
    mask = func_dir / 'sub-01_task-rest_desc-brain_mask.nii.gz'
    descs = ['preproc', 'magnitude', *(['coeff'] if coeffs else [])]
    for desc in descs:
        shutil.copy(mask, fmap_dir / f'sub-01_fmapid-auto00000_desc-{desc}_fieldmap.nii.gz')


def _resample(run_wf, name):
    """The nipost resampling node of one of the run's resampling workflows."""
    return run_wf.get_node(f'{name}.resample')


def test_init_fmripost_phase_wf(phase_config):
    """Build the whole workflow from raw phase data and fMRIPrep derivatives."""
    workflow = init_fmripost_phase_wf()

    assert workflow.get_node('sub_01_wf') is not None
    text = workflow.get_node('sub_01_wf').visit_desc()
    assert 'Functional data postprocessing' not in text
    assert '### Phase data preparation' in text
    assert 'fmripost-phase.readthedocs.io' in text
    assert workflow.get_node('sub_01_wf.ds_report_summary') is not None

    # The single-echo run's phase is unwrapped in space, then over time, between the
    # resampling to the BOLD reference space and the postprocessing
    for node in (
        'unwrap_wf.unwrap_phase_boldref',
        'unwrap_wf.temporal_unwrap_boldref',
        'to_boldref_wf.to_polar_echo1',
    ):
        assert workflow.get_node(f'{RUN_WF}.{node}') is not None, node

    # mock_config requests the func, T1w and MNI152NLin6Asym:res-2 spaces
    for node in (
        'calc_jolt',
        'ds_confounds',
        'jolt_carpet_wf.resample_parc',
        'ds_jolt_func',
        'ds_jolt_T1w',
        'ds_laplacian_MNI152NLin6Asym_res_2',
    ):
        assert workflow.get_node(f'{ECHO_WF}.{node}') is not None, node

    # The unwrapped phase is used internally, but not written out (--unwrap)
    for node in ('unwrap_phase', 'ds_unwrapped_func', 'ds_unwrapped_T1w'):
        assert workflow.get_node(f'{ECHO_WF}.{node}') is None, node

    # The nested workflows exchange data one way only, so the graph can be flattened
    workflow._create_flat_graph()

    # The derivatives are named after the raw magnitude, as before
    ds_jolt = workflow.get_node(f'{ECHO_WF}.ds_laplacian_MNI152NLin6Asym_res_2')
    assert ds_jolt.inputs.source_file[0].endswith('sub-01_task-rest_part-mag_bold.nii.gz')
    assert ds_jolt.inputs.space == 'MNI152NLin6Asym'
    assert ds_jolt.inputs.res == '2'
    assert ds_jolt.inputs.part == 'phase'


def test_init_echo_postproc_wf_resampling(phase_config):
    """The raw magnitude and phase are resampled with nipost, in one step per space."""
    phase_config.workflow.regression_method = 'odr'
    whole_run_wf = _run_wf(_bold_file())
    boldref_wf = whole_run_wf.get_node('to_boldref_wf')
    run_wf = _post(whole_run_wf, _bold_file())

    # Real and imaginary parts (before the unwrapping), and the magnitude for phase
    # regression, in the BOLD reference space, with the head-motion transforms
    for wf, name in (
        (boldref_wf, 'real_boldref_echo1_wf'),
        (boldref_wf, 'imaginary_boldref_echo1_wf'),
        (run_wf, 'mag_boldref_wf'),
    ):
        resample = _resample(wf, name)
        assert resample.inputs.hmc_xfm.endswith('_desc-hmc_xfm.txt'), name
        assert resample.inputs.target_ref.endswith('_desc-coreg_boldref.nii.gz'), name

    # Native-space derivatives are resampled from the raw grid to each space in one step
    jolt_t1w = _resample(run_wf, 'jolt_T1w_wf')
    assert jolt_t1w.inputs.hmc_xfm.endswith('_desc-hmc_xfm.txt')
    [coreg_xfm] = jolt_t1w.inputs.coreg_xfms
    assert coreg_xfm.endswith('_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt')
    jolt_mni = _resample(run_wf, 'jolt_MNI152NLin6Asym_res_2_wf')
    [anat2std_xfm] = jolt_mni.inputs.anat2target_xfms
    assert anat2std_xfm.endswith('_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5')

    # Derivatives of the BOLD reference space are resampled from there, without head motion
    warp = _resample(run_wf, 'microvascular_MNI152NLin6Asym_res_2_wf')
    coreg_xfm, anat2std_xfm = warp.inputs.transforms
    assert coreg_xfm.endswith('_desc-coreg_xfm.txt')
    assert anat2std_xfm.endswith('_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5')
    assert warp.inputs.inverse == [False, False]
    assert warp.inputs.order == 3
    assert warp.inputs.output_dtype == 'float32'

    # The sidecars list the files each derivative comes from
    sources = run_wf.get_node('ds_jolt_MNI152NLin6Asym_res_2').inputs.meta_dict['Sources']
    assert any('part-phase_bold' in source for source in sources)
    assert not any('part-mag_bold' in source for source in sources)
    assert any('to-MNI152NLin6Asym' in source for source in sources)
    sources = run_wf.get_node('ds_microvascular_func').inputs.meta_dict['Sources']
    assert any('part-mag_bold' in source for source in sources)
    assert not any('coreg_xfm' in source for source in sources)


def test_init_echo_postproc_wf_datasink_memory(phase_config):
    """Each series is written out with an estimate of the memory that reading it needs."""
    run_wf = _echo_wf(_bold_file())
    # The mock series has 10 volumes
    ds_mni = run_wf.get_node('ds_jolt_MNI152NLin6Asym_res_2')
    assert ds_mni.mem_gb == pytest.approx(estimate_datasink_mem_gb((91, 109, 91, 10)))
    # Nipype's default, for nodes without an estimate
    assert ds_mni.mem_gb > 0.2

    for slug in ('func', 'T1w'):
        assert run_wf.get_node(f'ds_jolt_{slug}')._mem_gb is not None, slug


def test_init_echo_postproc_wf_delta_phase_memory(phase_config):
    """The phase-change steps reserve memory for the series on their own grid."""
    from fmripost_phase.interfaces.complex import estimate_complex_mem_gb

    phase_config.workflow.delta_phase = True
    run_wf = _echo_wf(_bold_file())
    raw_shape = nb.load(_bold_file()).shape
    assert run_wf.get_node('delta_phase_boldref').mem_gb == pytest.approx(
        estimate_complex_mem_gb(raw_shape)
    )
    # The mock series has 10 volumes
    mni_gb = estimate_complex_mem_gb((91, 109, 91, 10))
    for name in ('to_polar_MNI152NLin6Asym_res_2', 'delta_phase_MNI152NLin6Asym_res_2'):
        assert run_wf.get_node(name).mem_gb == pytest.approx(mni_gb), name


def test_estimate_complex_mem_gb():
    """The estimate covers the measured peaks, and is not far above them."""
    from fmripost_phase.interfaces.complex import estimate_complex_mem_gb

    # Peaks measured on 243-volume series: CartesianToPolar, then DeltaPhase
    for shape, peaks in (
        ((110, 110, 72, 243), (4.97, 4.16)),
        ((74, 91, 73, 243), (2.90, 2.44)),
        ((91, 109, 91, 243), (5.14, 4.30)),
    ):
        estimate = estimate_complex_mem_gb(shape)
        assert max(peaks) < estimate < 1.3 * max(peaks), shape


def test_init_echo_postproc_wf_delta_phase(phase_config):
    """The phase change is computed in each space from complex data resampled there."""
    phase_config.workflow.delta_phase = True
    phase_config.workflow.dummy_scans = 2
    run_wf = _echo_wf(_bold_file())

    # In the BOLD reference space, from the resampled real and imaginary parts
    delta_boldref = run_wf.get_node('delta_phase_boldref')
    assert delta_boldref.inputs.skip_vols == 2
    assert run_wf.get_node('deltaPhase_carpet_wf') is not None
    assert run_wf.get_node('ds_deltaPhase_func') is not None

    # In other spaces, the real and imaginary parts are resampled from the raw grid, and
    # the wrapped phase change is never interpolated
    for slug in ('T1w', 'MNI152NLin6Asym_res_2'):
        for part in ('real', 'imaginary'):
            resample = _resample(run_wf, f'{part}_{slug}_wf')
            assert resample.inputs.hmc_xfm.endswith('_desc-hmc_xfm.txt'), slug

        assert run_wf.get_node(f'delta_phase_{slug}') is not None, slug
        assert run_wf.get_node(f'deltaPhase_{slug}_wf') is None, slug
        ds_delta = run_wf.get_node(f'ds_deltaPhase_{slug}')
        assert ds_delta.inputs.desc == 'deltaPhase'
        assert ds_delta.inputs.part == 'phase'
        assert ds_delta.inputs.meta_dict['Units'] == 'rad'
        assert 'middle steady-state volume' in ds_delta.inputs.meta_dict['Description']
        sources = ds_delta.inputs.meta_dict['Sources']
        assert any('part-mag_bold' in source for source in sources)
        assert any('part-phase_bold' in source for source in sources)

    # The wrap-fraction map comes from the node that computes the phase change in each
    # space, and has no time axis
    for slug, delta_name in (
        ('func', 'delta_phase_boldref'),
        ('T1w', 'delta_phase_T1w'),
        ('MNI152NLin6Asym_res_2', 'delta_phase_MNI152NLin6Asym_res_2'),
    ):
        ds_wrap = run_wf.get_node(f'ds_deltaPhaseWrap_{slug}')
        assert [node.name for node in run_wf._graph.predecessors(ds_wrap)] == [delta_name]
        assert ds_wrap.inputs.desc == 'deltaPhaseWrap'
        assert ds_wrap.inputs.suffix == 'boldmap'
        assert ds_wrap.inputs.part == 'phase'
        meta = ds_wrap.inputs.meta_dict
        assert 'pi/2' in meta['Description']
        assert 'RepetitionTime' not in meta
        assert any('part-mag_bold' in source for source in meta['Sources'])

    assert run_wf.get_node('deltaPhaseWrap_carpet_wf') is None
    assert 'complex division' in run_wf.__desc__
    assert 'pi/2' in run_wf.__desc__

    phase_config.workflow.delta_phase = False
    run_wf = _echo_wf(_bold_file())
    assert run_wf.get_node('delta_phase_boldref') is None
    assert not [name for name in run_wf.list_node_names() if 'deltaPhase' in name]


def test_init_echo_postproc_wf_qsm(phase_config):
    """fQSM is reconstructed in the native space and resampled; EPI-QSM averages it."""
    phase_config.workflow.fqsm = True
    phase_config.workflow.epi_qsm = True
    phase_config.workflow.fd_thresh = 0.5
    phase_config.workflow.dummy_scans = 2
    _set_metadata(MagneticFieldStrength=3)
    run_wf = _echo_wf(_bold_file())

    qsm_series = run_wf.get_node('qsm_series')
    assert qsm_series.inputs.magnitude == [_bold_file()]
    assert qsm_series.inputs.field_strength == 3.0

    # Outputs of one echo keep the echo entity, so the echoes of a multi-echo run do not
    # overwrite each other's; the susceptibility figures belong to the whole run
    def dismissed(name):
        return list(run_wf.get_node(name).inputs.dismiss_entities)

    assert 'echo' not in dismissed('ds_confounds')
    assert 'echo' not in dismissed('bold_confounds_wf.ds_report_bold_rois')
    assert 'echo' not in dismissed('bold_confounds_wf.ds_report_highcor')
    assert 'echo' not in dismissed('jolt_carpet_wf.ds_report_bold_conf')
    assert 'echo' in dismissed('fQSM_carpet_wf.ds_report_bold_conf')
    assert 'echo' in dismissed('ds_report_epi_qsm')
    assert qsm_series.inputs.two_pass is True
    assert qsm_series.inputs.threads_per_volume == 1
    # fMRIPrep's brain mask, brought onto the raw grid; no fieldmap was applied
    qsm_mask = run_wf.get_node('qsm_mask')
    assert qsm_mask.inputs.mask_file.endswith('_desc-brain_mask.nii.gz')
    assert qsm_mask.inputs.bold_file == _bold_file()
    assert qsm_mask.inputs.erode == 1
    assert not qsm_mask.inputs.fmap_coeffs
    edge = run_wf._graph.get_edge_data(qsm_mask, qsm_series)
    assert ('out_file', 'mask_file') in edge['connect']
    assert qsm_series.inputs.n_threads == qsm_series.n_procs
    assert qsm_series.inputs.slice_encoding_direction == 'k'
    assert qsm_series.inputs.phase[0].endswith('_part-phase_bold.nii.gz')
    assert qsm_series.inputs.hmc_xfm.endswith('_desc-hmc_xfm.txt')

    for slug in ('func', 'T1w', 'MNI152NLin6Asym_res_2'):
        ds_fqsm = run_wf.get_node(f'ds_fQSM_{slug}')
        assert ds_fqsm.inputs.suffix == 'Chimap'
        assert ds_fqsm.inputs.desc == 'fQSM'
        assert set(ds_fqsm.inputs.dismiss_entities) == {'echo', 'part'}
        assert ds_fqsm.inputs.meta_dict['Units'] == 'ppm'
        assert ds_fqsm.inputs.meta_dict['MagneticFieldStrength'] == 3.0
        sources = ds_fqsm.inputs.meta_dict['Sources']
        assert any('part-mag_bold' in source for source in sources)
        assert any('part-phase_bold' in source for source in sources)

        qsm_mean = run_wf.get_node(f'qsm_mean_{slug}')
        assert qsm_mean.inputs.skip_vols == 2
        ds_epi = run_wf.get_node(f'ds_EPIQSM_{slug}')
        assert [node.name for node in run_wf._graph.predecessors(ds_epi)] == [qsm_mean.name]
        # Averaged where the volume masks, resampled alike, contain each voxel
        masks_wf = run_wf.get_node(f'fQSMmasks_{slug}_wf')
        edge = run_wf._graph.get_edge_data(masks_wf, qsm_mean)
        assert ('outputnode.bold', 'mask_file') in edge['connect']
        edge = run_wf._graph.get_edge_data(qsm_series, masks_wf)
        assert ('volume_masks', 'inputnode.bold_minimal') in edge['connect']
        assert ds_epi.inputs.suffix == 'Chimap'
        assert not isinstance(ds_epi.inputs.desc, str)
        # The sidecar comes from the average, with its trimming and outlier scores
        assert 'RepetitionTime' not in qsm_mean.inputs.metadata
        assert 'trimmed mean' in qsm_mean.inputs.metadata['Description']
        edge = run_wf._graph.get_edge_data(qsm_mean, ds_epi)
        assert ('out_meta', 'meta_dict') in edge['connect']
        assert qsm_mean.inputs.fd_thresh == 0.5
        assert qsm_mean.inputs.confounds_file.endswith('_desc-confounds_timeseries.tsv')

    # One EPI-QSM reportlet, of the map in the BOLD reference space
    epi_qsm_plot = run_wf.get_node('epi_qsm_plot')
    assert {node.name for node in run_wf._graph.predecessors(epi_qsm_plot)} == {
        'qsm_mean_func',
        'resample_aseg',
    }
    edge = run_wf._graph.get_edge_data(run_wf.get_node('qsm_mean_func'), epi_qsm_plot)
    assert set(edge['connect']) == {('out_file', 'in_file'), ('out_meta', 'metadata')}
    assert epi_qsm_plot.inputs.fd_thresh == 0.5
    assert epi_qsm_plot.inputs.confounds_file.endswith('_desc-confounds_timeseries.tsv')
    ds_report = run_wf.get_node('ds_report_epi_qsm')
    assert ds_report.inputs.desc == 'EPIQSM'
    assert ds_report.inputs.datatype == 'figures'
    # fMRIPrep's FreeSurfer segmentation, brought back to the BOLD reference space with
    # the inverse of fMRIPrep's coregistration
    resample_aseg = run_wf.get_node('resample_aseg')
    assert resample_aseg.inputs.input_image.endswith('_desc-aseg_dseg.nii.gz')
    assert resample_aseg.inputs.transforms[0].endswith('_desc-coreg_xfm.txt')
    assert resample_aseg.inputs.invert_transform_flags == [True]
    assert resample_aseg.inputs.interpolation == 'MultiLabel'
    edge = run_wf._graph.get_edge_data(resample_aseg, epi_qsm_plot)
    assert ('output_image', 'segmentation') in edge['connect']

    # Resampled from the native space in one step, as an intensity would not be
    assert _resample(run_wf, 'fQSM_T1w_wf').inputs.hmc_xfm.endswith('_desc-hmc_xfm.txt')
    assert run_wf.get_node('fQSM_carpet_wf') is not None
    assert 'kiersnowski2025' in run_wf.__desc__
    assert 'karsa2020' in run_wf.__desc__


def test_init_echo_postproc_wf_epi_qsm_only(phase_config):
    """With --epi-qsm alone, the susceptibility series is computed but not written."""
    phase_config.workflow.epi_qsm = True
    phase_config.workflow.qsm_one_pass = True
    _set_metadata(MagneticFieldStrength=7, SliceEncodingDirection='j-')
    run_wf = _echo_wf(_bold_file())

    qsm_series = run_wf.get_node('qsm_series')
    assert qsm_series.inputs.two_pass is False
    assert qsm_series.inputs.slice_encoding_direction == 'j-'
    assert run_wf.get_node('ds_EPIQSM_T1w') is not None
    assert not [name for name in run_wf.list_node_names() if name.startswith('ds_fQSM')]
    # Only one EPI-QSM reportlet, from the BOLD reference space
    epi_qsm_plot = run_wf.get_node('epi_qsm_plot')
    assert {node.name for node in run_wf._graph.predecessors(epi_qsm_plot)} == {
        'qsm_mean_func',
        'resample_aseg',
    }
    assert run_wf.get_node('fQSM_carpet_wf') is None
    assert 'karsa2020' not in run_wf.__desc__


def test_init_echo_postproc_wf_vein_mask(phase_config):
    """With --vein-mask alone, veins are found in EPI-QSM maps that are not written."""
    phase_config.workflow.vein_mask = True
    phase_config.workflow.fd_thresh = 0.5
    _set_metadata(MagneticFieldStrength=3)
    run_wf = _echo_wf(_bold_file())
    names = run_wf.list_node_names()

    assert not [name for name in names if name.startswith(('ds_fQSM', 'ds_EPIQSM'))]
    asegs = {
        'func': 'resample_aseg',
        'T1w': 'resample_aseg_T1w',
        'MNI152NLin6Asym_res_2': 'resample_aseg_MNI152NLin6Asym_res_2',
    }
    for slug, aseg in asegs.items():
        assert run_wf.get_node(f'qsm_mean_{slug}').inputs.fd_thresh == 0.5
        assert _inputs_from(run_wf, f'find_veins_{slug}') == {
            'in_file': (f'qsm_mean_{slug}', 'out_file'),
            'average_metadata': (f'qsm_mean_{slug}', 'out_meta'),
            'segmentation': (aseg, 'output_image'),
        }
        ds_veins = run_wf.get_node(f'ds_veinmask_{slug}')
        assert _inputs_from(run_wf, ds_veins.name) == {
            'in_file': (f'find_veins_{slug}', 'out_file'),
            'meta_dict': (f'find_veins_{slug}', 'out_meta'),
        }
        assert ds_veins.inputs.desc == 'veinmask'
        assert ds_veins.inputs.suffix == 'mask'
        assert set(ds_veins.inputs.dismiss_entities) == {'echo', 'part'}
        meta = run_wf.get_node(f'find_veins_{slug}').inputs.metadata
        assert meta['Type'] == 'ROI'
        assert 'deep gray matter' in meta['Description']
        assert 'RepetitionTime' not in meta
        assert 'Units' not in meta
        assert any('desc-aseg_dseg' in source for source in meta['Sources'])
        assert any('part-phase_bold' in source for source in meta['Sources'])
        # The volumes left out depend on the confounds, and the segmentation is brought to
        # every space through the coregistration
        assert sum('desc-confounds_timeseries' in source for source in meta['Sources']) == 1
        assert sum('desc-coreg_xfm' in source for source in meta['Sources']) == 1

    plot_inputs = _inputs_from(run_wf, 'epi_qsm_plot')
    assert plot_inputs['vein_mask'] == ('find_veins_func', 'out_file')
    assert 'Veins were found' in run_wf.__desc__


def test_init_echo_postproc_wf_vein_mask_without_aseg(phase_config):
    """Without FreeSurfer's segmentation, the deep gray matter may be in the vein mask."""
    phase_config.workflow.vein_mask = True
    _set_metadata(MagneticFieldStrength=3, SliceEncodingDirection='k')
    deriv_dir = phase_config.execution.derivatives['fmriprep']
    (deriv_dir / 'sub-01' / 'anat' / 'sub-01_desc-aseg_dseg.nii.gz').unlink()
    _reset_layout()
    run_wf = _echo_wf(_bold_file())

    assert set(_inputs_from(run_wf, 'find_veins_func')) == {'in_file', 'average_metadata'}
    meta = run_wf.get_node('find_veins_func').inputs.metadata
    assert 'deep gray matter' not in meta['Description']
    # Neither the confounds nor the coregistration were used
    assert not any('confounds' in source or 'coreg_xfm' in source for source in meta['Sources'])

    phase_config.workflow.err_on_warn = True
    with pytest.raises(RuntimeError, match='may include iron-rich deep gray matter'):
        _echo_wf(_bold_file())


def test_init_echo_postproc_wf_qsm_fieldmap(phase_config):
    """With a fieldmap, fMRIPrep's mask is brought back into the distorted raw space."""
    _write_fieldmap(config.execution.derivatives['fmriprep'])
    phase_config.workflow.ignore = ['fmap-jacobian']
    phase_config.workflow.fqsm = True
    _set_metadata(MagneticFieldStrength=3, SliceEncodingDirection='k')
    run_wf = _echo_wf(_bold_file())

    qsm_mask = run_wf.get_node('qsm_mask')
    assert qsm_mask.inputs.fmap_coeffs[0].endswith('_desc-coeff_fieldmap.nii.gz')
    assert qsm_mask.inputs.run2fmap_xfm.endswith('_to-auto00000_mode-image_xfm.txt')


def test_init_echo_postproc_wf_qsm_slice_direction(phase_config):
    """Without SliceEncodingDirection, 2D V-SHARP assumes the third axis, with a warning."""
    phase_config.workflow.fqsm = True
    phase_config.workflow.err_on_warn = True
    _set_metadata(MagneticFieldStrength=3)
    with pytest.raises(RuntimeError, match='lack SliceEncodingDirection'):
        _echo_wf(_bold_file())


def test_init_echo_postproc_wf_qsm_needs_field_strength(phase_config):
    phase_config.workflow.fqsm = True
    with pytest.raises(ValueError, match='MagneticFieldStrength'):
        _echo_wf(_bold_file())


def test_init_echo_postproc_wf_qsm_multi_echo(phase_config, tmp_path):
    """Only the first echo's workflow reconstructs QSM, from every echo of the run."""
    func_dir = _write_multi_echo_raw(tmp_path / 'raw')
    for sidecar in func_dir.glob('*_part-mag_bold.json'):
        metadata = {**json.loads(sidecar.read_text()), 'MagneticFieldStrength': 3}
        sidecar.write_text(json.dumps(metadata))

    config.execution.bids_dir = tmp_path / 'raw'
    _reset_layout()
    phase_config.workflow.fqsm = True

    run_wf = _echo_wf(str(func_dir / 'sub-01_task-rest_echo-1_part-mag_bold.nii.gz'))
    qsm_series = run_wf.get_node('qsm_series')
    assert qsm_series.inputs.magnitude == [
        str(func_dir / f'sub-01_task-rest_echo-{echo}_part-mag_bold.nii.gz') for echo in (1, 2, 3)
    ]
    assert qsm_series.inputs.echo_times == pytest.approx([0.015, 0.03, 0.045])
    assert qsm_series.inputs.phase == [
        str(func_dir / f'sub-01_task-rest_echo-{echo}_part-phase_bold.nii.gz')
        for echo in (1, 2, 3)
    ]
    assert '3 echoes' in run_wf.__desc__
    # The run is described once, in sections, by the workflow of its first echo
    text = run_wf.visit_desc()
    assert 'Each of the 3 echoes of the run was processed separately' in text
    headings = [line for line in text.splitlines() if line.startswith('#')]
    assert headings == [
        '### Phase data preparation',
        '### Phase-derived maps',
        '### Quantitative susceptibility mapping',
        '### Confounds',
        '### Output spaces',
    ]

    run_wf = _echo_wf(str(func_dir / 'sub-01_task-rest_echo-2_part-mag_bold.nii.gz'))
    assert run_wf.get_node('qsm_series') is None
    assert not [name for name in run_wf.list_node_names() if 'QSM' in name]
    assert not run_wf.visit_desc().strip()

    # With only echoes 2 and 3 selected (by a filter), echo 2 reconstructs QSM, from
    # every echo of the run
    selected = [
        str(func_dir / f'sub-01_task-rest_echo-{echo}_part-mag_bold.nii.gz') for echo in (2, 3)
    ]
    run_wf = _echo_wf(selected[0], selected=selected)
    assert len(run_wf.get_node('qsm_series').inputs.magnitude) == 3
    run_wf = _echo_wf(selected[1], selected=selected)
    assert run_wf.get_node('qsm_series') is None


def test_init_echo_postproc_wf_output_spaces(phase_config):
    """Without output spaces, the derivatives are only used for the reports."""
    from niworkflows.utils.spaces import SpatialReferences

    spaces = SpatialReferences([])
    spaces.checkpoint()
    phase_config.workflow.spaces = spaces
    run_wf = _echo_wf(_bold_file())

    assert run_wf.get_node('jolt_boldref_wf') is not None
    assert run_wf.get_node('jolt_carpet_wf') is not None
    assert not [name for name in run_wf.list_node_names() if name.startswith('ds_jolt')]


def test_collect_bold_files_multi_echo(phase_config, tmp_path):
    """Each echo of a multi-echo run is postprocessed on its own."""
    func_dir = _write_multi_echo_raw(tmp_path / 'raw')
    config.execution.bids_dir = tmp_path / 'raw'
    _reset_layout()

    bold_files = collect_bold_files('01')
    assert bold_files == [
        str(func_dir / f'sub-01_task-rest_echo-{echo}_part-mag_bold.nii.gz') for echo in (1, 2, 3)
    ]

    # A filter on the echo selects one echo of each run
    config.execution.bids_filters = {'echo': 1}
    bold_files = collect_bold_files('01')
    assert bold_files == [str(func_dir / 'sub-01_task-rest_echo-1_part-mag_bold.nii.gz')]


def test_collect_bold_files_requires_derivatives(phase_config, monkeypatch):
    """The raw data are processed, so fMRIPrep's outputs must be given as derivatives."""
    monkeypatch.setattr(config.execution, 'derivatives', {})
    with pytest.raises(ValueError, match='--derivatives'):
        collect_bold_files('01')


def test_init_run_wf_multi_echo_inputs(phase_config, tmp_path):
    """Each echo is loaded from its own raw data, with the run's fMRIPrep derivatives."""
    func_dir = _write_multi_echo_raw(tmp_path / 'raw')
    config.execution.bids_dir = tmp_path / 'raw'
    _reset_layout()

    bold_file = str(func_dir / 'sub-01_task-rest_echo-2_part-mag_bold.nii.gz')
    run_wf = _run_wf(bold_file)

    load_wf = run_wf.get_node('load_wf')
    # The phase of every echo is converted to radians together, with one scale
    assert load_wf.get_node('phase_to_radians').inputs.in_files == [
        str(func_dir / f'sub-01_task-rest_echo-{echo}_part-phase_bold.nii.gz')
        for echo in (1, 2, 3)
    ]
    assert load_wf.get_node('validate_bold_echo2').inputs.in_file == bold_file
    boldref_wf = run_wf.get_node('to_boldref_wf')
    resample = _resample(boldref_wf, 'real_boldref_echo2_wf')
    assert resample.inputs.hmc_xfm.endswith('_desc-hmc_xfm.txt')
    echo_wf = _post(run_wf, bold_file)
    assert echo_wf.name == 'postproc_task_rest_echo_2_part_mag_wf'
    # The postprocessing takes the unwrapped phase from the unwrapping stage
    assert 'phase_unwrapped' in echo_wf.get_node('inputnode').inputs.copyable_trait_names()


def _edges(workflow):
    """The connections of a workflow, by the names of the nodes they join."""
    return {(u.name, v.name): d['connect'] for u, v, d in workflow._graph.edges(data=True)}


def test_init_run_wf_stages(phase_config):
    """The run goes through a chain of stages, which hand lists of echoes to the next."""
    run_wf = init_run_wf([_bold_file()])

    assert run_wf.name == 'run_task_rest_part_mag_wf'
    edges = _edges(run_wf)
    assert set(edges) == {
        ('load_wf', 'thermal_denoise_wf'),
        ('thermal_denoise_wf', 'to_boldref_wf'),
        ('thermal_denoise_wf', 'postproc_wf'),
        ('to_boldref_wf', 'unwrap_wf'),
        ('to_boldref_wf', 'postproc_wf'),
        ('unwrap_wf', 'postproc_wf'),
    }
    assert edges[('unwrap_wf', 'postproc_wf')] == [
        ('outputnode.phase_unwrapped', 'inputnode.phase_unwrapped'),
    ]
    # Each echo's postprocessing takes its own item of each list
    postproc_wf = run_wf.get_node('postproc_wf')
    echo_wf = _post(run_wf, _bold_file())
    split = postproc_wf.get_node('split_phase_unwrapped')
    assert split.inputs.splits == [1]
    assert _edges(postproc_wf)[(split.name, echo_wf.name)] == [
        ('out1', 'inputnode.phase_unwrapped'),
    ]

    # The flat graph is acyclic
    run_wf._create_flat_graph()


def test_init_thermal_denoise_wf():
    """Thermal denoising passes the echoes through, or denoises each one with svht."""
    from types import SimpleNamespace

    echoes = [
        SimpleNamespace(mem_gb={'largemem': 1.0}, bold_file=f'/data/echo-{i_echo}_bold.nii.gz')
        for i_echo in (1, 2)
    ]
    denoise_wf = init_thermal_denoise_wf(echoes)
    assert _edges(denoise_wf)[('inputnode', 'outputnode')] == [
        ('magnitude', 'magnitude'),
        ('phase', 'phase'),
    ]

    denoise_wf = init_thermal_denoise_wf(echoes, method='svht')
    edges = _edges(denoise_wf)
    for i_echo in (1, 2):
        svht_wf = f'svht_echo{i_echo}_wf'
        assert denoise_wf.get_node(svht_wf) is not None
        assert edges[('split_phase', svht_wf)] == [(f'out{i_echo}', 'inputnode.phase')]
        assert edges[(svht_wf, 'merge_magnitude')] == [
            ('outputnode.magnitude', f'in{i_echo}'),
        ]
        # The noise report is named after the echo's own BOLD file
        ds_report = denoise_wf.get_node(f'{svht_wf}.ds_report_noise')
        assert ds_report.inputs.source_file == [f'/data/echo-{i_echo}_bold.nii.gz']
        assert ds_report.inputs.datatype == 'figures'

    denoise_wf._create_flat_graph()


def test_init_run_wf_single_echo(phase_config):
    """One echo is unwrapped in space with ROMEO, then over time, in the BOLD reference."""
    run_wf = init_run_wf([_bold_file()])

    unwrap_wf = run_wf.get_node('unwrap_wf')
    assert unwrap_wf.get_node('unwrap_phase_boldref').interface._cmd == 'romeo'
    temporal = unwrap_wf.get_node('temporal_unwrap_boldref')
    assert temporal.inputs.threshold == 0.98
    assert temporal.inputs.mask_file.endswith('_desc-brain_mask.nii.gz')

    edges = _edges(unwrap_wf)
    assert edges[('select_phase', 'unwrap_phase_boldref')] == [('out', 'phase')]
    assert edges[('unwrap_phase_boldref', temporal.name)] == [('unwrapped', 'in_file')]
    assert edges[(temporal.name, 'listify_unwrapped')] == [('out_file', 'in1')]
    assert unwrap_wf.get_node('metadata_to_jsons') is None


def test_init_run_wf_multi_echo(phase_config, tmp_path):
    """The echoes of a run are wired to warpkit, in the BOLD reference (graph only)."""
    func_dir = _write_multi_echo_raw(tmp_path / 'raw')
    config.execution.bids_dir = tmp_path / 'raw'
    _reset_layout()

    echoes = [
        str(func_dir / f'sub-01_task-rest_echo-{echo}_part-mag_bold.nii.gz') for echo in (1, 2, 3)
    ]
    run_wf = init_run_wf(echoes)

    assert run_wf.name == 'run_task_rest_part_mag_wf'
    unwrap_wf = run_wf.get_node('unwrap_wf')
    unwrap = unwrap_wf.get_node('unwrap_phase_boldref')
    assert unwrap.interface._cmd == 'wk-unwrap-phase'
    assert unwrap_wf.get_node('temporal_unwrap_boldref') is None
    metadata = unwrap_wf.get_node('metadata_to_jsons').inputs.in_dicts
    assert [meta['EchoTime'] for meta in metadata] == pytest.approx([0.015, 0.03, 0.045])
    edges = _edges(unwrap_wf)
    assert set(edges[('inputnode', 'unwrap_phase_boldref')]) == {
        ('phase_boldref', 'phase'),
        ('magnitude_boldref', 'magnitude'),
    }
    # The changes of warpkit's phase offset are added back to every echo
    static_offset = unwrap_wf.get_node('static_offset_boldref')
    assert static_offset.inputs.echo_times == pytest.approx([0.015, 0.03, 0.045])
    assert edges[('inputnode', static_offset.name)] == [('phase_boldref', 'phase')]
    assert set(edges[('unwrap_phase_boldref', static_offset.name)]) == {
        ('unwrapped', 'unwrapped'),
        ('masks', 'mask_file'),
    }
    over_time = unwrap_wf.get_node('unwrap_time_boldref')
    assert over_time.inputs.echo_times == pytest.approx([0.015, 0.03, 0.045])
    assert edges[(static_offset.name, over_time.name)] == [('out_files', 'phase')]
    assert edges[('inputnode', over_time.name)] == [('magnitude_boldref', 'magnitude')]
    assert edges[('unwrap_phase_boldref', over_time.name)] == [('masks', 'mask_file')]
    assert edges[(over_time.name, 'outputnode')] == [('out_files', 'phase_unwrapped')]
    assert (static_offset.name, 'outputnode') not in edges
    assert ('unwrap_phase_boldref', 'outputnode') not in edges

    # Each stage keeps the echoes in order
    boldref_edges = _edges(run_wf.get_node('to_boldref_wf'))
    postproc_wf = run_wf.get_node('postproc_wf')
    postproc_edges = _edges(postproc_wf)
    for echo, bold_file in zip((1, 2, 3), echoes, strict=True):
        assert boldref_edges[(f'to_polar_echo{echo}', 'merge_phase_boldref')] == [
            ('phase', f'in{echo}'),
        ]
        echo_wf = _post(run_wf, bold_file)
        assert echo_wf.name == f'postproc_task_rest_echo_{echo}_part_mag_wf'
        assert postproc_edges[('split_phase_unwrapped', echo_wf.name)] == [
            (f'out{echo}', 'inputnode.phase_unwrapped'),
        ]

    # Only the first echo describes the run, which unwrapped every echo jointly
    text = run_wf.visit_desc()
    for phrase in ('Each of the 3 echoes', 'except for the phase unwrapping', 'warpkit', 'medic'):
        assert phrase in text, phrase

    # The stages exchange data one way only
    run_wf._create_flat_graph()


def test_init_run_wf_multi_echo_needs_echo_times(phase_config, tmp_path):
    """Joint unwrapping needs every echo's echo time."""
    func_dir = _write_multi_echo_raw(tmp_path / 'raw', echoes=(1, 2))
    sidecar = func_dir / 'sub-01_task-rest_echo-2_part-mag_bold.json'
    sidecar.write_text(json.dumps({'RepetitionTime': 2.0}))
    config.execution.bids_dir = tmp_path / 'raw'
    _reset_layout()

    echoes = [
        str(func_dir / f'sub-01_task-rest_echo-{echo}_part-mag_bold.nii.gz') for echo in (1, 2)
    ]
    with pytest.raises(ValueError, match='EchoTime'):
        init_run_wf(echoes)


def test_init_single_subject_wf_multi_echo(phase_config, tmp_path):
    """The echoes of a run are postprocessed in one workflow of the run."""
    from fmripost_phase.workflows.base import init_single_subject_wf

    _write_multi_echo_raw(tmp_path / 'raw')
    config.execution.bids_dir = tmp_path / 'raw'
    _reset_layout()

    workflow = init_single_subject_wf('01')
    run_wfs = [name for name in workflow.list_node_names() if name.startswith('run_')]
    assert {name.split('.')[0] for name in run_wfs} == {'run_task_rest_part_mag_wf'}
    run_wf = workflow.get_node('run_task_rest_part_mag_wf')
    for echo in (1, 2, 3):
        name = f'postproc_wf.postproc_task_rest_echo_{echo}_part_mag_wf'
        assert run_wf.get_node(name) is not None


def test_init_echo_postproc_wf_requires_phase(phase_config, tmp_path):
    """A run without phase data cannot be postprocessed."""
    func_dir = _write_multi_echo_raw(tmp_path / 'raw', echoes=(1,), parts=('mag',))
    config.execution.bids_dir = tmp_path / 'raw'
    _reset_layout()

    with pytest.raises(ValueError, match='No phase data found'):
        _echo_wf(str(func_dir / 'sub-01_task-rest_echo-1_part-mag_bold.nii.gz'))


def test_init_echo_postproc_wf_missing_derivatives(phase_config):
    """Every derivative the resampling needs must be in fMRIPrep's outputs."""
    deriv_dir = config.execution.derivatives['fmriprep']
    (deriv_dir / 'sub-01' / 'func' / 'sub-01_task-rest_desc-coreg_boldref.nii.gz').unlink()
    with pytest.raises(ValueError, match='coregistration BOLD reference'):
        _echo_wf(_bold_file())


@pytest.mark.parametrize(
    ('force', 'ignore', 'jacobian'),
    [
        (['fmap-jacobian'], [], True),
        ([], ['fmap-jacobian'], False),
    ],
)
def test_init_echo_postproc_wf_fieldmap(phase_config, force, ignore, jacobian):
    """fMRIPrep's fieldmap corrects distortions in every space, as in fMRIPrep.

    Only the real and imaginary parts and the magnitude are modulated by the Jacobian;
    the phase-derived maps are not intensities.
    """
    _write_fieldmap(config.execution.derivatives['fmriprep'])
    phase_config.workflow.force = force
    phase_config.workflow.ignore = ignore
    phase_config.workflow.regression_method = 'odr'
    whole_run_wf = _run_wf(_bold_file())
    boldref_wf = whole_run_wf.get_node('to_boldref_wf')
    run_wf = _post(whole_run_wf, _bold_file())

    for wf, name in (
        (boldref_wf, 'real_boldref_echo1_wf'),
        (boldref_wf, 'imaginary_boldref_echo1_wf'),
        (run_wf, 'mag_boldref_wf'),
    ):
        resample = _resample(wf, name)
        assert resample.inputs.fmap_coeffs[0].endswith('_desc-coeff_fieldmap.nii.gz'), name
        assert resample.inputs.run2fmap_xfm.endswith('_to-auto00000_mode-image_xfm.txt'), name
        assert resample.inputs.jacobian is jacobian, name

    for name in ('jolt_boldref_wf', 'jolt_T1w_wf', 'jolt_MNI152NLin6Asym_res_2_wf'):
        resample = _resample(run_wf, name)
        assert resample.inputs.fmap_coeffs, name
        assert resample.inputs.jacobian is False, name

    # From the BOLD reference space, distortions have already been corrected
    warp = _resample(run_wf, 'microvascular_T1w_wf')
    assert not any('auto00000' in xfm for xfm in warp.inputs.transforms)

    assert 'fieldmap auto00000' in run_wf.__desc__
    assert ('Jacobian modulation' in run_wf.__desc__) is jacobian


def test_init_echo_postproc_wf_dynamic_fieldmap(phase_config):
    """A dynamic fieldmap (MEDIC), cited by the BOLD reference, corrects every space."""
    deriv_dir = config.execution.derivatives['fmriprep']
    _write_fieldmap(deriv_dir, coeffs=False)
    func_dir = deriv_dir / 'sub-01' / 'func'
    (func_dir / 'sub-01_task-rest_from-boldref_to-auto00000_mode-image_xfm.txt').unlink()
    name = 'sub-01_fmapid-auto00000_desc-preproc_fieldmap.nii.gz'
    (boldref,) = func_dir.glob('*_desc-coreg_boldref.nii.gz')
    boldref.with_name(boldref.name.replace('.nii.gz', '.json')).write_text(
        json.dumps({'Sources': [f'bids:anat:sub-01/fmap/{name}']}),
    )
    phase_config.workflow.ignore = ['fmap-jacobian']
    whole_run_wf = _run_wf(_bold_file())
    run_wf = _post(whole_run_wf, _bold_file())
    for wf, node in (
        (whole_run_wf.get_node('to_boldref_wf'), 'real_boldref_echo1_wf'),
        (run_wf, 'jolt_MNI152NLin6Asym_res_2_wf'),
    ):
        assert _resample(wf, node).inputs.dynamic_fmap.endswith(name), node

    phase_config.workflow.fqsm = True
    _set_metadata(MagneticFieldStrength=3, SliceEncodingDirection='k')
    with pytest.raises(ValueError, match='not supported.*dynamic fieldmap auto00000'):
        _echo_wf(_bold_file())


def test_init_echo_postproc_wf_fieldmap_jacobian_unknown(phase_config):
    """Without fMRIPrep's records or raw fieldmaps, the Jacobian must be set by the user."""
    _write_fieldmap(config.execution.derivatives['fmriprep'])
    with pytest.raises(ValueError, match='fmap-jacobian'):
        _echo_wf(_bold_file())


def test_init_echo_postproc_wf_fieldmap_missing(phase_config):
    """A fieldmap that fMRIPrep applied must be found, or distortions would be left in."""
    _write_fieldmap(config.execution.derivatives['fmriprep'], coeffs=False)
    phase_config.workflow.ignore = ['fmap-jacobian']
    with pytest.raises(ValueError, match='coefficients of fieldmap auto00000'):
        _echo_wf(_bold_file())


def _tshift(run_wf):
    node = run_wf.get_node('mag_stc_wf.slice_timing_correction')
    return None if node is None else node.inputs


def test_init_echo_postproc_wf_slice_timing_defaults(phase_config):
    """Without fMRIPrep's records, its defaults apply: correct to --slice-time-ref."""
    _set_metadata(SliceTiming=[0.0, 1.0])
    tshift = _tshift(_echo_wf(_bold_file()))
    assert tshift.tzero == 0.5
    assert tshift.slice_timing == [0.0, 1.0]
    # fMRIPrep's confounds mark no non-steady-state volumes
    assert tshift.ignore == 0

    phase_config.workflow.slice_time_ref = 0.0
    assert _tshift(_echo_wf(_bold_file())).tzero == 0.0


def test_init_echo_postproc_wf_slice_timing_records(phase_config):
    """fMRIPrep's records of its slice-timing correction win over --slice-time-ref."""
    _set_metadata(SliceTiming=[0.0, 1.0])
    func_dir = config.execution.derivatives['fmriprep'] / 'sub-01' / 'func'
    sidecar = func_dir / 'sub-01_task-rest_space-T1w_desc-preproc_bold.json'
    sidecar.write_text(json.dumps({'SliceTimingCorrected': True, 'StartTime': 0.25}))
    phase_config.workflow.slice_time_ref = 0.0
    run_wf = _echo_wf(_bold_file())
    assert _tshift(run_wf).tzero == 0.25
    assert '0.25s' in run_wf.__desc__

    # fMRIPrep did not correct the run
    sidecar.write_text(json.dumps({'SliceTimingCorrected': False}))
    assert _tshift(_echo_wf(_bold_file())) is None

    # Unless forced
    phase_config.workflow.force = ['slicetiming']
    assert _tshift(_echo_wf(_bold_file())).tzero == 0.0


def test_init_echo_postproc_wf_ignore_slicetiming(phase_config):
    _set_metadata(SliceTiming=[0.0, 1.0])
    phase_config.workflow.ignore = ['slicetiming']
    assert _tshift(_echo_wf(_bold_file())) is None


@pytest.mark.parametrize(
    ('setting', 'value', 'match'),
    [
        ('retroicor', True, 'RETROICOR'),
        ('unwrap_phase', True, '--unwrap'),
        ('gift_dimensionality', 5, 'GIFT'),
    ],
)
def test_init_echo_postproc_wf_not_implemented(phase_config, setting, value, match):
    setattr(phase_config.workflow, setting, value)
    with pytest.raises(NotImplementedError, match=match):
        _echo_wf(_bold_file())


def test_init_echo_postproc_wf_gift_unset(phase_config):
    """A configuration loaded without the command line leaves GIFT unset (None)."""
    phase_config.workflow.gift_dimensionality = None
    assert _echo_wf(_bold_file()) is not None


def test_init_echo_postproc_wf_respiration_warning(phase_config):
    """--respiration without multiband slice timing is a warning, or an error if requested."""
    phase_config.workflow.respiration = True
    run_wf = _echo_wf(_bold_file())
    assert run_wf.get_node('bold_confounds_wf.phase_resp') is None

    phase_config.workflow.err_on_warn = True
    with pytest.raises(RuntimeError, match='--respiration was requested'):
        _echo_wf(_bold_file())


def test_init_echo_postproc_wf_no_carpet_transform(phase_config):
    """Without fMRIPrep's MNI152NLin2009cAsym transform, there are no carpet plots."""
    anat_dir = config.execution.derivatives['fmriprep'] / 'sub-01' / 'anat'
    (anat_dir / 'sub-01_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5').unlink()
    run_wf = _echo_wf(_bold_file())
    assert run_wf.get_node('jolt_carpet_wf') is None
    assert run_wf.get_node('ds_jolt_func') is not None

    phase_config.workflow.err_on_warn = True
    with pytest.raises(RuntimeError, match='No carpet plots'):
        _echo_wf(_bold_file())


def test_init_echo_postproc_wf_epi_qsm_without_aseg(phase_config):
    """Without FreeSurfer's segmentation from fMRIPrep, the reportlet has no outlines."""
    phase_config.workflow.epi_qsm = True
    _set_metadata(MagneticFieldStrength=3)
    deriv_dir = phase_config.execution.derivatives['fmriprep']
    (deriv_dir / 'sub-01' / 'anat' / 'sub-01_desc-aseg_dseg.nii.gz').unlink()
    _reset_layout()
    run_wf = _echo_wf(_bold_file())

    assert run_wf.get_node('epi_qsm_plot') is not None
    assert run_wf.get_node('resample_aseg') is None


@pytest.fixture
def surface_plans(monkeypatch, tmp_path):
    """Plan fsnative and CIFTI (fsLR, 91k) output spaces, with fake surface workflows.

    The mock dataset has no surfaces, so ``plan_run`` adds the surface plans to the plan
    of the mock run, and the surface and CIFTI workflows are stand-ins that record their
    arguments. ``internal_anat`` makes the anatomical reference internal.
    """
    from dataclasses import replace

    from fmripost.utils import planning
    from fmripost.utils.planning import RunPlan, SpacePlan
    from fmripost.workflows import surfaces
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe

    calls = {'surface': [], 'cifti': [], 'internal_anat': False}
    plan_run = planning.plan_run
    # The planner only generates surfaces with the subject's own
    midthickness = {}
    for hemi in 'LR':
        midthickness[hemi] = str(tmp_path / f'hemi-{hemi}_midthickness.surf.gii')
        coordinates = nb.gifti.GiftiDataArray(np.zeros((12, 3), dtype='float32'))
        nb.GiftiImage(darrays=[coordinates]).to_filename(midthickness[hemi])

    def _plan_run(*args, **kwargs):
        args[0].surfaces['midthickness'] = midthickness
        run_plan = plan_run(*args, **kwargs)
        spaces = list(run_plan.spaces)
        [anat] = [space_plan for space_plan in spaces if space_plan.kind == 'anat']
        [mni] = [space_plan for space_plan in spaces if space_plan.kind == 'template']
        if calls['internal_anat']:
            spaces[spaces.index(anat)] = replace(anat, internal=True)

        fsnative = SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=(anat.key,))
        fslr = SpacePlan(
            'fsLR',
            {'den': '32k'},
            'generate',
            'surface',
            internal=True,
            depends_on=(anat.key,),
        )
        cifti = SpacePlan(
            'fsLR',
            {'den': '91k'},
            'generate',
            'cifti',
            depends_on=(fslr.key, mni.key),
        )
        return RunPlan(
            spaces=(*spaces, fsnative, fslr, cifti),
            processing_key=run_plan.processing_key,
        )

    def _fake_wf(kind, fields):
        def _init(**kwargs):
            calls[kind].append(kwargs)
            workflow = pe.Workflow(name=kwargs['name'])
            inputnode = pe.Node(
                niu.IdentityInterface(fields=['bold_anat', 'bold_std']),
                name='inputnode',
            )
            outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')
            workflow.connect([(inputnode, outputnode, [('bold_anat', fields[0])])])
            return workflow

        return _init

    monkeypatch.setattr(planning, 'plan_run', _plan_run)
    monkeypatch.setattr(surfaces, 'init_bold_surface_wf', _fake_wf('surface', ['bold_gifti']))
    monkeypatch.setattr(
        surfaces,
        'init_bold_cifti_wf',
        _fake_wf('cifti', ['bold_cifti', 'cifti_metadata']),
    )
    return calls


def _inputs_from(run_wf, node_name):
    """The (node, field) pairs connected to a node or nested workflow of the run's workflow.

    The inputs of a nested workflow are named after its inner node (``inputnode.x``).
    """
    [node] = [node for node in run_wf._graph.nodes if node.name == node_name]
    return {
        dest: (src_node.name, src)
        for src_node in run_wf._graph.predecessors(node)
        for src, dest in run_wf._graph.get_edge_data(src_node, node)['connect']
    }


def test_init_echo_postproc_wf_surfaces(phase_config, surface_plans):
    """Series and maps are sampled on surfaces and in CIFTI, but not the phase change."""
    run_wf = _echo_wf(_bold_file())
    names = run_wf.list_node_names()

    # Series on fsnative, from the series in the anatomical reference
    ds_jolt = run_wf.get_node('ds_jolt_fsnative')
    assert ds_jolt.inputs.hemi == ['L', 'R']
    assert ds_jolt.mem_gb == pytest.approx(estimate_datasink_mem_gb((12, 10)))
    assert ds_jolt.inputs.space == 'fsnative'
    assert ds_jolt.inputs.part == 'phase'
    assert ds_jolt.inputs.desc == 'jolt'
    assert _inputs_from(run_wf, 'jolt_fsnative_wf') == {
        'inputnode.bold_anat': ('jolt_T1w_wf', 'outputnode.bold'),
    }
    assert _inputs_from(run_wf, 'ds_jolt_fsnative')['in_file'] == (
        'jolt_fsnative_wf',
        'outputnode.bold_gifti',
    )

    # Series in CIFTI, from the anatomical reference and CIFTI's template
    ds_cifti = run_wf.get_node('ds_jolt_fsLR_den_91k')
    assert ds_cifti.inputs.density == '91k'
    assert _inputs_from(run_wf, 'jolt_fsLR_den_91k_wf') == {
        'inputnode.bold_anat': ('jolt_T1w_wf', 'outputnode.bold'),
        'inputnode.bold_std': ('jolt_MNI152NLin6Asym_res_2_wf', 'outputnode.bold'),
    }
    assert _inputs_from(run_wf, 'ds_jolt_fsLR_den_91k')['meta_dict'] == (
        'jolt_fsLR_den_91k_meta',
        'meta_dict',
    )
    series = {call['name']: call for call in surface_plans['cifti']}
    assert series['jolt_fsLR_den_91k_wf']['repetition_time'] == 2.0

    # The phase change wraps, so it is not sampled; the fraction near wrapping is a map
    assert not [name for name in names if name.startswith('ds_deltaPhase_fs')]
    assert _inputs_from(run_wf, 'ds_deltaPhaseWrap_fsnative')['in_file'] == (
        'deltaPhaseWrap_fsnative_shape_gifti',
        'out_files',
    )
    assert _inputs_from(run_wf, 'deltaPhaseWrap_fsnative_wf') == {
        'inputnode.bold_anat': ('delta_phase_T1w', 'wrap_fraction'),
    }
    assert series['deltaPhaseWrap_fsLR_den_91k_wf']['repetition_time'] is None
    assert run_wf.get_node('ds_deltaPhaseWrap_fsLR_den_91k').inputs.suffix == 'boldmap'

    # The internal fsLR surfaces are only used for CIFTI
    assert not [name for name in names if 'fsLR_den_32k' in name]
    assert 'Connectome Workbench' in run_wf.__postdesc__


def test_init_echo_postproc_wf_surfaces_internal_anat(phase_config, surface_plans):
    """An internal anatomical reference is computed for the surfaces, but not written."""
    surface_plans['internal_anat'] = True
    phase_config.workflow.epi_qsm = True
    _set_metadata(MagneticFieldStrength=3)
    run_wf = _echo_wf(_bold_file())
    names = run_wf.list_node_names()

    assert run_wf.get_node('jolt_T1w_wf') is not None
    assert not [name for name in names if name.startswith('ds_') and name.endswith('_T1w')]
    assert run_wf.get_node('ds_jolt_fsnative') is not None

    # EPI-QSM in the anatomical reference, sampled on the surfaces as a map
    assert _inputs_from(run_wf, 'EPIQSM_fsnative_wf') == {
        'inputnode.bold_anat': ('qsm_mean_T1w', 'out_file'),
    }
    ds_epi_qsm = run_wf.get_node('ds_EPIQSM_fsnative')
    assert ds_epi_qsm.inputs.suffix == 'Chimap'
    assert run_wf.get_node('ds_EPIQSM_fsLR_den_91k') is not None
    # The EPI-QSM reportlet stays in a volume output space
    assert run_wf.get_node('epi_qsm_plot') is not None


def test_init_echo_postproc_wf_vein_mask_surfaces(phase_config, surface_plans, monkeypatch):
    """The vein mask is only written in volumes, and nothing is computed for surfaces."""
    from dataclasses import replace

    from fmripost_phase.workflows import base

    surface_plans['internal_anat'] = True
    phase_config.workflow.vein_mask = True
    _set_metadata(MagneticFieldStrength=3)
    names = _echo_wf(_bold_file()).list_node_names()
    assert 'ds_veinmask_func' in names
    assert not [name for name in names if name.startswith(('ds_veinmask_fs', 'EPIQSM_'))]
    # The anatomical reference is internal
    assert not {'fQSM_T1w_wf', 'qsm_mean_T1w', 'find_veins_T1w'} & {
        name.split('.')[0] for name in names
    }

    # Without a volume output space, the maps are not reconstructed at all
    volume_plans = base._volume_plans
    monkeypatch.setattr(
        base,
        '_volume_plans',
        lambda plan: [replace(space, internal=True) for space in volume_plans(plan)],
    )
    names = _echo_wf(_bold_file()).list_node_names()
    assert 'qsm_series' not in names


def test_cifti_sidecar(tmp_path):
    """The CIFTI metadata are added to the sidecar's."""
    from fmripost_phase.workflows.base import _cifti_sidecar

    metadata_file = tmp_path / 'cifti.json'
    metadata_file.write_text(json.dumps({'Density': '91k', 'Units': 'none'}))
    meta = _cifti_sidecar(str(metadata_file), {'Units': 'rad', 'Sources': ['a']})
    assert meta == {'Density': '91k', 'Units': 'rad', 'Sources': ['a']}


def test_aseg_transforms():
    """fMRIPrep's transforms for its segmentation, in each kind of output space."""
    from types import SimpleNamespace

    from fmripost.utils.planning import SpacePlan

    from fmripost_phase.workflows.base import _aseg_transforms

    run_inputs = SimpleNamespace(anat={'aseg': 'aseg.nii.gz'}, coreg_chain=('a.txt', 'b.txt'))
    func = SpacePlan('func', {}, 'generate', 'func')
    anat = SpacePlan('T1w', {}, 'generate', 'anat')
    template = SpacePlan('MNI152NLin6Asym', {}, 'generate', 'template', anat2std='to-MNI.h5')
    # A chain of two transforms, the first inverted
    chained = SpacePlan(
        'MNIPediatricAsym',
        {'cohort': '1'},
        'generate',
        'template',
        anat2target=('from-MNIPediatricAsym_to-T1w.h5', 'to-MNI.h5'),
        anat2target_inverse=(True, False),
    )
    no_chain = SpacePlan('MNI152NLin6Asym', {}, 'generate', 'template')
    assert _aseg_transforms(func, run_inputs) == (['a.txt', 'b.txt'], [True, True])
    assert _aseg_transforms(anat, run_inputs) == (['identity'], [False])
    assert _aseg_transforms(template, run_inputs) == (['to-MNI.h5'], [False])
    assert _aseg_transforms(chained, run_inputs) == (
        ['from-MNIPediatricAsym_to-T1w.h5', 'to-MNI.h5'],
        [True, False],
    )
    assert _aseg_transforms(no_chain, run_inputs) is None
    assert _aseg_transforms(func, SimpleNamespace(anat={}, coreg_chain=('a.txt',))) is None
    assert _aseg_transforms(func, SimpleNamespace(anat={'aseg': 'x'}, coreg_chain=None)) is None


@pytest.mark.parametrize(
    ('method', 'used', 'other'),
    [
        ('ols', 'ordinary least squares', 'orthogonal distance regression'),
        ('odr', 'orthogonal distance regression', 'ordinary least squares'),
    ],
)
def test_regression_method_described(phase_config, method, used, other):
    """The methods text and the sidecar name the regression that was run."""
    phase_config.workflow.regression_method = method
    run_wf = _post(_run_wf(_bold_file()), _bold_file())
    assert run_wf.get_node('fit_phase') or any(
        name.endswith('.fit_phase') for name in run_wf.list_node_names()
    )
    sidecar = run_wf.get_node('ds_microvascular_func').inputs.meta_dict['Description']
    for text in (run_wf.__desc__, sidecar):
        assert used in text
        assert other not in text


@pytest.mark.parametrize(
    ('method', 'noise_filter'),
    [('ols', None), ('odr', None), ('odr', 0.2)],
)
def test_init_phase_regression_wf(phase_config, method, noise_filter):
    """The unwrapped phase is fitted without a round trip that would wrap it."""
    from fmripost_phase.workflows.regression import init_phase_regression_wf

    phase_config.workflow.regression_method = method
    phase_config.workflow.noise_filter = noise_filter
    wf = init_phase_regression_wf(
        '/data/sub-01_task-rest_part-mag_bold.nii.gz',
        {'RepetitionTime': 2.0},
        skip_vols=3,
    )
    edges = _edges(wf)
    assert ('phase', 'phase') in edges[('inputnode', 'fit_phase')]
    # The denoised series is the residual, not the fit
    assert set(edges[('fit_phase', 'outputnode')]) == {
        ('denoised', 'denoised_magnitude'),
        ('noise', 'phase'),
    }
    fit = wf.get_node('fit_phase')
    assert fit.inputs.method == method
    assert fit.inputs.skip_vols == 3
    assert isdefined(fit.inputs.noise_filter) is (noise_filter is not None)


def test_run_echoes_selected_echo_order(tmp_path):
    """The echoes of a run are in echo order, not name order, for joint unwrapping."""
    for echo in range(1, 11):
        (tmp_path / f'sub-01_task-rest_echo-{echo}_part-mag_bold.nii.gz').touch()

    bold_file = str(tmp_path / 'sub-01_task-rest_echo-10_part-mag_bold.nii.gz')
    echoes = _run_echoes_selected(bold_file)
    assert echoes == [
        str(tmp_path / f'sub-01_task-rest_echo-{echo}_part-mag_bold.nii.gz')
        for echo in range(1, 11)
    ]
    # A selection keeps that order
    assert _run_echoes_selected(bold_file, [bold_file, echoes[1]]) == [echoes[1], bold_file]


@pytest.mark.parametrize('ignore', [[], ['goodvoxels']])
def test_ignore_goodvoxels(phase_config, monkeypatch, ignore):
    """--ignore goodvoxels reaches the plan of the output spaces."""
    from fmripost.utils import planning

    plan_run = planning.plan_run
    ignored = []

    def _plan_run(*args, **kwargs):
        ignored.append(kwargs.get('ignore_goodvoxels', False))
        return plan_run(*args, **kwargs)

    monkeypatch.setattr(planning, 'plan_run', _plan_run)
    monkeypatch.setattr(config.workflow, 'ignore', ignore)
    _run_wf(_bold_file())
    assert ignored == [bool(ignore)]


def test_init_run_wf_echo_idx(phase_config, tmp_path, monkeypatch):
    """With --echo-idx, only that echo is processed, and it names every output."""
    func_dir = _write_multi_echo_raw(tmp_path / 'raw')
    for sidecar in func_dir.glob('*.json'):
        metadata = {**json.loads(sidecar.read_text()), 'MagneticFieldStrength': 3}
        sidecar.write_text(json.dumps(metadata))

    phase_config.execution.bids_dir = tmp_path / 'raw'
    _reset_layout()
    monkeypatch.setattr(phase_config.execution, 'echo_idx', 2)
    phase_config.workflow.fqsm = True
    phase_config.workflow.epi_qsm = True
    phase_config.workflow.dummy_scans = 2

    magnitude = str(func_dir / 'sub-01_task-rest_echo-2_part-mag_bold.nii.gz')
    assert collect_bold_files('01') == [magnitude]
    run_wf = _echo_wf(magnitude, [magnitude])
    qsm_series = run_wf.get_node('qsm_series')
    assert qsm_series.inputs.magnitude == [magnitude]
    assert qsm_series.inputs.echo_times == [0.03]
    sinks = [name for name in run_wf.list_node_names() if name.split('.')[-1].startswith('ds_')]
    assert 'ds_report_epi_qsm' in sinks
    for name in sinks:
        sink = run_wf.get_node(name)
        assert '_echo-2_' in str(sink.inputs.source_file)
        assert 'echo' not in (sink.inputs.dismiss_entities or ())


@pytest.mark.parametrize(
    ('session_label', 'echo_idx', 'expected'),
    [
        (['pre', 'post'], 2, 'session pre, post, task <all> and echo 2'),
        (['pre'], None, 'session pre, task <all> and echo <all>'),
        (None, 2, 'session <all>, task <all> and echo 2'),
    ],
)
def test_no_bold_images(phase_config, monkeypatch, session_label, echo_idx, expected):
    """The error lists the sessions, task and echo that selected no BOLD series."""
    from fmripost_phase.workflows.base import init_single_subject_wf

    # The mock dataset has one run, without sessions or echoes
    monkeypatch.setattr(phase_config.execution, 'session_label', session_label)
    monkeypatch.setattr(phase_config.execution, 'echo_idx', echo_idx)
    with pytest.raises(RuntimeError, match=f'No BOLD images found.*{expected}'):
        init_single_subject_wf('01')
