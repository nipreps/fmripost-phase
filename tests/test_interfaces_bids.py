"""Tests for fmripost_phase.interfaces.bids."""

from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
from fmripost.utils.planning import SpacePlan

from fmripost_phase.interfaces.bids import DerivativesDataSink

SOURCE = 'sub-01/func/sub-01_task-rest_echo-1_part-mag_bold.nii.gz'
RUN = 'sub-01/func/sub-01_task-rest_echo-1'


def _sink(tmp_path, in_file, plan, **inputs):
    datasink = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        source_file=str(tmp_path / SOURCE),
        in_file=in_file,
        **plan.entities,
        **inputs,
    )
    out_file = datasink.run().outputs.out_file
    if isinstance(out_file, str):
        out_file = [out_file]

    return [str(Path(path).relative_to(tmp_path / 'out')) for path in out_file]


def test_volume_cohort(tmp_path):
    """A template with a cohort names the volume, as fMRIPrep names it."""
    in_file = tmp_path / 'jolt.nii.gz'
    nb.Nifti1Image(np.zeros((2, 2, 2, 2), dtype='float32'), np.eye(4)).to_filename(in_file)
    plan = SpacePlan('MNIPediatricAsym', {'cohort': '1', 'res': '2'}, 'generate', 'template')
    out_files = _sink(tmp_path, str(in_file), plan, desc='jolt', part='phase', suffix='bold')
    assert out_files == [
        f'{RUN}_part-phase_space-MNIPediatricAsym_cohort-1_res-2_desc-jolt_bold.nii.gz'
    ]


def test_surface_series(tmp_path):
    """A series on a surface is a pair of functional GIFTI files."""
    in_files = []
    for hemi in 'LR':
        darray = nb.gifti.GiftiDataArray(np.zeros(4, dtype='float32'))
        path = tmp_path / f'jolt_hemi-{hemi}.func.gii'
        nb.save(nb.GiftiImage(darrays=[darray]), path)
        in_files.append(str(path))

    plan = SpacePlan('fsnative', {}, 'generate', 'surface')
    out_files = _sink(
        tmp_path,
        in_files,
        plan,
        hemi=['L', 'R'],
        desc='jolt',
        part='phase',
        suffix='bold',
    )
    assert out_files == [
        f'{RUN}_part-phase_hemi-{hemi}_space-fsnative_desc-jolt_bold.func.gii' for hemi in 'LR'
    ]


def test_cifti_map(tmp_path):
    """EPI-QSM in CIFTI is a dense scalar file of the run, named by its density."""
    brain_models = nb.cifti2.BrainModelAxis.from_mask(np.ones(4, dtype=bool), 'CORTEX_LEFT')
    header = nb.cifti2.Cifti2Header.from_axes((nb.cifti2.ScalarAxis(['map000']), brain_models))
    in_file = tmp_path / 'map.dscalar.nii'
    nb.save(nb.Cifti2Image(np.zeros((1, 4), dtype='float32'), header), in_file)

    plan = SpacePlan('fsLR', {'den': '91k'}, 'generate', 'cifti')
    out_files = _sink(
        tmp_path,
        str(in_file),
        plan,
        suffix='Chimap',
        dismiss_entities=['echo', 'part'],
    )
    assert out_files == ['sub-01/func/sub-01_task-rest_space-fsLR_den-91k_Chimap.dscalar.nii']


@pytest.mark.parametrize(
    ('suffix', 'extension'),
    [('bold', 'nii.gz'), ('timeseries', 'tsv'), ('physio', 'tsv.gz')],
)
def test_output_names_keep_run_entities(suffix, extension):
    """Runs that differ in one entity have different output names."""
    from bids.layout.writing import build_path

    entities = {
        'subject': '01',
        'task': 'rest',
        'acquisition': 'a',
        'ceagent': 'b',
        'reconstruction': 'c',
        'direction': 'AP',
        'run': 1,
        'part': 'mag',
        'chunk': 2,
        'suffix': suffix,
        'extension': extension,
    }
    assert build_path(entities, DerivativesDataSink._file_patterns) == (
        'sub-01/func/sub-01_task-rest_acq-a_ce-b_rec-c_dir-AP_run-1_part-mag_chunk-2'
        f'_{suffix}.{extension}'
    )
