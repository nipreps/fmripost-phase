.. include:: links.rst

------------
Installation
------------
*fMRIPost-Phase* should be installed using container technologies.

.. code-block:: bash
  docker pull nipreps/fmripost-phase:main


Containerized execution (Docker and Singularity)
================================================
*fMRIPost-Phase* is a *NiPreps* application, and therefore follows some overarching principles
of containerized execution drawn from the BIDS-Apps protocols.
For detailed information of containerized execution of *NiPreps*, please visit the corresponding
`Docker <https://www.nipreps.org/apps/docker/>`__
or `Singularity <https://www.nipreps.org/apps/singularity/>`__ subsections.

External Dependencies
---------------------
*fMRIPost-Phase* is written using Python 3.13 (or above), and is based on
nipype_.

*fMRIPost-Phase* requires some other neuroimaging software tools that are
not handled by the Python's packaging system (Pypi):

- ANTs_ (version 2.6)
- AFNI_ (``3dTshift``, for slice-timing correction)
- `ROMEO <https://github.com/korbinian90/ROMEO>`_ (version 3.2.8)
- `LayNii <https://github.com/layerfMRI/LAYNII>`_ (version 2.10.0)
- `svht_denoise <https://github.com/PennLINC/svht_denoise>`_ (for ``--thermal-denoise-method svht``)
- `bids-validator-deno <https://github.com/bids-standard/bids-validator>`_ (version 3.1.1)

Not running on a local machine? - Data transfer
===============================================
If you intend to run *fMRIPost-Phase* on a remote system, you will need to
make your data available within that system first.

For instance, here at the Poldrack Lab we use Stanford's
:abbr:`HPC (high-performance computing)` system, called Sherlock.
Sherlock enables `the following data transfer options
<https://www.sherlock.stanford.edu/docs/user-guide/storage/data-transfer/>`_.

Alternatively, more comprehensive solutions such as `Datalad
<https://www.datalad.org/>`_ will handle data transfers with the appropriate
settings and commands.
Datalad also performs version control over your data.
