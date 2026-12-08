Continuous Integration
======================
The **NeoFOAM** project uses a two-level Continuous Integration (CI) system
to ensure correct builds, GPU compatibility, and automated benchmarking.

The main repository is hosted on **GitHub**, and GPU-based workflows are delegated
to **LRZ GitLab**, where jobs are executed on both **NVIDIA** and **AMD** GPUs.
The CI architecture for NeoFOAM is illustrated below.

.. figure:: _static/ci/ci_overview.png
   :align: center
   :alt: Overview of the CI architecture for NeoFOAM
   :width: 90%

--------------------------------
Continuous Integration on GitHub
--------------------------------
GitHub CI is responsible for managing the overall NeoFOAM CI workflow.

**Responsibilities:**

* Build and test NeoFOAM on **CPU** across different platforms (Linux, macOS, Windows).
* Push the source code and commit metadata to **LRZ GitLab**.
* Cancel outdated pipelines on LRZ GitLab for the same branch.
* Trigger new LRZ GitLab pipelines for GPU builds and benchmarks.

.. note::
   The GitHub CI acts as the *control layer* for all NeoFOAM CI operations.
   Developers interact only with GitHub — all LRZ GitLab pipelines are triggered automatically.

------------------------------------
Continuous Integration on LRZ GitLab
------------------------------------
The LRZ GitLab CI handles GPU-related operations.

**Responsibilities:**

* Build and test NeoFOAM on **NVIDIA** and **AMD** GPUs on Linux.
* Run benchmark jobs after successful build and test stages.
* Report the status and results back to GitHub for unified monitoring.

.. _ci-neofoam-workflow:

--------------------
Development Workflow
--------------------
The development workflow for NeoFOAM proceeds as follows:

#. A developer opens a pull request (PR) or pushes a commit to an existing PR on GitHub.
#. GitHub CI builds and tests NeoFOAM on CPUs.
#. GitHub CI pushes the same branch to LRZ GitLab.
#. GitHub CI cancels all pending or running LRZ GitLab pipelines for that branch.
#. GitHub CI triggers a **new LRZ GitLab pipeline**.
#. LRZ GitLab CI builds and tests NeoFOAM on GPUs.
#. *(Optional)* Benchmark jobs are executed after successful testing.
#. The developer monitors all results directly on GitHub.

.. _ci-neofoam-labels:

-------------------
Pull Request Labels
-------------------
NeoFOAM’s GitHub repository uses labels to control the CI behavior.

**Relevant Labels:**

* ``skip-build`` — Skip all build-and-test jobs on both GitHub and LRZ GitLab.
* ``skip-validation`` — Skip the validation on neofoam_tutorials (:ref:`ci-neofoam-validation`)
  in the build-and-test jobs on both GitHub and LRZ GitLab.
* ``benchmark`` — Enable GPU benchmarking jobs after successful build-and-test jobs.

These labels allow developers to customize the CI process according to their needs.

.. _ci-neofoam-validation:

----------
Validation
----------
The solvers are validated on the benchmarks of
`neofoam_tutorials <https://github.com/exasim-project/neofoam_tutorials>`_ by
``ci/validation/validate.py``:

* the lid-driven cavity (Re = 100, against Ghia et al. 1982) with ``neoIcoFoam``,
  ``neoPisoFoam`` and ``neoPimpleFoam`` (with a ``PIMPLE`` dict of one outer corrector);
* pitzDaily (k-epsilon, against OpenFOAM's ``simpleFoam``) with ``neoSimpleFoam``.

Each case runs on the benchmark's smoke mesh and is computed with the benchmark's own
``metrics.py``. A run fails when a metric moves by more than a factor of 2 from the
published snapshot of the same mesh and executor (``doc/_generated/.../results.csv`` of
neofoam_tutorials), the suite's own rule; an error against a reference fails only when
it grows. GitHub runs it with the ``Serial`` executor, LRZ GitLab on the GPU, serial and
on two MPI ranks. The script pins the neofoam_tutorials commit (``TUTORIALS_REV``) and
runs locally as well::

    python3 ci/validation/validate.py --bin build/develop/bin --executor Serial [--np 2]

.. _ci-neofoam-summary:

-------
Summary
-------
The NeoFOAM CI system provides:

* Unified GitHub-driven CI management.
* Transparent CPU and GPU build workflows.
* Automatic synchronization between GitHub and LRZ GitLab.
* Branch-aware pipeline handling and cancellation.
* On-demand GPU benchmarking via PR labels.

.. seealso::

   * :ref:`ci-neofoam-workflow`
   * :ref:`ci-neofoam-labels`
   * :ref:`ci-neofoam-validation`
