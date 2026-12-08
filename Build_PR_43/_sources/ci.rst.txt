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
* ``skip-validation`` — Skip the validation (:ref:`ci-neofoam-validation`)
  in the build-and-test jobs on both GitHub and LRZ GitLab.
* ``benchmark`` — Enable GPU benchmarking jobs after successful build-and-test jobs.

These labels allow developers to customize the CI process according to their needs.

.. _ci-neofoam-validation:

----------
Validation
----------
``ci/validation/validate.py`` runs the solvers in four categories (the cases are in
``ci/validation/cases.py``: the cavity and pitzDaily of
`neofoam_tutorials <https://github.com/exasim-project/neofoam_tutorials>`_ at a pinned
commit, and this repository's tutorials):

.. list-table::
   :header-rows: 1
   :widths: 14 56 30

   * - Category
     - What it checks
     - Time limit
   * - ``smoke``
     - every solver starts and runs 5 steps without crashing (a signal such as SIGSEGV
       or SIGFPE is reported as a crash) and its fields stay finite: the cavity with
       ``neoIcoFoam``, ``neoPisoFoam`` and ``neoPimpleFoam``, pitzDaily with
       ``neoSimpleFoam`` (k-ε), ``neoPimpleFoam`` (laminar) and ``neoPisoFoam``
       (Spalart-Allmaras DDES), and the snapped windAroundBuildings (k-ε) and motorBike
       (k-ω SST) with ``neoSimpleFoam``
     - 1 min per case, 10 min in total
   * - ``parity``
     - each solver against OpenFOAM's (``icoFoam``, ``pisoFoam``, ``pimpleFoam``,
       ``simpleFoam``) on the same case, time step and schemes, every linear system
       solved to round-off; the final U and p (and turbulence fields) must agree to 1e-6
       (largest cell difference relative to the largest magnitude)
     - 30 min
   * - ``regression``
     - the laminar pitzDaily (a separating shear layer) with linearUpwind and central
       (CDS) convection and Euler (BDF1) and backward (BDF2) time stepping, each against
       ``pimpleFoam`` with the same schemes, to 1e-6
     - 20 min
   * - ``parallel``
     - the decomposed run (2 ranks) against the serial one, to 1e-6
     - 15 min

A case with a known difference (``known_deviation`` in ``cases.py``) is reported but does
not fail the run while the difference stays within its bound; it fails when the
difference grows beyond it, and the report says so when it no longer reproduces. Every
run writes a validation report, ``build/validation/validation-report.md`` and
``validation-report.json`` (per category the outcome and the time against its limit, per
case the largest difference per field), and fails when a category failed. GitHub runs all
categories with the ``Serial`` executor, appends the report to the job summary and
uploads it with the run logs as the ``validation-report-<compiler>`` artifact; LRZ GitLab
runs them on the GPU and keeps the report as a job artifact. Locally::

    python3 ci/validation/validate.py --bin build/develop/bin [--category smoke parity] \
        [--executor GPU] [--np 2] [--only <case> ...]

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
