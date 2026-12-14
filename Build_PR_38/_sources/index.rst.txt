.. NeoFOAM documentation master file, created by
   sphinx-quickstart on Sat Dec 16 15:22:11 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to NeoFOAM!
===================

The NeoFOAM is the coupling interface. It provides platform-portable implementations of common CFD algorithms and solvers using NeoN as a computational backend. It leverages standard OpenFOAM such that OpenFOAM simulations can be run on accelerator devices.


Table of Contents
^^^^^^^^^^^^^^^^^
.. toctree::
   :maxdepth: 2

   self
   gettingStarted
   testcases
   ci
   debugProfileTools

.. toctree::
   :maxdepth: 2
   :caption: Contents:
   :caption: Reference

   reference/project-layout
   reference/build-and-test
   reference/cli
   reference/preprocessing
   reference/postprocessing
   reference/ui-architecture
   reference/index

.. toctree::
   :maxdepth: 1
   :caption: Explanation

   explanation/goals-and-core-concepts
   explanation/solver-structure
   explanation/model-structure
   explanation/spec-runtime
   explanation/three-stage-init
   explanation/operations-and-the-dag
   explanation/parameter-injection
   explanation/discriminated-unions
   explanation/discovery-mechanisms
   explanation/schema-introspection

.. toctree::
   :maxdepth: 1
   :caption: Project

   ci
   debugProfileTools
   ordering/architecture

Indices and tables
==================
* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
=======
   gettingStarted
   testcases
