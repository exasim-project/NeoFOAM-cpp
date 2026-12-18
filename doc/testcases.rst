Test cases
==========

Currently the following test cases are provided within the NeoFOAM:

.. code-block:: bash

    - scalar advection
    - cylinder 2D
    - heat transfer 2D
    - heat transfer 3D

They can be found under `tutorials` directory. The lid-driven cavity is run from
`neofoam_tutorials <https://github.com/exasim-project/neofoam_tutorials>`_ by the
validation (see :ref:`ci-neofoam-validation`).


Scalar advection
^^^^^^^^^^^^^^^^

A two-dimensional scalar advection problem is solved in a 50 x 50 x 1 OpenFOAM's block mesh.
