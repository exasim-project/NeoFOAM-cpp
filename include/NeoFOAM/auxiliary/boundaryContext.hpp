// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
#pragma once

#include "NeoN/finiteVolume/cellCentred/boundary/boundaryContext.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "NeoFOAM/datastructures/runTime.hpp"

namespace NeoFOAM
{

/**
 * @brief A BoundaryContext with every field registered in the run time's "VectorCollection",
 * by name.
 *
 * NeoN's context-dependent boundary conditions read their auxiliary fields from a
 * BoundaryContext, e.g. totalPressure phi and U, inletOutlet phi, each under the names set in
 * its dictionary. OpenFOAM's boundary conditions look these fields up in the mesh's object
 * registry instead, so the solver never lists them; this context is that registry: it holds
 * the registered VolumeField<scalar>, VolumeField<Vec3>, VolumeField<Tensor> and
 * SurfaceField<scalar>, so a boundary condition finds whatever it needs.
 *
 * The context refers to the registered fields and must not outlive them.
 */
NeoN::finiteVolume::cellCentred::BoundaryContext boundaryContext(RunTime& rt);

/**
 * @brief field.correctBoundaryConditions(boundaryContext(rt)): update the boundary conditions
 * as OpenFOAM's correctBoundaryConditions(), with the registered fields available to them.
 */
template<typename ValueType>
void correctBoundaryConditions(
    NeoN::finiteVolume::cellCentred::VolumeField<ValueType>& field,
    RunTime& rt
)
{
    field.correctBoundaryConditions(boundaryContext(rt));
}

} // namespace NeoFOAM
