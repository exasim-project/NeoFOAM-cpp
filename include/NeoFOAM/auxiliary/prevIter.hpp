// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
#pragma once

#include <string>

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "NeoFOAM/datastructures/runTime.hpp"

namespace NeoFOAM
{

/** @brief Key of a field's previous-iteration values in its VectorDocument. */
inline const std::string prevIterKey = "prevIter";

/**
 * @brief Store the previous iteration of every field that has a field relaxation factor, as
 * OpenFOAM's solutionControl::storePrevIterFields() does in simpleControl::loop() and at the
 * start of each PIMPLE outer corrector.
 *
 * Every VolumeField<scalar> and VolumeField<Vec3> in the run time's "VectorCollection" with an
 * entry in fvSolution's relaxationFactors.fields (see lookupFieldRelaxation) gets a copy of its
 * internal values in its VectorDocument, which relax() blends against. Call it at the start of
 * the iteration, before any of these fields is solved for.
 */
void storePrevIterFields(RunTime& rt);

/**
 * @brief Explicitly relax field towards its previous iteration, as OpenFOAM's
 * GeometricField::relax(): psi = prevIter + alpha*(psi - prevIter).
 *
 * alpha is the field's relaxation factor in fvSolution's relaxationFactors.fields, its
 * "<name>Final" entry when @p finalIter is set; without a factor the field is unchanged. The
 * previous iteration must have been stored by storePrevIterFields(rt).
 *
 * @note Unlike OpenFOAM, only the internal values are relaxed. OpenFOAM assigns the relaxed
 * values to the boundary too (GeometricField::operator==), and simpleFoam and pimpleFoam do
 * not re-evaluate the boundary conditions after p.relax(), so a patch keeps the blend of its
 * previous and current values. Here the caller re-evaluates the boundary conditions from the
 * relaxed internal values with correctBoundaryConditions(). Both agree on fixedValue and
 * zeroGradient patches (a fixed value blends to itself, a zero-gradient value is the relaxed
 * cell value), but can differ on patches whose value depends on other fields or changes
 * between iterations, e.g. totalPressure, which is recomputed from the current phi and U.
 */
void relax(
    NeoN::finiteVolume::cellCentred::VolumeField<NeoN::scalar>& field,
    RunTime& rt,
    bool finalIter = false
);

/** @brief relax() for a vector field. */
void relax(
    NeoN::finiteVolume::cellCentred::VolumeField<NeoN::Vec3>& field,
    RunTime& rt,
    bool finalIter = false
);

} // namespace NeoFOAM
