// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
#pragma once

#include <string>

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "NeoFOAM/datastructures/runTime.hpp"

#include "volFields.H"
#include "surfaceFields.H"

namespace NeoFOAM
{

/**
 * @brief References to the primary fields of an incompressible solver.
 *
 * The members are references to the fields owned by the run time's VectorCollection, so
 * a structured binding such as `auto [p, phi, U] = createIncompressibleFields(...)` binds
 * p, phi and U to the registered fields without copying them.
 */
struct IncompressibleFields
{
    NeoN::finiteVolume::cellCentred::VolumeField<NeoN::scalar>& p;
    NeoN::finiteVolume::cellCentred::SurfaceField<NeoN::scalar>& phi;
    NeoN::finiteVolume::cellCentred::VolumeField<NeoN::Vec3>& U;
};

/**
 * @brief Convert the OpenFOAM p, U and phi fields to NeoN and register them in the
 * "VectorCollection" of the run time's database.
 *
 * U and phi are marked with keepOldTimes(), so rotateOldTimes(rt) at the start of each time
 * step rotates them; p keeps no old times. No old times are allocated here.
 * p, U and phi are registered with autoWrite(), so `runTime.write()` writes them at write
 * times.
 */
IncompressibleFields createIncompressibleFields(
    RunTime& rt,
    const Foam::volScalarField& ofP,
    const Foam::volVectorField& ofU,
    const Foam::surfaceScalarField& ofPhi
);

/**
 * @brief Create a surface field with calculated boundary conditions whose internal and
 * boundary values are all set to value.
 */
NeoN::finiteVolume::cellCentred::SurfaceField<NeoN::scalar>
createUniformSurfaceField(const RunTime& rt, const std::string& name, NeoN::scalar value);

} // namespace NeoFOAM
