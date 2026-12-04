// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#include "NeoN/core/vector/vector.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/surfaceBoundaryFactory.hpp"

#include "NeoFOAM/auxiliary/autoWrite.hpp"
#include "NeoFOAM/auxiliary/incompressibleFields.hpp"
#include "NeoFOAM/auxiliary/oldTimes.hpp"
#include "NeoFOAM/auxiliary/readers.hpp"

namespace NeoFOAM
{

IncompressibleFields createIncompressibleFields(
    RunTime& rt,
    const Foam::volScalarField& ofP,
    const Foam::volVectorField& ofU,
    const Foam::surfaceScalarField& ofPhi
)
{
    namespace fvcc = NeoN::finiteVolume::cellCentred;

    auto& collection = fvcc::VectorCollection::instance(rt.db, "VectorCollection");

    auto& p = constructAndRegister(collection, rt, ofP, false);
    auto& U = constructAndRegister(collection, rt, ofU, false);
    auto& phi = constructAndRegister(collection, rt, ofPhi, false);

    // ddt(U) needs the old U and ddtFluxCorr the old U and phi; p keeps no old times
    keepOldTimes(U);
    keepOldTimes(phi);

    // written by runTime.write() at write times, like OpenFOAM's AUTO_WRITE p, U and phi
    autoWrite(p, rt.mesh);
    autoWrite(U, rt.mesh);
    autoWrite(phi, rt.mesh, ofPhi.dimensions(), ofPhi.is_oriented());

    return {p, phi, U};
}

NeoN::finiteVolume::cellCentred::SurfaceField<NeoN::scalar>
createUniformSurfaceField(const RunTime& rt, const std::string& name, NeoN::scalar value)
{
    namespace fvcc = NeoN::finiteVolume::cellCentred;

    auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(rt.nfMesh);
    fvcc::SurfaceField<NeoN::scalar> field(rt.exec, name, rt.nfMesh, bcs);
    NeoN::fill(field.internalVector(), value);
    NeoN::fill(field.boundaryData().value(), value);
    return field;
}

} // namespace NeoFOAM
