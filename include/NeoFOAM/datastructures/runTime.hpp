// SPDX-License-Identifier: GPL-3.0-or-later
//
// SPDX-FileCopyrightText: 2023 NeoFOAM authors

#pragma once

#include "NeoN/core/database/database.hpp"
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/surfaceInterpolation.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/ddtOperator.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gradOperator.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

#include "fvMesh.H"

#include <map>

#include "NeoFOAM/datastructures/meshAdapter.hpp"
#include "NeoFOAM/datastructures/databaseWrapper.hpp"
#include "NeoFOAM/compatibility/fvSchemes.hpp"

namespace NeoFOAM
{

/* @brief A struct holding typical runTime information*/
struct RunTime
{
    NeoN::Database db;
    std::unique_ptr<MeshAdapter> meshPtr;
    MeshAdapter& mesh;
    NeoN::UnstructuredMesh& nfMesh;
    NeoN::Executor exec;
    Foam::scalar t;
    Foam::scalar dt;
    bool adjustTimeStep;
    Foam::scalar maxCo;
    Foam::scalar maxDeltaT;
    NeoN::Dictionary controlDict;
    NeoN::Dictionary fvSolutionDict;
    NeoN::Dictionary fvSchemesDict;
    NeoN::mpi::Environment mpiEnvironment;
    std::unique_ptr<DatabaseWrapper> dbWrapper; ///< Registers db in Foam::Time objectRegistry
    /// Gradient operators built from gradSchemes, keyed by entry ("grad(p)"), see gradScheme()
    std::map<std::string, std::shared_ptr<fvcc::GradOperatorFactory<NeoN::Vec3>>> gradOps;
    /// Scalar interpolations built from interpolationSchemes, keyed by entry
    /// ("interpolate(rAU)"), see interpolationScheme()
    std::map<std::string, std::shared_ptr<fvcc::SurfaceInterpolation<NeoN::scalar>>>
        interpolationOps;
};


/**@brief Returns the gradSchemes-configured gradient operator for @p gradEntry.
 *
 * Built on first use and cached, so call sites need not hoist the operator out of the
 * time loop themselves. Lazy on purpose: solvers overwrite fvSchemesDict with
 * mapFvSchemes() after the RunTime is created.
 */
inline const std::shared_ptr<fvcc::GradOperatorFactory<NeoN::Vec3>>&
gradSchemePtr(RunTime& runTime, const std::string& gradEntry)
{
    auto& op = runTime.gradOps[gradEntry];
    if (!op)
    {
        op = makeGradOperator(runTime.exec, runTime.nfMesh, runTime.fvSchemesDict, gradEntry);
    }
    return op;
}

/**@brief As gradSchemePtr, for call sites that do not need to share ownership. */
inline const fvcc::GradOperatorFactory<NeoN::Vec3>&
gradScheme(RunTime& runTime, const std::string& gradEntry)
{
    return *gradSchemePtr(runTime, gradEntry);
}


/**@brief Returns the interpolationSchemes-configured scalar interpolation for
 * @p interpolateEntry, see interpolationSchemeTokens().
 *
 * Built on first use and cached, as gradScheme(): lazy because solvers overwrite
 * fvSchemesDict with mapFvSchemes() after the RunTime is created.
 */
inline const fvcc::SurfaceInterpolation<NeoN::scalar>&
interpolationScheme(RunTime& runTime, const std::string& interpolateEntry)
{
    auto& op = runTime.interpolationOps[interpolateEntry];
    if (!op)
    {
        op = std::make_shared<fvcc::SurfaceInterpolation<NeoN::scalar>>(
            runTime.exec,
            runTime.nfMesh,
            interpolationSchemeTokens(runTime.fvSchemesDict, interpolateEntry)
        );
    }
    return *op;
}

/**@brief Interpolate @p field to the faces, as OpenFOAM's fvc::interpolate(field).
 *
 * The scheme is the interpolationSchemes entry "interpolate(<field.name>)", else "default".
 * Schemes that need a face flux (upwind, linearUpwind, ...) are not supported here, as in
 * OpenFOAM's fvc::interpolate without a flux.
 */
inline fvcc::SurfaceField<NeoN::scalar>
interpolate(RunTime& runTime, const fvcc::VolumeField<NeoN::scalar>& field)
{
    return interpolationScheme(runTime, "interpolate(" + field.name + ")").interpolate(field);
}


/**@brief Returns the ddt scheme configured in fvSchemes for @p field.
 *
 * Resolves "ddt(<field>)" with the "default" fallback and parses it with NeoN's
 * DdtOperator, so it matches the scheme a PDE containing ddt(field) would use. Reads
 * fvSchemesDict on each call, so call it after mapFvSchemes() and outside the time loop.
 */
template<typename ValueType>
fvcc::DdtScheme ddtScheme(const RunTime& runTime, fvcc::VolumeField<ValueType>& field)
{
    NeoN::Dictionary schemes = runTime.fvSchemesDict;
    expandDdtDefault(schemes, field.name);
    fvcc::DdtOperator<ValueType> op(NeoN::dsl::Operator::Type::Implicit, field);
    op.read(schemes);
    return op.scheme();
}


/**@brief convenience function to avoid recreating objects by storing them in the runtime db*/
template<typename RegisteredType, typename InitializerType>
RegisteredType& readOrCreate(RunTime& runTime, std::string name, InitializerType init)
{
    if (!runTime.controlDict.contains(name))
    {
        runTime.controlDict.insert(std::string(name), init());
    }
    return runTime.controlDict.get<RegisteredType>(name);
}

} // End namespace NeoFOAM
