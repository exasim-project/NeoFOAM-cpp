// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2025 NeoFOAM authors

/*---------------------------------------------------------------------------*\
Application
    neoSimpleFoam

Description
    Steady-state incompressible SIMPLE/SIMPLEC solver with turbulence,
    the NeoFOAM/NeoN port of OpenFOAM's simpleFoam.
\*---------------------------------------------------------------------------*/

#include "NeoN/NeoN.hpp"

#include "NeoFOAM/NeoFOAM.hpp"
#include "NeoFOAM/auxiliary/boundaryContext.hpp"
#include "NeoFOAM/compatibility/fvSolution.hpp"
#include "NeoFOAM/fvOptions/fvOptions.hpp"
#include "NeoFOAM/auxiliary/prevIter.hpp"
#include "NeoFOAM/auxiliary/oldTimes.hpp"

#include "fvCFD.H"
#include "simpleControl.H"
#include "singlePhaseTransportModel.H"

#include <memory>
#include <string>

using Foam::Info;
using Foam::endl;
using Foam::nl;

namespace fvc = Foam::fvc;
namespace dsl = NeoN::dsl;
namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char* argv[])
{
#include "addCheckCaseOptions.H"
    Foam::argList::addOption("executor", "word", "NeoN executor type (Serial/CPU/GPU/default)");
#include "setRootCase.H"
#include "createTime.H"
    NeoN::initialize(argc, argv);
    {
        auto rt = nf::createAdapterRunTime(runTime, args);
        auto& mesh = rt.mesh;

        Foam::simpleControl simple(mesh);

#include "createFields.H"

        nf::createMappedFvSolutionDicts(rt);
        auto& solverDict = rt.fvSolutionDict.subDict("solvers");
        // TODO 2 move this out of the solver to a corresponding NeoFOAM library part
        // this should be also available for other solver that provide turbulence
        for (const auto& field : {"k", "omega", "epsilon"})
        {
            if (solverDict.contains(field))
            {
                solverDict.subDict(field) = nf::mapFvSolution(solverDict.subDict(field));
            }
        }
        rt.fvSchemesDict = nf::mapFvSchemes(rt.fvSchemesDict);

        // p, phi and U are references to the fields registered in the VectorCollection
        auto [p, phi, U] = nf::createIncompressibleFields(rt, ofP, ofU, ofPhi);

        auto nu = nf::constructFrom(rt.exec, rt.nfMesh, tnu());

        auto turb = nf::TurbulenceModel::create(rt, nu);

        turb->validate(U);

        auto surfInterpol = fvcc::SurfaceInterpolation<NeoN::scalar>(
            rt.exec,
            rt.nfMesh,
            NeoN::TokenList({std::string("linear")})
        );
        NeoN::scalar cumulativeContErr = 0.0;

        // solve UEqn and pEqn, which are built from their expressions alone and bound here
        auto uSolver = nf::Solver(U, rt);
        auto pSolver = nf::Solver(p, rt);

        // as OpenFOAM's createFvOptions.H; only supported option types are applied
        nf::FvOptions fvOptions(rt);

        NeoN::Logging::info("Starting time loop");
        while (runTime.loop())
        {
            rt.t = runTime.time().value();
            NeoN::Logging::info("Time = {}", rt.t);

            // rotates every field marked with keepOldTimes (U, phi and the turbulence model's
            // transported fields, e.g. k/omega), as OpenFOAM's fields store their old time when
            // the time index changes: a steady case may still discretise ddt(k) or ddt(omega)
            // with Euler (a pseudo-time relaxation), which reads the old time
            nf::rotateOldTimes(rt);

            // as simpleControl::loop(): store the previous iteration of the fields with a
            // field relaxation factor, which nf::relax blends against
            nf::storePrevIterFields(rt);

#include "UEqn.H"
#include "pEqn.H"

            turb->correct(U, phi, rt);

            // writes the fields registered with autoWrite(): p, U, phi and the turbulence fields
            runTime.write();

            runTime.printExecutionTime(Info);
        }
    }
    NeoN::finalize();

    return 0;
}

// ************************************************************************* //
