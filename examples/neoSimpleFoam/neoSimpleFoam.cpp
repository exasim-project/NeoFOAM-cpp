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
#include "NeoFOAM/compatibility/fvSolution.hpp"
#include "NeoFOAM/fvOptions/fvOptions.hpp"
#include "NeoFOAM/auxiliary/prevIter.hpp"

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

            // as simpleControl::loop(): store the previous iteration of the fields with a
            // field relaxation factor, which nf::relax blends against
            nf::storePrevIterFields(rt);

            // as simpleFoam's solve(UEqn == -fvc::grad(p)): the rhs is added per solve only, so
            // UEqn's stored system (used for rAU, rAtU and HbyA) excludes grad(p)
            nf::PDE<NeoN::Vec3> UEqn(
                dsl::imp::div(phi, U) - dsl::imp::laplacian(turb->nuEff(), U)
                    + dsl::exp::viscousStress(nu, turb->nut(), turb->gradU())
                == -1.0 * dsl::exp::grad(p)
            );

            // simpleFoam/UEqn.H: UEqn.relax()
            UEqn.relax();

            // simpleFoam/UEqn.H: fvOptions.constrain(UEqn), applied to the relaxed system
            fvOptions.constrain(UEqn);

            // Without the predictor, computeRAUandHByA binds, assembles and relaxes UEqn itself
            if (simple.momentumPredictor())
            {
                uSolver.solve(UEqn);
            }

            // SIMPLE / SIMPLEC pressure-velocity coupling (single pass, no inner PISO loop)
            {
                auto [crAU, hByA] = nf::computeRAUandHByA(UEqn, uSolver);
                nf::constrainHbyA(U, p, hByA);

                // SIMPLEC: rAtU absorbs off-diagonal coupling; for plain SIMPLE crAtU == crAU.
                // TODO 6: what is this, can this be handled as part of the NeoFOAM library instead
                // of the solver
                const bool consistent = simple.consistent();
                fvcc::VolumeField<NeoN::scalar> crAtU =
                    consistent ? nf::computeRAtU(UEqn, crAU) : crAU;

                fvcc::SurfaceField<NeoN::scalar> rAU = surfInterpol.interpolate(crAtU);
                rAU.name = "rAUf";

                auto phiHbyA = nf::flux(hByA);

                // TODO 6: what is this, can this be handled as part of the NeoFOAM library instead
                // of the solver
                if (consistent)
                {
                    nf::addConsistentFluxCorrection(phiHbyA, crAU, crAtU, p, rt.fvSchemesDict);
                    nf::subtractConsistentHbyA(hByA, crAU, crAtU, p);
                }

                // TODO 5: in openFoam this happens somewhere else and not in the toplevel solver
                // totalPressure needs phi and U to subtract the dynamic head on inflow
                // faces; without them it degenerates to a fixedValue at p0.
                fvcc::BoundaryContext pCtx;
                pCtx.insert("phi", phi);
                pCtx.insert("U", U);

                while (simple.correctNonOrthogonal())
                {
                    // Refresh the pressure boundary BEFORE assembly. OpenFOAM's fvMatrix
                    // constructor calls psi.boundaryField().updateCoeffs(), so the
                    // total-pressure value built from the current phi/U is what the laplacian
                    // discretises; correcting only after the solve would assemble every
                    // iteration against the previous one's boundary value.
                    p.correctBoundaryConditions(pCtx);

                    // p and rt are bound by pSolver.solve, as for UEqn
                    nf::PDE<NeoN::scalar> pEqn(
                        dsl::imp::laplacian(rAU, p) == dsl::exp::div(phiHbyA)
                    );

                    // Required so updateFaceVelocity can subtract the non-orthogonal
                    // faceFluxCorrection and keep phi consistent with the corrected snGrad.
                    pEqn.keepFaceFluxCorrection(true);

                    // no-op when pRefCell is -1 (no reference needed, or not on this rank)
                    pEqn.setReference(pRefCell, pRefValue);

                    pSolver.solve(pEqn);
                    // Mirrors the psi.correctBoundaryConditions() that closes
                    // fvMatrix::solveSegregated, so the boundary tracks the new solution.
                    p.correctBoundaryConditions(pCtx);

                    if (simple.finalNonOrthogonalIter())
                    {
                        nf::updateFaceVelocity(phiHbyA, pEqn, phi);
                    }
                }
                nf::reportContinuityError(phi, rt, cumulativeContErr);

                // simpleFoam/pEqn.H: explicitly relax pressure for the momentum corrector,
                // p.relax(); the boundary is re-evaluated instead of relaxed, see nf::relax
                nf::relax(p, rt);
                p.correctBoundaryConditions(pCtx);

                nf::updateVelocity(hByA, crAtU, p, U, rt);
                U.correctBoundaryConditions();
            }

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
