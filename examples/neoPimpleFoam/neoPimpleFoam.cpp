// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

/*---------------------------------------------------------------------------*\
Application
    neoPimpleFoam

Description
    Transient incompressible PIMPLE solver (PISO inner correctors inside an outer
    under-relaxed PIMPLE loop), the NeoFOAM/NeoN port of OpenFOAM's pimpleFoam.
\*---------------------------------------------------------------------------*/

#include "NeoN/NeoN.hpp"

#include "NeoFOAM/NeoFOAM.hpp"
#include "NeoFOAM/auxiliary/boundaryContext.hpp"
#include "NeoFOAM/fvOptions/fvOptions.hpp"
#include "NeoFOAM/auxiliary/prevIter.hpp"
#include "NeoFOAM/solutionControl/pimpleControl.hpp"
#include "NeoFOAM/turbulenceModels/turbulenceModel.hpp"

#include "fvCFD.H"
#include "pisoControl.H"
#include "singlePhaseTransportModel.H"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <utility>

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
    Foam::argList::addOption("executor", "word", "NeoN executor type (Serial/CPU/GPU/default)");
#include "addCheckCaseOptions.H"
#include "setRootCase.H"
#include "createTime.H"
    NeoN::initialize(argc, argv);
    {
        auto rt = nf::createAdapterRunTime(runTime, args);
        auto& mesh = rt.mesh;

        // Inner-loop counting (nCorrectors, nNonOrthogonalCorrectors) lives in the "PIMPLE"
        // subdict; read from there so a stock pimpleFoam case with no "PISO" block works.
        Foam::pisoControl piso(mesh, "PIMPLE");

#include "createFields.H"

        nf::createMappedFvSolutionDicts(rt);
        rt.fvSchemesDict = nf::mapFvSchemes(rt.fvSchemesDict);

        // p, phi and U are references to the fields registered in the VectorCollection
        auto [p, phi, U] = nf::createIncompressibleFields(rt, ofP, ofU, ofPhi);

        auto nu = nf::constructFrom(rt.exec, rt.nfMesh, tnu());

        auto turb = nf::TurbulenceModel::create(rt, nu);

        turb->validate(U);

        // Hoisted reuse buffer for the 2nd+ outer correctors' current-U velocity gradient,
        // allocated ONCE here and refilled in place via gradTensor(U, localGradU) when needed —
        // so no VolumeField<Tensor> (~nCells*9 scalars) is allocated per outer corrector.
        fvcc::VolumeField<NeoN::Tensor> localGradU(
            rt.exec,
            "gradU",
            rt.nfMesh,
            fvcc::createCalculatedProcBCs<fvcc::VolumeBoundary<NeoN::Tensor>>(rt.nfMesh)
        );
        NeoN::fill(localGradU.internalVector(), NeoN::zero<NeoN::Tensor>());
        // grad(U) for the explicit deviatoric viscous-stress term: the full viscous term is
        // div(nuEff*(grad(U) + grad(U)^T)) = laplacian(nuEff,U) + div(nuEff*dev2(T(grad(U)))),
        // so the implicit laplacian alone is not sufficient. gradScheme caches the operator,
        // so resolving it per call is a lookup, not a rebuild.
        nf::gradScheme(rt, "grad(U)").gradTensor(U, localGradU, dsl::Coeff {});
        // Exchange the neighbour-cell gradient into the processor tail so the explicit
        // viscous-stress term sees correct proc-boundary gradients in parallel runs.
        localGradU.correctBoundaryConditions();

        // Hoist the surface interpolation once to avoid re-constructing it per inner corrector.
        auto surfInterpol = fvcc::SurfaceInterpolation<NeoN::scalar>(
            rt.exec,
            rt.nfMesh,
            NeoN::TokenList({std::string("linear")})
        );

        NeoN::scalar cumulativeContErr = 0.0;

        // as OpenFOAM's createFvOptions.H; only supported option types are applied
        nf::FvOptions fvOptions(rt);

        auto uSolver = nf::Solver(U, rt);
        auto pSolver = nf::Solver(p, rt);

        nf::PimpleControl pimpleLoop(rt.fvSolutionDict);

        // Max-component reduction: reduce Ux/Uy/Uz entries to a single {init, final} pair.
        auto reduceU = [](const NeoN::la::SolverStats& s) -> std::pair<NeoN::scalar, NeoN::scalar>
        {
            NeoN::scalar mi = 0.0;
            NeoN::scalar mf = 0.0;
            for (const auto& e : s.entries)
            {
                mi = std::max(mi, e.initResNorm);
                mf = std::max(mf, e.finalResNorm);
            }
            return {mi, mf};
        };

        // fvSchemes is read once at startup, so the U ddt scheme cannot change during the run.
        // steadyState is rejected: ddtFluxCorr would apply a BDF1 correction where OpenFOAM's
        // steadyState ddtCorr is zero.
        const auto ddtSchemeU = nf::ddtScheme(rt, U);
        NF_ASSERT(
            ddtSchemeU == fvcc::DdtScheme::BDF1 || ddtSchemeU == fvcc::DdtScheme::BDF2,
            "neoPimpleFoam: only Euler/backward ddt schemes are supported; use neoSimpleFoam "
            "for steady cases"
        );

        // * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

        NeoN::Logging::info("Starting time loop");
        while (runTime.loop())
        {
            NeoN::Logging::info("Time = {}", rt.t);

            // rotates every field marked with keepOldTimes (U, phi and the turbulence model's
            // transported fields, e.g. nuTilda or k/epsilon)
            nf::rotateOldTimes(rt);

            auto [maxCoNum, meanCoNum] = fvcc::computeCoNum(phi, rt.dt);
            NeoN::Logging::info("Courant Number mean: {} max: {}", meanCoNum, maxCoNum);
            nf::syncRunTimes(runTime, rt, maxCoNum);

            nf::ResidualMap residuals;
            while (pimpleLoop.loop(residuals))
            {
                NeoN::Logging::info("PIMPLE outer corrector");
                const bool finalIter = pimpleLoop.finalIter();

                // as pimpleControl::loop(): store the previous iteration of the fields with a
                // field relaxation factor, which nf::relax blends against
                nf::storePrevIterFields(rt);

                // On the first outer corrector reuse turb->gradU() (already at U^n) to avoid
                // an extra grad(U) allocation; later correctors update localGradU in place.
                const fvcc::VolumeField<NeoN::Tensor>* gradUPtr = nullptr;
                if (pimpleLoop.firstIter())
                {
                    gradUPtr = &turb->gradU();
                }
                else
                {
                    nf::gradScheme(rt, "grad(U)").gradTensor(U, localGradU, dsl::Coeff {});
                    // Refill the processor tail with neighbour-cell gradients (see above).
                    localGradU.correctBoundaryConditions();
                    gradUPtr = &localGradU;
                }
                const auto& gradU = *gradUPtr;

                // as pimpleFoam's solve(UEqn == -fvc::grad(p)): the rhs is added per solve only,
                // so UEqn's stored system (used for rAU and HbyA) excludes grad(p)
                nf::PDE<NeoN::Vec3> UEqn(
                    dsl::imp::ddt(U) + dsl::imp::div(phi, U) - dsl::imp::laplacian(turb->nuEff(), U)
                        + dsl::exp::viscousStress(nu, turb->nut(), gradU)
                    == -1.0 * dsl::exp::grad(p)
                );

                UEqn.setFinalIter(finalIter);
                UEqn.relax();              // pimpleFoam/UEqn.H: UEqn.relax()
                fvOptions.constrain(UEqn); // pimpleFoam/UEqn.H: fvOptions.constrain(UEqn)

                // Without the predictor, computeRAUandHByA binds, assembles and relaxes UEqn, so
                // it reads the relaxed diagonal either way
                if (piso.momentumPredictor())
                {
                    auto statsU = uSolver.solve(UEqn);
                    residuals["U"] = reduceU(statsU);
                }

                std::pair<NeoN::scalar, NeoN::scalar> pRes {};
                bool havePRes = false;

                // --- PISO inner-corrector loop (Foam::pisoControl)
                while (piso.correct())
                {
                    NeoN::Logging::info("PISO loop");
                    auto [crAU, hByA] = nf::computeRAUandHByA(UEqn, uSolver);
                    nf::constrainHbyA(U, p, hByA);

                    nnfvcc::SurfaceField<NeoN::scalar> rAU = surfInterpol.interpolate(crAU);
                    rAU.name = "rAUf";

                    auto phiHbyA =
                        nf::flux(hByA) + rAU * fvcc::ddtFluxCorr(U, phi, rt.dt, ddtSchemeU);

                    // TODO additionally missing:
                    // TODO adjustPhi(phiHbyA, U, p);
                    // TODO constrainPressure(p, U, phiHbyA, rAU);

                    // Non-orthogonal pressure corrector loop
                    while (piso.correctNonOrthogonal())
                    {
                        // Pressure corrector
                        nf::PDE<NeoN::scalar> pEqn(
                            dsl::imp::laplacian(rAU, p) == dsl::exp::div(phiHbyA)
                        );

                        pEqn.setFinalIter(finalIter);

                        // updateFaceVelocity reconstructs phi from this pressure system; keep
                        // the non-orthogonal faceFluxCorrection so the reconstruction can add it
                        // back (without it phi misses the correction on non-orthogonal meshes)
                        pEqn.keepFaceFluxCorrection(true);

                        // no-op when pRefCell is -1 (no reference needed, or not on this rank)
                        pEqn.setReference(pRefCell, pRefValue);

                        // the post-solve refresh sees the registered fields (e.g. phi for inletOutlet)
                        pEqn.setBoundaryContext(nf::boundaryContext(rt));
                        auto statsP = pSolver.solve(pEqn);
                        if (!havePRes)
                        {
                            pRes = {statsP.entries[0].initResNorm, statsP.entries[0].finalResNorm};
                            havePRes = true;
                        }

                        if (piso.finalNonOrthogonalIter())
                        {
                            nf::updateFaceVelocity(phiHbyA, pEqn, phi);
                        }
                    }

                    // pimpleFoam/pEqn.H: explicitly relax pressure for the momentum corrector,
                    // p.relax(); the boundary is re-evaluated instead of relaxed, see nf::relax
                    nf::relax(p, rt, finalIter);
                    nf::correctBoundaryConditions(p, rt);

                    nf::reportContinuityError(phi, rt, cumulativeContErr);

                    nf::updateVelocity(hByA, crAU, p, U, rt);
                    nf::correctBoundaryConditions(U, rt);
                }

                if (havePRes)
                {
                    residuals["p"] = pRes;
                }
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
