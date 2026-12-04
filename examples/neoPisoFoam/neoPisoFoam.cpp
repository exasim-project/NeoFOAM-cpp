// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2025 nf authors

#include "NeoN/NeoN.hpp"

#include "NeoFOAM/NeoFOAM.hpp"
#include "NeoFOAM/auxiliary/boundaryContext.hpp"
#include "NeoFOAM/fvOptions/fvOptions.hpp"
#include "NeoFOAM/turbulenceModels/turbulenceModel.hpp"

#include "fvCFD.H"
#include "pisoControl.H"
#include "singlePhaseTransportModel.H"

#include <memory>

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
    // Bring up OpenFOAM (and MPI) before NeoN, matching neoIcoFoam, so the rank is
    // known when NeoN configures logging and the rank-0 muting engages immediately.
    Foam::argList::addOption("executor", "word", "NeoN executor type (Serial/CPU/GPU/default)");
#include "addCheckCaseOptions.H"
#include "setRootCase.H"
    NeoN::initialize(argc, argv);
    {
// createTime.H is included INSIDE the NeoN init/finalize bracket so Foam::Time --
// which owns the controlDict function objects (e.g. neoForceCoeffs) and therefore any
// NeoN/Kokkos memory they hold -- is destroyed before NeoN::finalize() calls
// Kokkos::finalize(). Otherwise ~Time() runs after finalize and aborts with
// "Kokkos allocation ... deallocated after Kokkos::finalize was called".
#include "createTime.H"
        auto rt = nf::createAdapterRunTime(runTime, args);
        auto& mesh = rt.mesh;

        Foam::pisoControl piso(mesh);

#include "createFields.H"

        nf::createMappedFvSolutionDicts(rt);
        rt.fvSchemesDict = nf::mapFvSchemes(rt.fvSchemesDict);

        // p, phi and U are references to the fields registered in the VectorCollection
        auto [p, phi, U] = nf::createIncompressibleFields(rt, ofP, ofU, ofPhi);

        auto nu = nf::constructFrom(rt.exec, rt.nfMesh, tnu());

        auto turb = nf::TurbulenceModel::create(rt, nu);

        turb->validate(U);

        // TODO 0: surface interpolation also instantiated in turbulence model -> doubled?!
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

        // fvSchemes is read once at startup, so the U ddt scheme cannot change during the run.
        // steadyState is rejected: ddtFluxCorr would apply a BDF1 correction where OpenFOAM's
        // steadyState ddtCorr is zero.
        const auto ddtSchemeU = nf::ddtScheme(rt, U);
        NF_ASSERT(
            ddtSchemeU == fvcc::DdtScheme::BDF1 || ddtSchemeU == fvcc::DdtScheme::BDF2,
            "neoPisoFoam: only Euler/backward ddt schemes are supported; use neoSimpleFoam for "
            "steady cases"
        );

        // * * ** * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

        NeoN::Logging::info("Starting time loop");
        while (runTime.loop())
        {
            // runTime.loop() has already advanced OpenFOAM to the current step. Mirror that into
            // the adapter time before logging: rt.t is set to startTime at construction and only
            // refreshed later in syncRunTimes, so logging it here would report the previous step's
            // time -- making NeoFOAM's time column start at 0 and lag OpenFOAM by one step when
            // comparing per-step timings. syncRunTimes still runs below for the dt adjustment.
            rt.t = runTime.time().value();
            NeoN::Logging::info("Time = {}", rt.t);

            // rotates every field marked with keepOldTimes (U, phi and the turbulence model's
            // transported fields, e.g. nuTilda or k/epsilon)
            nf::rotateOldTimes(rt);

            auto [maxCoNum, meanCoNum] = fvcc::computeCoNum(phi, rt.dt);
            NeoN::Logging::info("Courant Number mean: {} max: {}", meanCoNum, maxCoNum);
            nf::syncRunTimes(runTime, rt, maxCoNum);

            // Momentum predictor, as pisoFoam's solve(UEqn == -fvc::grad(p)): the rhs is added
            // per solve only, so UEqn's stored system (used for rAU and HbyA) excludes grad(p)
            nf::PDE<NeoN::Vec3> UEqn(
                dsl::imp::ddt(U) + dsl::imp::div(phi, U) - dsl::imp::laplacian(turb->nuEff(), U)
                    + dsl::exp::viscousStress(nu, turb->nut(), turb->gradU())
                == -1.0 * dsl::exp::grad(p)
            );

            UEqn.relax();              // pisoFoam/UEqn.H: UEqn.relax()
            fvOptions.constrain(UEqn); // pisoFoam/UEqn.H: fvOptions.constrain(UEqn)

            // Without the predictor, computeRAUandHByA binds, assembles and relaxes UEqn itself
            if (piso.momentumPredictor())
            {
                uSolver.solve(UEqn);
            }

            // --- PISO loop
            while (piso.correct())
            {
                NeoN::Logging::info("PISO loop");
                auto [crAU, hByA] = nf::computeRAUandHByA(UEqn, uSolver);
                nf::constrainHbyA(U, p, hByA);

                nnfvcc::SurfaceField<NeoN::scalar> rAU = surfInterpol.interpolate(crAU);
                rAU.name = "rAUf";

                auto phiHbyA = nf::flux(hByA) + rAU * fvcc::ddtFluxCorr(U, phi, rt.dt, ddtSchemeU);

                // TODO additionally missing
                // Foam::adjustPhi(phiHbyA, U, p);
                // Update the pressure BCs to ensure flux consistency
                // Foam::constrainPressure(p, U, phiHbyA, rAU);

                // Non-orthogonal pressure corrector loop
                while (piso.correctNonOrthogonal())
                {
                    // Pressure corrector
                    // p and rt are bound by pSolver.solve, as for UEqn
                    nf::PDE<NeoN::scalar> pEqn(
                        dsl::imp::laplacian(rAU, p) == dsl::exp::div(phiHbyA)
                    );

                    // updateFaceVelocity reconstructs phi from this pressure system; keep the
                    // non-orthogonal faceFluxCorrection so the reconstruction can add it back.
                    // TODO 1: find a more suitable spot
                    pEqn.keepFaceFluxCorrection(true);

                    // no-op when pRefCell is -1 (no reference needed, or not on this rank)
                    pEqn.setReference(pRefCell, pRefValue);

                    // the post-solve refresh sees the registered fields (e.g. phi for inletOutlet)
                    pEqn.setBoundaryContext(nf::boundaryContext(rt));
                    pSolver.solve(pEqn);

                    if (piso.finalNonOrthogonalIter())
                    {
                        nf::updateFaceVelocity(phiHbyA, pEqn, phi);
                    }
                }
                nf::reportContinuityError(phi, rt, cumulativeContErr);

                nf::updateVelocity(hByA, crAU, p, U, rt);
                nf::correctBoundaryConditions(U, rt);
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
