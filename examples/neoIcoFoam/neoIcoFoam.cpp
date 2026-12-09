// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2025 nf authors

#include "NeoN/NeoN.hpp"

#include "NeoFOAM/NeoFOAM.hpp"
#include "NeoFOAM/auxiliary/boundaryContext.hpp"

#include "fvCFD.H"
#include "pisoControl.H"

#include <memory>

using Foam::Info;
using Foam::endl;
using Foam::nl;

// NOTE about namespace usage
// here the namespaces are used deliberately verbose to
// demonstrate where things are implemented
namespace fvc = Foam::fvc;
namespace dsl = NeoN::dsl;
namespace nn = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char* argv[])
{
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
        auto nu = nf::createUniformSurfaceField(rt, "nu", viscosity.value());

        NeoN::scalar cumulativeContErr = 0.0;

        auto uSolver = nf::Solver(U, rt);
        auto pSolver = nf::Solver(p, rt);

        // fvSchemes is read once at startup, so the U ddt scheme cannot change during the run.
        // steadyState is rejected: icoFoam has no under-relaxation, so a steady iteration
        // diverges (OpenFOAM's icoFoam crashes on the cavity case within a few steps).
        const auto ddtSchemeU = nf::ddtScheme(rt, U);
        NF_ASSERT(
            ddtSchemeU == nn::DdtScheme::BDF1 || ddtSchemeU == nn::DdtScheme::BDF2,
            "neoIcoFoam: only Euler/backward ddt schemes are supported; use neoSimpleFoam for "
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
            // Logging supports string formatting
            NeoN::Logging::info("Time = {}", rt.t);

            // rotates every field marked with keepOldTimes (here U and phi)
            nf::rotateOldTimes(rt);

            auto [maxCoNum, meanCoNum] = nn::computeCoNum(phi, rt.dt);
            NeoN::Logging::info("Courant Number mean: {} max: {}", meanCoNum, maxCoNum);
            nf::syncRunTimes(runTime, rt, maxCoNum);

            // Momentum predictor, as icoFoam's solve(UEqn == -fvc::grad(p)): the rhs is added
            // per solve only, so UEqn's stored system (used for rAU and HbyA) excludes grad(p).
            // U and rt are bound by uSolver, as for pEqn
            nf::PDE<NeoN::Vec3> UEqn(
                dsl::imp::ddt(U) + dsl::imp::div(phi, U) - dsl::imp::laplacian(nu, U)
                == -1.0 * dsl::exp::grad(p)
            );

            if (piso.momentumPredictor())
            {
                uSolver.solve(UEqn);
            }

            // --- PISO loop
            while (piso.correct())
            {
                NeoN::Logging::info("PISO loop");
                // uSolver binds and assembles UEqn if the momentum predictor did not
                auto [crAU, hByA] = nf::computeRAUandHByA(UEqn, uSolver);
                nf::constrainHbyA(U, p, hByA);

                // interpolationSchemes interpolate(rAU), else default, as fvc::interpolate(rAU)
                auto rAU = nf::interpolate(rt, crAU);
                // TODO 7: can we set the name at construction?
                rAU.name = "rAUf";

                auto phiHbyA = nf::flux(hByA) + rAU * nn::ddtFluxCorr(U, phi, rt.dt, ddtSchemeU);

                // balance the boundary fluxes when p needs a reference, as OpenFOAM's adjustPhi
                nf::adjustPhi(phiHbyA, U, p);

                // No constrainPressure(p, U, phiHbyA, rAU): it sets the gradient of
                // fixedFluxPressure patches of p to (phiHbyA - Sf & U)/(magSf*rAUf), which is zero
                // in this solver because phiHbyA equals Sf & U on fixed-velocity patches (no MRF or
                // body forces). NeoFOAM has no constrainPressure yet, so a fixedFluxPressure patch
                // keeps a zero gradient.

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
                    // TODO 5 find a more suitable spot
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

            // writes the fields registered with autoWrite(): p, U and phi
            runTime.write();

            runTime.printExecutionTime(Info);
        }
    }
    NeoN::finalize();

    return 0;
}

// ************************************************************************* //
