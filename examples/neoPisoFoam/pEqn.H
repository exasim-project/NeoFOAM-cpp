// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// Pressure corrector of neoPisoFoam, included in its PISO loop as pisoFoam's pEqn.H

NeoN::Logging::info("PISO loop");
auto [crAU, hByA] = nf::computeRAUandHByA(UEqn, uSolver);
nf::constrainHbyA(U, p, hByA);

// interpolationSchemes interpolate(rAU), else default, as fvc::interpolate(rAU)
auto rAU = nf::interpolate(rt, crAU);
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
    nf::PDE<NeoN::scalar> pEqn(dsl::imp::laplacian(rAU, p) == dsl::exp::div(phiHbyA));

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
