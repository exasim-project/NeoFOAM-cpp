// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// Pressure corrector of neoSimpleFoam, included in its SIMPLE loop as simpleFoam's pEqn.H

// SIMPLE / SIMPLEC pressure-velocity coupling (single pass, no inner PISO loop)
{
    auto [crAU, hByA] = nf::computeRAUandHByA(UEqn, uSolver);
    nf::constrainHbyA(U, p, hByA);

    // SIMPLEC: rAtU absorbs off-diagonal coupling; for plain SIMPLE crAtU == crAU.
    // TODO 6: what is this, can this be handled as part of the NeoFOAM library instead
    // of the solver
    const bool consistent = simple.consistent();
    fvcc::VolumeField<NeoN::scalar> crAtU = consistent ? nf::computeRAtU(UEqn, crAU) : crAU;

    // interpolationSchemes interpolate(rAtU) with SIMPLEC, else interpolate(rAU), else default,
    // as fvc::interpolate
    auto rAU = nf::interpolate(rt, crAtU);
    rAU.name = "rAUf";

    auto phiHbyA = nf::flux(hByA);
    // balance the boundary fluxes when p needs a reference, as OpenFOAM's adjustPhi
    nf::adjustPhi(phiHbyA, U, p);

    // No constrainPressure(p, U, phiHbyA, rAU): it sets the gradient of fixedFluxPressure
    // patches of p to (phiHbyA - Sf & U)/(magSf*rAUf), which is zero in this solver because
    // phiHbyA equals Sf & U on fixed-velocity patches (no MRF or body forces). NeoFOAM has no
    // constrainPressure yet, so a fixedFluxPressure patch keeps a zero gradient.

    // TODO 6: what is this, can this be handled as part of the NeoFOAM library instead
    // of the solver
    if (consistent)
    {
        nf::addConsistentFluxCorrection(phiHbyA, crAU, crAtU, p, rt.fvSchemesDict);
        nf::subtractConsistentHbyA(hByA, crAU, crAtU, p);
    }

    while (simple.correctNonOrthogonal())
    {
        // Refresh the pressure boundary BEFORE assembly. OpenFOAM's fvMatrix
        // constructor calls psi.boundaryField().updateCoeffs(), so the
        // total-pressure value built from the current phi/U is what the laplacian
        // discretises; correcting only after the solve would assemble every
        // iteration against the previous one's boundary value.
        nf::correctBoundaryConditions(p, rt);

        // p and rt are bound by pSolver.solve, as for UEqn
        nf::PDE<NeoN::scalar> pEqn(dsl::imp::laplacian(rAU, p) == dsl::exp::div(phiHbyA));

        // Required so updateFaceVelocity can subtract the non-orthogonal
        // faceFluxCorrection and keep phi consistent with the corrected snGrad.
        pEqn.keepFaceFluxCorrection(true);

        // no-op when pRefCell is -1 (no reference needed, or not on this rank)
        pEqn.setReference(pRefCell, pRefValue);

        // the post-solve refresh (fvMatrix::solveSegregated's psi.correctBoundaryConditions())
        // sees the registered fields, e.g. phi and U for totalPressure
        pEqn.setBoundaryContext(nf::boundaryContext(rt));
        pSolver.solve(pEqn);

        if (simple.finalNonOrthogonalIter())
        {
            nf::updateFaceVelocity(phiHbyA, pEqn, phi);
        }
    }
    nf::reportContinuityError(phi, rt, cumulativeContErr);

    // simpleFoam/pEqn.H: explicitly relax pressure for the momentum corrector,
    // p.relax(); the boundary is re-evaluated instead of relaxed, see nf::relax
    nf::relax(p, rt);
    nf::correctBoundaryConditions(p, rt);

    nf::updateVelocity(hByA, crAtU, p, U, rt);
    nf::correctBoundaryConditions(U, rt);
}
