// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// Momentum predictor of neoPimpleFoam, included in its PIMPLE outer corrector as pimpleFoam's
// UEqn.H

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
    // Refill the processor tail with neighbour-cell gradients (see localGradU in
    // neoPimpleFoam.cpp).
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
