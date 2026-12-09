// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// Momentum predictor of neoSimpleFoam, included in its SIMPLE loop as simpleFoam's UEqn.H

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
