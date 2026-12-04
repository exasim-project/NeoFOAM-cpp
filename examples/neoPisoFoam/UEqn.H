// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// Momentum predictor of neoPisoFoam, included in its time loop as pisoFoam's UEqn.H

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
