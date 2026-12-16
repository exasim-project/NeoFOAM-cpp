// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2025 NeoFOAM authors

#pragma once

#include "NeoFOAM/datastructures/pde.hpp"
#include "NeoFOAM/datastructures/solver.hpp"

#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gradOperator.hpp"

namespace nnfvcc = NeoN::finiteVolume::cellCentred;
using scalar = NeoN::scalar;
using Vec3 = NeoN::Vec3;

namespace NeoFOAM
{

/* @brief Ensures HbyA satisfies velocity boundary constraints.
 *
 * On fixed-value velocity patches sets HbyA = U so downstream pressure
 * reconstruction does not contradict the imposed velocity. On fixed-flux
 * patches the pressure gradient is adjusted instead and HbyA is unchanged.
 */
void constrainHbyA(
    const nnfvcc::VolumeField<Vec3>& U,
    const nnfvcc::VolumeField<scalar>& p,
    nnfvcc::VolumeField<Vec3>& HbyA
);

/* @brief Does @p p need a reference level, as OpenFOAM's GeometricField::needReference()?
 *
 * True when no patch on any rank fixes its value, i.e. the pressure equation is pure Neumann
 * and determined only up to a constant.
 */
bool needReference(const nnfvcc::VolumeField<scalar>& p);

/* @brief Balance the boundary fluxes of @p phi, as OpenFOAM's adjustPhi(phi, U, p).
 *
 * Only acts when @p p needs a reference (see needReference): a pure Neumann pressure
 * equation is only solvable when the boundary fluxes balance. Sums the inflow, the outflow
 * through patches where U fixes its value, and the outflow through the other ("adjustable")
 * patches -- inletOutlet ones included -- and scales the adjustable outflow so that outflow
 * equals inflow. Processor and empty patches are skipped, as OpenFOAM skips coupled patches
 * and empty patches have no faces there. Errors when an imbalance remains and there is no
 * adjustable outflow to absorb it.
 *
 * @return As OpenFOAM: true when p needs a reference and the boundary carries no flux at all
 * (a closed domain), else false.
 */
bool adjustPhi(
    nnfvcc::SurfaceField<scalar>& phi,
    const nnfvcc::VolumeField<Vec3>& U,
    const nnfvcc::VolumeField<scalar>& p
);

/* @brief Inverse of the assembled momentum matrix diagonal: rAU = 1/diag.
 *
 * Assembles (and relaxes) @p expr first unless it is already assembled, see
 * PDE::assembleIfNeeded().
 */
nnfvcc::VolumeField<scalar> computeRAU(PDE<Vec3>& expr);

/* @brief computeRAU for a PDE that may be expression-only: @p solver binds it to its field and
 * RunTime first, so it can be assembled when it has not been solved (momentum predictor off).
 */
nnfvcc::VolumeField<scalar> computeRAU(PDE<Vec3>& expr, Solver<Vec3>& solver);

/* @brief Inverse diagonal (rAU) and off-diagonal source (HbyA) of the assembled momentum matrix.
 *
 * rAU  = 1/diag
 * HbyA = offDiag/diag
 *
 * Assembles (and relaxes) @p expr first unless it is already assembled, see
 * PDE::assembleIfNeeded().
 */
std::tuple<nnfvcc::VolumeField<scalar>, nnfvcc::VolumeField<Vec3>> computeRAUandHByA(PDE<Vec3>& expr
);

/* @brief computeRAUandHByA for a PDE that may be expression-only: @p solver binds it to its
 * field and RunTime first, so it can be assembled when it has not been solved (momentum
 * predictor off).
 */
std::tuple<nnfvcc::VolumeField<scalar>, nnfvcc::VolumeField<Vec3>>
computeRAUandHByA(PDE<Vec3>& expr, Solver<Vec3>& solver);

/* @brief SIMPLEC consistent reciprocal diagonal: rAtU = 1/(1/rAU + sumOffDiag/V).
 *
 * Absorbs off-diagonal neighbour coupling into the diagonal, letting the pressure
 * equation remain consistent with an under-relaxation factor of 1.
 * Assembles (and relaxes) @p expr first unless it is already assembled; processor-boundary
 * coupling is folded in via the off-diagonal matrix.
 */
nnfvcc::VolumeField<scalar>
computeRAtU(PDESolver<Vec3>& expr, const nnfvcc::VolumeField<scalar>& rAU);

/* @brief SIMPLEC flux correction: phiHbyA += interpolate(rAtU - rAU)*snGrad(p)*magSf.
 *
 * As fvc::interpolate and fvc::snGrad in simpleFoam/pEqn.H: rAtU - rAU is interpolated with the
 * interpolationSchemes default (OpenFOAM's expression name has no entry of its own) and the
 * face-normal gradient scheme is the snGradSchemes entry for p, else default. Applied to
 * internal and non-processor boundary faces.
 */
void addConsistentFluxCorrection(
    nnfvcc::SurfaceField<scalar>& phiHbyA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& rAtU,
    const nnfvcc::VolumeField<scalar>& p,
    RunTime& runTime
);

/* @brief SIMPLEC HbyA correction: hByA -= (rAU - rAtU)*grad(p).
 *
 * grad(p) uses the gradSchemes entry for p (RunTime::gradScheme), as fvc::grad(p) and
 * updateVelocity. At convergence, combined with U = HbyA - rAtU*grad(p), this recovers
 * U = HbyA0 - rAU*grad(p), matching the plain-SIMPLE velocity corrector.
 */
void subtractConsistentHbyA(
    nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& rAtU,
    const nnfvcc::VolumeField<scalar>& p,
    RunTime& runTime
);

/* @brief The pressure equation's reciprocal diagonal: SIMPLEC's rAtU when @p consistent, else rAU.
 *
 * The `if (simple.consistent())` block of simpleFoam/pEqn.H, called after adjustPhi. SIMPLEC
 * (`consistent yes` in the SIMPLE dict) replaces rAU = 1/A by rAtU = 1/(1/rAU - H1), which
 * includes the neighbour coefficients, so the pressure needs little or no under-relaxation.
 * To keep the converged solution that of SIMPLE, phiHbyA and hByA are corrected with
 * addConsistentFluxCorrection and subtractConsistentHbyA. Without @p consistent this returns
 * rAU and leaves phiHbyA and hByA unchanged.
 */
nnfvcc::VolumeField<scalar> consistentRAtU(
    bool consistent,
    PDESolver<Vec3>& UEqn,
    const nnfvcc::VolumeField<scalar>& rAU,
    nnfvcc::SurfaceField<scalar>& phiHbyA,
    nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& p,
    RunTime& runTime
);

/* @brief Updates the face flux: phi = phiHbyA - pEqn.flux().
 *
 * pEqn.flux() includes both the orthogonal matrix-coefficient flux and the non-orthogonal
 * face flux correction stashed in the linear system. Without the correction div(phi) != 0
 * on non-orthogonal meshes. Requires an assembled pressure system that kept the correction:
 * p flux-required (mesh.setFluxRequired(p.name()), as OpenFOAM) or
 * keepFaceFluxCorrection(true). Aborts otherwise.
 */
void updateFaceVelocity(
    const nnfvcc::SurfaceField<scalar>& predictedPhi,
    const PDE<scalar>& expr,
    nnfvcc::SurfaceField<scalar>& phi
);

/* @brief Velocity corrector: U = HbyA - rAU*grad(p).
 */
void updateVelocity(
    const nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& p,
    nnfvcc::VolumeField<Vec3>& U,
    const nnfvcc::GradOperatorFactory<NeoN::Vec3>& gradPScheme
);

/* @brief Velocity corrector using the gradSchemes entry configured for @p p.
 *
 * Resolves "grad(<p.name>)" through RunTime::gradScheme, which builds and caches the
 * operator, so solvers need not construct one themselves.
 */
void updateVelocity(
    const nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& p,
    nnfvcc::VolumeField<Vec3>& U,
    RunTime& runTime
);

/* @brief Face flux from a volume vector field: phi = U·Sf.
 */
nnfvcc::SurfaceField<scalar> flux(const nnfvcc::VolumeField<Vec3>& volField);

}
