// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2025 NeoFOAM authors

#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/tokenList.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/dsl/explicit.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/surfaceBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/faceNormalGradient.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/surfaceInterpolation.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gradOperator.hpp"
#include "NeoN/linearAlgebra/matrix.hpp"

#include "NeoFOAM/algorithms/pressureVelocityCoupling.hpp"

#include <cmath>
#include "Kokkos_Core.hpp"

namespace la = NeoN::la;

namespace NeoFOAM
{

void constrainHbyA(
    const nnfvcc::VolumeField<Vec3>& u,
    const nnfvcc::VolumeField<scalar>& p,
    nnfvcc::VolumeField<Vec3>& hByA
)
{
    auto hByAin = hByA.internalVector().view();
    auto [hByABcValue, uBcValue] = views(hByA.boundaryData().value(), u.boundaryData().value());
    const auto& uBCs = u.boundaryConditions();

    for (auto patchi = 0; patchi < uBCs.size(); ++patchi)
    {
        bool assignable = uBCs[patchi].attributes().assignable;
        if (!assignable)
        {
            parallelFor(
                hByA.exec(),
                hByA.boundaryData().range(patchi),
                NEON_LAMBDA(const NeoN::sizeType bfacei) { hByABcValue[bfacei] = uBcValue[bfacei]; }
            );
        }
    }
}

namespace
{

/** @brief Add the per-component diagonal of slip/symmetry patches to rAU and HbyA.
 *
 * The momentum solve uses diag - diagCmpt[c] for component c. A has to be one scalar per cell,
 * so the component average goes into A and the rest into H (same split as OpenFOAM's
 * fvMatrix::A() and H()):
 *   A = diag - mean(diagCmpt), H_c += (diagCmpt[c] - mean) U_c
 *
 * @param hByA H / diag on entry, nullptr to correct rAU only
 */
void addDiagCmptToRAUandHbyA(
    const PDE<Vec3>& expr,
    nnfvcc::VolumeField<scalar>& rAU,
    nnfvcc::VolumeField<Vec3>* hByA
)
{
    const auto& ls = expr.linearSystem();
    if (!ls.diagCmpt() || ls.diagCmpt()->size() == 0)
    {
        return;
    }
    const auto& u = expr.getField();
    const auto [diagCV, volV, uV] =
        views(*ls.diagCmpt(), u.mesh().cellVolumes(), u.internalVector());
    auto rAUV = rAU.internalVector().view();
    const bool withH = hByA != nullptr;
    auto hByAV = withH ? hByA->internalVector().view() : NeoN::View<Vec3>();

    NeoN::parallelFor(
        expr.exec(),
        {0, static_cast<NeoN::localIdx>(rAUV.size())},
        NEON_LAMBDA(const NeoN::localIdx celli) {
            const auto dc = diagCV[celli];
            const scalar avg = (dc[0] + dc[1] + dc[2]) / scalar(3);
            const scalar aOld = volV[celli] / rAUV[celli];
            const scalar aNew = aOld - avg;
            rAUV[celli] = volV[celli] / aNew;
            if (withH)
            {
                for (int k = 0; k < 3; ++k)
                {
                    hByAV[celli][k] =
                        (hByAV[celli][k] * aOld + (dc[k] - avg) * uV[celli][k]) / aNew;
                }
            }
        },
        "addDiagCmptToRAUandHbyA"
    );
}

} // namespace

bool needReference(const nnfvcc::VolumeField<scalar>& p)
{
    bool needRef = true;
    for (const auto& bc : p.boundaryConditions())
    {
        if (bc.attributes().fixesValue)
        {
            needRef = false;
            break;
        }
    }
#ifdef NF_WITH_MPI_SUPPORT
    if (p.mesh().boundaryMesh().isDistributed())
    {
        NeoN::mpi::Environment env;
        int flag = needRef ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_LAND, env.comm());
        needRef = flag != 0;
    }
#endif
    return needRef;
}

bool adjustPhi(
    nnfvcc::SurfaceField<scalar>& phi,
    const nnfvcc::VolumeField<Vec3>& u,
    const nnfvcc::VolumeField<scalar>& p
)
{
    if (!needReference(p))
    {
        return false;
    }

    // OpenFOAM's double-precision VSMALL and SMALL, used for the same thresholds there
    constexpr scalar vSmall = 1.0e-300;
    constexpr scalar small = 1.0e-15;

    const auto exec = phi.exec();
    const auto& mesh = phi.mesh();
    auto phiB = phi.boundaryData().value().view();
    const auto phiIn = phi.internalVector().view();
    const auto& uBCs = u.boundaryConditions();

    // OpenFOAM skips coupled patches; empty patches have no faces in OpenFOAM
    auto skipped = [](const auto& bc) { return bc.name() == "processor" || bc.name() == "empty"; };
    // inletOutlet does not fix its value in NeoN, OpenFOAM tests it explicitly
    auto adjustable = [](const auto& bc)
    { return !bc.attributes().fixesValue || bc.name() == "inletOutlet"; };

    // massIn, fixedMassOut, adjustableMassOut, sum of |phi| over the internal faces
    scalar sums[4] = {0.0, 0.0, 0.0, 0.0};
    for (std::size_t patchi = 0; patchi < uBCs.size(); ++patchi)
    {
        if (skipped(uBCs[patchi]))
        {
            continue;
        }
        const auto range = phi.boundaryData().range(patchi);
        scalar in = 0.0;
        NeoN::parallelReduce(
            exec,
            range,
            NEON_LAMBDA(const NeoN::localIdx i, scalar& s) {
                if (phiB[i] < 0.0)
                {
                    s -= phiB[i];
                }
            },
            in
        );
        scalar out = 0.0;
        NeoN::parallelReduce(
            exec,
            range,
            NEON_LAMBDA(const NeoN::localIdx i, scalar& s) {
                if (phiB[i] >= 0.0)
                {
                    s += phiB[i];
                }
            },
            out
        );
        sums[0] += in;
        sums[adjustable(uBCs[patchi]) ? 2 : 1] += out;
    }
    // OpenFOAM's sum(mag(phi)) sums the internal faces only
    NeoN::parallelReduce(
        exec,
        {0, static_cast<NeoN::localIdx>(mesh.nInternalFaces())},
        NEON_LAMBDA(const NeoN::localIdx i, scalar& s) { s += Kokkos::abs(phiIn[i]); },
        sums[3]
    );
#ifdef NF_WITH_MPI_SUPPORT
    if (mesh.boundaryMesh().isDistributed())
    {
        NeoN::mpi::Environment env;
        MPI_Allreduce(MPI_IN_PLACE, sums, 4, NeoN::mpi::getType<scalar>(), MPI_SUM, env.comm());
    }
#endif
    const auto [massIn, fixedMassOut, adjustableMassOut, sumMagPhi] = sums;
    const scalar totalFlux = vSmall + sumMagPhi;

    scalar massCorr = 1.0;
    const scalar magAdjustableMassOut = std::abs(adjustableMassOut);
    if (magAdjustableMassOut > vSmall && magAdjustableMassOut / totalFlux > small)
    {
        massCorr = (massIn - fixedMassOut) / adjustableMassOut;
    }
    else if (std::abs(fixedMassOut - massIn) / totalFlux > 1e-8)
    {
        NF_ERROR_EXIT(
            "Continuity error cannot be removed by adjusting the outflow.\n"
            "Please check the velocity boundary conditions and/or run potentialFoam to "
            "initialise the outflow.\n"
            << "Total flux              : " << totalFlux << "\n"
            << "Specified mass inflow   : " << massIn << "\n"
            << "Specified mass outflow  : " << fixedMassOut << "\n"
            << "Adjustable mass outflow : " << adjustableMassOut
        );
    }

    for (std::size_t patchi = 0; patchi < uBCs.size(); ++patchi)
    {
        if (skipped(uBCs[patchi]) || !adjustable(uBCs[patchi]))
        {
            continue;
        }
        NeoN::parallelFor(
            exec,
            phi.boundaryData().range(patchi),
            NEON_LAMBDA(const NeoN::localIdx i) {
                if (phiB[i] > 0.0)
                {
                    phiB[i] *= massCorr;
                }
            }
        );
    }

    return std::abs(massIn) / totalFlux < small && std::abs(fixedMassOut) / totalFlux < small
        && std::abs(adjustableMassOut) / totalFlux < small;
}

nnfvcc::VolumeField<scalar> computeRAU(PDE<Vec3>& expr)
{
    const auto& ls = expr.assembleIfNeeded();
    const auto& mesh = expr.getField().mesh();

    auto rABCs = nnfvcc::createExtrapolatedBCs<nnfvcc::VolumeBoundary<scalar>>(mesh);
    auto rAU = nnfvcc::VolumeField<scalar>(expr.exec(), "rAU", mesh, rABCs);

    NeoN::la::scaledInverseDiag(
        ls.matrix(),
        *ls.faceToMatrixAddress().get(),
        mesh.cellVolumes(),
        rAU.internalVector()
    );
    addDiagCmptToRAUandHbyA(expr, rAU, nullptr);
    rAU.correctBoundaryConditions();
    return rAU;
}

nnfvcc::VolumeField<scalar> computeRAU(PDE<Vec3>& expr, Solver<Vec3>& solver)
{
    return computeRAU(solver.bind(expr));
}

std::tuple<nnfvcc::VolumeField<scalar>, nnfvcc::VolumeField<Vec3>>
computeRAUandHByA(PDE<Vec3>& expr, Solver<Vec3>& solver)
{
    return computeRAUandHByA(solver.bind(expr));
}

std::tuple<nnfvcc::VolumeField<scalar>, nnfvcc::VolumeField<Vec3>> computeRAUandHByA(PDE<Vec3>& expr
)
{
    const auto& ls = expr.assembleIfNeeded();
    const auto& u = expr.getField();
    const auto& mesh = u.mesh();

    auto rABCs = nnfvcc::createExtrapolatedBCs<nnfvcc::VolumeBoundary<scalar>>(mesh);
    auto rAU = nnfvcc::VolumeField<scalar>(expr.exec(), "rAU", mesh, rABCs);

    auto hByABCs = nnfvcc::createExtrapolatedBCs<nnfvcc::VolumeBoundary<Vec3>>(mesh);
    auto hByA = nnfvcc::VolumeField<Vec3>(expr.exec(), "HbyA", mesh, hByABCs);

    NeoN::la::scaledInvDiagNegLUx(
        ls.matrix(),
        u.internalVector(),
        ls.rhs(),
        mesh.cellVolumes(),
        rAU.internalVector(),
        hByA.internalVector()
    );

    // Subtract processor ghost-cell contributions missing from the CSR pass above.
    // The CSR matrix only contains internal-face off-diagonals; proc ghost coupling lives in
    // offDiagonalMatrix (indexed by proc face, 0..nProcFaces-1).  Owner cell index comes from
    // the mesh topology (boundaryMesh().faceOwners() at the proc-face tail), NOT from the
    // offDiagonalMatrix sparsity which is never populated with cell indices.
    const auto nProcFaces = mesh.nProcBoundaryFaces();
    if (nProcFaces > 0)
    {
        const auto nBoundaryFaces = mesh.nBoundaryFaces();
        const auto nlValues = ls.offDiagonalMatrix().values().view();
        const auto bfOwners = mesh.boundaryMesh().faceOwners().view();
        const auto uGhostV = u.boundaryData().value().view();
        const auto rAUV = rAU.internalVector().view();
        const auto volV = mesh.cellVolumes().view();
        auto hByAV = hByA.internalVector().view();
        const auto rowOrderV = mesh.boundaryMesh().getRowOrderWriteIndex().view();

        NeoN::parallelFor(
            expr.exec(),
            {0, nProcFaces},
            NEON_LAMBDA(const NeoN::localIdx procFacei) {
                auto own = static_cast<std::size_t>(bfOwners[nBoundaryFaces + procFacei]);
                // scalar off-diagonal coupling (segregated vector-solve form): the single
                // coefficient applies to every velocity component. The future coupled Vec3
                // matrix path would index coeff per component (coeff[0..2]).
                // nlValues are stored in row-sorted order; use rowOrderV to map original
                // proc-face index to its sorted position.
                auto coeff = nlValues[rowOrderV[procFacei]];
                auto uG = uGhostV[nBoundaryFaces + procFacei];
                auto scale = rAUV[own] / volV[own];
                Kokkos::atomic_sub(&hByAV[own][0], coeff * uG[0] * scale);
                Kokkos::atomic_sub(&hByAV[own][1], coeff * uG[1] * scale);
                Kokkos::atomic_sub(&hByAV[own][2], coeff * uG[2] * scale);
            },
            "computeHbyAProcBoundary"
        );
    }

    // needs the complete H, so after the processor faces
    addDiagCmptToRAUandHbyA(expr, rAU, &hByA);

    rAU.correctBoundaryConditions();
    hByA.correctBoundaryConditions();
    return {rAU, hByA};
}


nnfvcc::VolumeField<scalar>
computeRAtU(PDESolver<Vec3>& expr, const nnfvcc::VolumeField<scalar>& rAU)
{
    const auto& ls = expr.assembleIfNeeded();
    const auto& u = expr.getField();
    const auto& mesh = u.mesh();

    auto rAtUBCs = nnfvcc::createExtrapolatedBCs<nnfvcc::VolumeBoundary<scalar>>(mesh);
    auto rAtU = nnfvcc::VolumeField<scalar>(expr.exec(), "rAtU", mesh, rAtUBCs);

    const auto nRows = ls.matrix().nRows();

    // sumOff[cell] accumulates off-diagonal row coefficients; used below to form
    // rAtU = 1/(1/rAU + sumOff/V).
    auto sumOff = NeoN::Vector<scalar>(expr.exec(), nRows, scalar(0));

    const auto [rowOffsV, colIdxV, matrixV] = views(
        ls.matrix().sparsity()->rowOffs(),
        ls.matrix().sparsity()->colIdxs(),
        ls.matrix().values()
    );
    auto sumOffV = sumOff.view();

    NeoN::parallelFor(
        expr.exec(),
        {0, nRows},
        NEON_LAMBDA(const NeoN::localIdx rowi) {
            scalar s = scalar(0);
            for (auto i = rowOffsV[rowi]; i < rowOffsV[rowi + 1]; i++)
            {
                if (colIdxV[i] != rowi) s += matrixV[i];
            }
            sumOffV[rowi] = s;
        },
        "computeRAtUSumOffDiag"
    );

    // Processor ghost-cell coupling lives in offDiagonalMatrix (indexed per proc face),
    // not in the CSR sparsity. Fold it into the owner row's off-diagonal sum exactly as
    // computeRAUandHByA treats the same coupling for HbyA.
    const auto nProcFaces = mesh.nProcBoundaryFaces();
    if (nProcFaces > 0)
    {
        const auto nBoundaryFaces = mesh.nBoundaryFaces();
        const auto nlValues = ls.offDiagonalMatrix().values().view();
        const auto bfOwners = mesh.boundaryMesh().faceOwners().view();
        const auto rowOrderV = mesh.boundaryMesh().getRowOrderWriteIndex().view();

        NeoN::parallelFor(
            expr.exec(),
            {0, nProcFaces},
            NEON_LAMBDA(const NeoN::localIdx procFacei) {
                auto own = static_cast<std::size_t>(bfOwners[nBoundaryFaces + procFacei]);
                auto coeff = nlValues[rowOrderV[procFacei]];
                Kokkos::atomic_add(&sumOffV[own], coeff);
            },
            "computeRAtUProcBoundary"
        );
    }

    const auto volV = mesh.cellVolumes().view();
    const auto rAUV = rAU.internalVector().view();
    auto rAtUV = rAtU.internalVector().view();

    NeoN::parallelFor(
        expr.exec(),
        {0, nRows},
        NEON_LAMBDA(const NeoN::localIdx rowi) {
            const scalar denom = scalar(1) / rAUV[rowi] + sumOffV[rowi] / volV[rowi];
            rAtUV[rowi] = scalar(1) / denom;
        },
        "computeRAtUFinalize"
    );

    rAtU.correctBoundaryConditions();
    return rAtU;
}


namespace
{

/* @brief The snGradSchemes entry for fieldName, mirroring fvc::snGrad's lookup. */
NeoN::Input readSnGradScheme(const NeoN::Dictionary& fvSchemes, const std::string& fieldName)
{
    if (fvSchemes.contains("snGradSchemes"))
    {
        const NeoN::Dictionary& snGradSchemes = fvSchemes.subDict("snGradSchemes");
        // Unlike gradSchemes, snGradSchemes falls through to "default" in OpenFOAM, and
        // cases usually only set that. A multi-word scheme ("limited corrected 0.33")
        // converts to a TokenList, a single-word one ("corrected") to a plain string.
        for (const std::string& key : {"snGrad(" + fieldName + ")", std::string("default")})
        {
            if (snGradSchemes.isType<NeoN::TokenList>(key))
            {
                return snGradSchemes.get<NeoN::TokenList>(key);
            }
            if (snGradSchemes.isType<std::string>(key))
            {
                return NeoN::TokenList({snGradSchemes.get<std::string>(key)});
            }
        }
    }
    return NeoN::TokenList({std::string("corrected")});
}

} // namespace

void addConsistentFluxCorrection(
    nnfvcc::SurfaceField<scalar>& phiHbyA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& rAtU,
    const nnfvcc::VolumeField<scalar>& p,
    RunTime& runTime
)
{
    const auto exec = phiHbyA.exec();
    const auto& mesh = phiHbyA.mesh();

    auto drAUBCs = nnfvcc::createExtrapolatedBCs<nnfvcc::VolumeBoundary<scalar>>(mesh);
    auto drAU = nnfvcc::VolumeField<scalar>(exec, "drAU", mesh, drAUBCs);
    {
        const auto [iRAtU, iRAU] = views(rAtU.internalVector(), rAU.internalVector());
        drAU.internalVector().apply(NEON_LAMBDA(const std::size_t celli) {
            return iRAtU[celli] - iRAU[celli];
        });
    }
    drAU.correctBoundaryConditions();

    // fvc::interpolate(rAtU() - rAU): the interpolationSchemes default, as no entry names
    // OpenFOAM's expression
    auto drAUf = interpolate(runTime, drAU);

    auto sng = nnfvcc::FaceNormalGradient<scalar>(
        exec,
        mesh,
        readSnGradScheme(runTime.fvSchemesDict, p.name)
    );
    auto snGradP = sng.faceNormalGrad(p);

    const auto nInternalFaces = mesh.nInternalFaces();
    {
        const auto [df, sg, magSf] =
            views(drAUf.internalVector(), snGradP.internalVector(), mesh.faceAreas());
        auto phiV = phiHbyA.internalVector().view();
        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const NeoN::localIdx facei) {
                phiV[facei] += df[facei] * sg[facei] * magSf[facei];
            },
            "addConsistentFluxInternal"
        );
    }

    // Regular boundary faces (processor faces excluded: their interpolated drAU is not
    // populated here, and updateFaceVelocity reconstructs the proc-face flux separately).
    {
        const auto [dfB, sgB, magSfB] = views(
            drAUf.boundaryData().value(),
            snGradP.boundaryData().value(),
            mesh.boundaryMesh().faceAreas()
        );
        auto phiB = phiHbyA.boundaryData().value().view();
        NeoN::parallelFor(
            exec,
            {0, mesh.nBoundaryFaces()},
            NEON_LAMBDA(const NeoN::localIdx bfacei) {
                phiB[bfacei] += dfB[bfacei] * sgB[bfacei] * magSfB[bfacei];
            },
            "addConsistentFluxBoundary"
        );
    }
}


void subtractConsistentHbyA(
    nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& rAtU,
    const nnfvcc::VolumeField<scalar>& p,
    RunTime& runTime
)
{
    // fvc::grad(p): the configured gradSchemes entry, as updateVelocity
    auto gradP = gradScheme(runTime, "grad(" + p.name + ")").grad(p, NeoN::dsl::Coeff {});
    const auto [iHbyA, iRAU, iRAtU, iGradP] = views(
        hByA.internalVector(),
        rAU.internalVector(),
        rAtU.internalVector(),
        gradP.internalVector()
    );
    hByA.internalVector().apply(NEON_LAMBDA(const std::size_t celli) {
        return iHbyA[celli] - (iRAU[celli] - iRAtU[celli]) * iGradP[celli];
    });
    hByA.correctBoundaryConditions();
}


nnfvcc::VolumeField<scalar> consistentRAtU(
    bool consistent,
    PDESolver<Vec3>& UEqn,
    const nnfvcc::VolumeField<scalar>& rAU,
    nnfvcc::SurfaceField<scalar>& phiHbyA,
    nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& p,
    RunTime& runTime
)
{
    if (!consistent)
    {
        return rAU;
    }
    auto rAtU = computeRAtU(UEqn, rAU);
    addConsistentFluxCorrection(phiHbyA, rAU, rAtU, p, runTime);
    subtractConsistentHbyA(hByA, rAU, rAtU, p, runTime);
    return rAtU;
}


void updateFaceVelocity(
    const nnfvcc::SurfaceField<scalar>& predictedPhi,
    const PDE<scalar>& expr,
    nnfvcc::SurfaceField<scalar>& phi
)
{
    const auto& mesh = phi.mesh();
    const auto& p = expr.getField();
    const auto nInternalFaces = mesh.nInternalFaces();
    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto exec = phi.exec();
    const auto [owner, neighbour, internalP] =
        views(mesh.faceOwners(), mesh.faceNeighbors(), p.internalVector());

    const auto& ls = expr.linearSystem();
    // without the kept correction phi would silently miss it on non-orthogonal meshes
    NF_ASSERT(
        ls.keepFaceFluxCorrection(),
        "updateFaceVelocity: the system of " << p.name
                                             << " drops the faceFluxCorrection; call "
                                                "mesh.setFluxRequired(\""
                                             << p.name << "\") as OpenFOAM's createFields"
    );
    const auto rowPtrs = ls.matrix().sparsity()->rowOffs().view();
    const auto neiOffs = ls.faceToMatrixAddress()->neighbourOffset().view();
    const auto ownOffs = ls.faceToMatrixAddress()->ownerOffset().view();
    auto values = ls.matrix().values().view();
    auto [iPhi, iPredPhi] = views(phi.internalVector(), predictedPhi.internalVector());

    // Deferred non-orthogonal correction flux (OpenFOAM fvMatrix::faceFluxCorrectionPtr_).
    // The Laplacian assembly stashed the exact per-face correction it deferred to the RHS — using
    // the field as it stood at assembly time — so adding it back here gives
    // pEqn.flux() = orthogonal matrix-coefficient flux + faceFluxCorrection and div(phi) closes on
    // non-orthogonal meshes. Reusing the stored value (rather than recomputing from the post-solve
    // p) is what makes the closure exact, and avoids an extra snGrad evaluation. Null pointer ⇒
    // orthogonal / uncorrected scheme ⇒ no correction.
    const auto nProcFaces = mesh.nProcBoundaryFaces();
    const auto& ffcPtr = ls.faceFluxCorrection();
    // internal faces, optionally followed by the proc faces
    const bool hasProcCorrection =
        (ffcPtr != nullptr) && (ffcPtr->size() == nInternalFaces + nProcFaces);
    const bool hasCorrection =
        hasProcCorrection || ((ffcPtr != nullptr) && (ffcPtr->size() == nInternalFaces));
    NeoN::Vector<scalar> noCorrection(exec, 0);
    const auto ffc = hasCorrection ? ffcPtr->view() : noCorrection.view();

    // TODO add to NEON
    NeoN::parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const NeoN::sizeType facei) {
            auto own = static_cast<std::size_t>(owner[facei]);
            auto nei = static_cast<std::size_t>(neighbour[facei]);

            auto rowNeiStart = rowPtrs[nei];
            auto rowOwnStart = rowPtrs[own];

            auto upper = values[rowNeiStart + neiOffs[facei]];
            auto lower = values[rowOwnStart + ownOffs[facei]];

            scalar corrFlux = hasCorrection ? ffc[facei] : scalar(0);
            iPhi[facei] =
                iPredPhi[facei] - (upper * internalP[nei] - lower * internalP[own]) - corrFlux;
        }
    );

    auto [bvalue, bPredValue, faceCells] = views(
        phi.boundaryData().value(),
        predictedPhi.boundaryData().value(),
        mesh.boundaryMesh().faceOwners()
    );

    const auto [mValue, rhsValue] = views(ls.boundaryMatrix(), ls.boundaryRhs());

    NeoN::parallelFor(
        exec,
        {0, static_cast<NeoN::sizeType>(mesh.nBoundaryFaces())},
        NEON_LAMBDA(const NeoN::sizeType bfacei) {
            scalar bflux =
                (rhsValue[bfacei] - mValue.values[bfacei] * internalP[faceCells[bfacei]]);
            bvalue[bfacei] = bPredValue[bfacei] - bflux;
        }
    );

    // Processor-boundary faces: proc patch sits at the tail of boundaryData().value()
    // starting at index nBoundaryFaces. Indexed directly as [0, nProcFaces) to stay
    // within the boundary-data buffer (phi.internalVector() only covers internal faces).
    if (nProcFaces > 0)
    {
        const auto nlValues = ls.offDiagonalMatrix().values().view();
        const auto pBoundV = p.boundaryData().value().view();
        const auto rowOrderV = mesh.boundaryMesh().getRowOrderWriteIndex().view();

        NeoN::parallelFor(
            exec,
            {0, nProcFaces},
            NEON_LAMBDA(const NeoN::sizeType procFacei) {
                auto bfacei = nBoundaryFaces + procFacei;
                auto own = static_cast<std::size_t>(faceCells[bfacei]);
                auto coupling = nlValues[rowOrderV[procFacei]];
                auto pGhost = pBoundV[bfacei];
                scalar pflux = coupling * (pGhost - internalP[own]);
                scalar corrFlux = hasProcCorrection ? ffc[nInternalFaces + procFacei] : scalar(0);
                bvalue[bfacei] = bPredValue[bfacei] - pflux - corrFlux;
            }
        );
    }
}

void updateVelocity(
    const nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& p,
    nnfvcc::VolumeField<Vec3>& u,
    const nnfvcc::GradOperatorFactory<NeoN::Vec3>& gradPScheme
)
{
    // grad(p) for the velocity reconstruction honours the configured gradSchemes
    // entry for grad(p) (e.g. cellLimited).
    auto gradP = gradPScheme.grad(p, NeoN::dsl::Coeff {});
    auto [iHbyA, iRAU, iGradP] =
        views(hByA.internalVector(), rAU.internalVector(), gradP.internalVector());

    u.internalVector().apply(NEON_LAMBDA(const std::size_t celli) {
        return iHbyA[celli] - iRAU[celli] * iGradP[celli];
    });
}

void updateVelocity(
    const nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& p,
    nnfvcc::VolumeField<Vec3>& u,
    RunTime& runTime
)
{
    updateVelocity(hByA, rAU, p, u, gradScheme(runTime, "grad(" + p.name + ")"));
}

nnfvcc::SurfaceField<scalar> flux(const nnfvcc::VolumeField<Vec3>& volField)
{
    const auto exec = volField.exec();

    const auto& mesh = volField.mesh();
    const auto nInternalFaces = mesh.nInternalFaces();
    const auto nBoundaryFaces = mesh.boundaryMesh().nBoundaryFaces();
    NeoN::Input input = NeoN::TokenList({std::string("linear")});
    auto linear = nnfvcc::SurfaceInterpolation<Vec3>(exec, mesh, input);
    const auto weight = linear.weight(volField);

    auto surfaceBCs = nnfvcc::createCalculatedBCs<nnfvcc::SurfaceBoundary<scalar>>(mesh);
    auto faceFlux = nnfvcc::SurfaceField<scalar>(exec, "out", mesh, surfaceBCs);

    NeoN::fill(faceFlux.internalVector(), NeoN::zero<scalar>());
    NeoN::fill(faceFlux.boundaryData().value(), NeoN::zero<scalar>());
    const auto [owner, neighbour, weightIn, faceNormals, volFieldIn, volFieldBc, bSf] = views(
        mesh.faceOwners(),
        mesh.faceNeighbors(),
        weight.internalVector(),
        mesh.faceNormals(),
        volField.internalVector(),
        volField.boundaryData().value(),
        mesh.boundaryMesh().faceNormals()
    );

    auto [faceFluxIn, bvalue] = views(faceFlux.internalVector(), faceFlux.boundaryData().value());

    NeoN::parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const NeoN::sizeType facei) {
            auto own = static_cast<std::size_t>(owner[facei]);
            auto nei = static_cast<std::size_t>(neighbour[facei]);

            faceFluxIn[facei] =
                faceNormals[facei]
                & (weightIn[facei] * (volFieldIn[own] - volFieldIn[nei]) + volFieldIn[nei]);
        }
    );

    NeoN::parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const NeoN::sizeType faceBCI) {
            bvalue[faceBCI] = bSf[faceBCI] & volFieldBc[faceBCI];
        }
    );

    // Processor-boundary faces.
    // faceBCI = nBoundaryFaces + proci -> proc tail of boundaryData().value()
    const auto nProcFaces = mesh.nProcBoundaryFaces();
    const auto procFaceCells = mesh.boundaryMesh().faceOwners().view();
    const auto bndWeights = mesh.boundaryMesh().weights().view();

    NeoN::parallelFor(
        exec,
        {0, nProcFaces},
        NEON_LAMBDA(const NeoN::sizeType proci) {
            auto faceBCI = static_cast<NeoN::sizeType>(nBoundaryFaces) + proci;
            auto own = static_cast<std::size_t>(procFaceCells[faceBCI]);
            auto w = bndWeights[faceBCI];
            auto faceVal = w * (volFieldIn[own] - volFieldBc[faceBCI]) + volFieldBc[faceBCI];
            bvalue[faceBCI] = bSf[faceBCI] & faceVal;
        }
    );

    return faceFlux;
}

}
