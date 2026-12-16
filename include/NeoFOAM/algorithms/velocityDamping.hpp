// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
#pragma once

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"

#include <type_traits>

namespace NeoFOAM
{

/**
 * @brief Port of OpenFOAM's fv::velocityDampingConstraint (fvOptions).
 *
 * Applied by NeoFOAM::FvOptions (NeoFOAM/fvOptions/fvOptions.hpp) for a case that ships e.g.
 *
 *     velocityDamping { type velocityDampingConstraint; selectionMode all; UMax 300; }
 *
 * in constant/ or system/fvOptions. On the occDrivAer cold start this is not cosmetic: the
 * reference run damps 12 cells on iteration 1 (and none of the remaining 3999), i.e. it is
 * exactly the startup safety net that keeps the initial transient bounded.
 *
 * Faithful to upstream `addDamping` (velocityDampingConstraint.C), which is a
 * DIAGONAL-ONLY constraint -- there is no source/rhs contribution:
 *
 *     scale = cbrt(V_c)^2
 *     diag[c] += C * scale * (|U_c| - UMax)      for cells with |U_c| > UMax
 *
 * The comment upstream explains the scaling: the added term is deltaU/deltaT
 * with a local time scale deltaT = cbrt(V)/U, and since the diagonal is
 * manipulated directly it is multiplied by the cell volume, leaving V^(2/3).
 * Boosting the diagonal without a matching source drags the offending cells'
 * velocity back toward zero; it is a constraint, not a conservative term, and
 * it vanishes from the converged solution once no cell exceeds UMax.
 *
 * Applied to the ALREADY RELAXED system, matching simpleFoam's ordering
 * (`UEqn.relax(); fvOptions.constrain(UEqn);`) -- see PDE::setPostRelaxConstraint.
 *
 * @param ls    The assembled (and relaxed) linear system; its diagonal is modified in place.
 * @param U     The velocity field whose current internal values decide which cells are damped.
 * @param UMax  Velocity magnitude above which damping engages.
 * @param c     Upstream's `C` coefficient (default 1, as in fv::velocityDampingConstraint).
 * @param cells The selected cells (fv::cellSetOption::cells()), all cells for `selectionMode all`.
 * @return Number of cells damped on THIS rank (caller reduces across ranks for reporting).
 */
template<typename LinearSystemType, typename VolumeFieldType>
NeoN::label applyVelocityDamping(
    LinearSystemType& ls,
    const VolumeFieldType& U,
    NeoN::scalar UMax,
    NeoN::scalar c,
    const NeoN::Vector<NeoN::localIdx>& cells
)
{
    // The segregated momentum system (PDE<Vec3>) has scalar coefficients; a coupled Vec3
    // matrix would need the boost on every diagonal component.
    static_assert(
        std::is_same_v<
            std::remove_cv_t<std::remove_reference_t<decltype(ls.matrix().values().view()[0])>>,
            NeoN::scalar>,
        "applyVelocityDamping expects a scalar-coefficient (segregated) linear system"
    );

    auto lsView = ls.view();
    auto& matrix = lsView.matrix;
    // Same addressing the relaxation kernel uses: diagIdx(celli) maps a cell to
    // its diagonal slot in the CSR values array.
    const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());
    const auto uV = U.internalVector().view();
    const auto volV = U.mesh().cellVolumes().view();
    const auto cellsV = cells.view();

    const auto nSelected = static_cast<NeoN::localIdx>(cellsV.size());

    NeoN::label nDamped = 0;
    NeoN::parallelReduce(
        U.exec(),
        {0, nSelected},
        NEON_LAMBDA(const NeoN::localIdx i, NeoN::label& count) {
            const NeoN::localIdx celli = cellsV[i];
            const NeoN::scalar magU = NeoN::mag(uV[celli]);
            if (magU > UMax)
            {
                // scale = sqr(cbrt(V)) -- V^(2/3), not V.
                const NeoN::scalar cbrtV = Kokkos::cbrt(volV[celli]);
                matrix.values[ma.diagIdx(celli)] += c * cbrtV * cbrtV * (magU - UMax);
                ++count;
            }
        },
        nDamped
    );

    return nDamped;
}

/** @brief applyVelocityDamping on all cells, as for `selectionMode all`. */
template<typename LinearSystemType, typename VolumeFieldType>
NeoN::label applyVelocityDamping(
    LinearSystemType& ls,
    const VolumeFieldType& U,
    NeoN::scalar UMax,
    NeoN::scalar c = 1.0
)
{
    const auto nCells = static_cast<NeoN::localIdx>(U.internalVector().size());
    NeoN::Vector<NeoN::localIdx> cells(U.exec(), nCells);
    auto cellsV = cells.view();
    NeoN::parallelFor(
        U.exec(),
        {0, nCells},
        NEON_LAMBDA(const NeoN::localIdx i) { cellsV[i] = i; }
    );
    return applyVelocityDamping(ls, U, UMax, c, cells);
}

} // namespace NeoFOAM
