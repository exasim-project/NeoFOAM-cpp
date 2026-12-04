// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
#pragma once

#include <string>
#include <vector>

#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"

#include "NeoFOAM/datastructures/pde.hpp"
#include "NeoFOAM/datastructures/runTime.hpp"

namespace Foam::fv
{
class options;
class cellSetOption;
}

namespace NeoFOAM
{

/**
 * @brief NeoFOAM's counterpart of OpenFOAM's fvOptions (`#include "createFvOptions.H"`).
 *
 * Reads the case's fvOptions with OpenFOAM's own fv::options, so the file lookup
 * (constant/fvOptions, else system/fvOptions), the cell selection (all, cellZone, cellSet,
 * points, geometric, ...), the time window (timeStart, duration), `active` and the fields an
 * option applies to are OpenFOAM's. Options of a supported type are applied to NeoN equations;
 * the others are reported at construction as not applied.
 *
 * Supported: velocityDampingConstraint (constrain, see applyVelocityDamping).
 *
 * Use it as OpenFOAM's solvers use fvOptions:
 * @code
 * nf::FvOptions fvOptions(rt);
 * ...
 * UEqn.relax();
 * fvOptions.constrain(UEqn);
 * @endcode
 */
class FvOptions
{
public:

    explicit FvOptions(RunTime& rt);

    /**
     * @brief As OpenFOAM's `fvOptions.constrain(eqn)`: the options that apply to the
     * equation's field and are active constrain its system after relaxation.
     *
     * Registers the constraint with PDE::setPostRelaxConstraint, so it runs when the equation
     * is assembled and relaxed (by its solve or by computeRAUandHByA); the field name and
     * whether an option is active are checked then. Call it after `eqn.relax()`, like
     * OpenFOAM. Replaces a post-relaxation constraint set before.
     */
    void constrain(PDE<NeoN::Vec3>& eqn);

    /** @brief The number of options of a supported type. */
    [[nodiscard]] std::size_t size() const { return velocityDampings_.size(); }

private:

    struct VelocityDamping
    {
        Foam::fv::cellSetOption* option;
        NeoN::scalar UMax;
        NeoN::scalar C;
        // the option's selected cells, on the executor
        NeoN::Vector<NeoN::localIdx> cells;
        // number of selected cells on all ranks, for the report
        NeoN::label nTotCells;
    };

    void constrain(PDE<NeoN::Vec3>::LinearSystem& ls, const PDE<NeoN::Vec3>::VolumeField& psi);

    std::vector<VelocityDamping> velocityDampings_;
};

} // namespace NeoFOAM
