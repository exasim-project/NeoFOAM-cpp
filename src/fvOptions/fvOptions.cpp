// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#include "NeoFOAM/fvOptions/fvOptions.hpp"

#include <cmath>

#include "NeoN/core/logging.hpp"

#include "NeoFOAM/algorithms/velocityDamping.hpp"

#include "cellSetOption.H"
#include "fvOptions.H"

namespace NeoFOAM
{

namespace
{

// The cellSetOption's selected cells as a NeoN vector on exec.
NeoN::Vector<NeoN::localIdx>
selectedCells(const NeoN::Executor& exec, const Foam::fv::cellSetOption& option)
{
    const Foam::labelList& cells = option.cells();
    std::vector<NeoN::localIdx> hostCells(cells.begin(), cells.end());
    return NeoN::Vector<NeoN::localIdx>(exec, hostCells);
}

// Percent with at most 2 decimals, as fv::velocityDampingConstraint reports it.
NeoN::scalar percent(NeoN::label num, NeoN::label denom)
{
    return denom != 0 ? 1e-2 * std::round(1e4 * static_cast<NeoN::scalar>(num) / denom) : 0.0;
}

} // namespace

FvOptions::FvOptions(RunTime& rt)
{
    // the same mesh object OpenFOAM's createFvOptions.H creates
    // fv::options is both an IOdictionary and a PtrList of its options
    Foam::fv::optionList& options = Foam::fv::options::New(rt.mesh);

    for (Foam::fv::option& option : options)
    {
        const std::string type = option.type();
        auto* cellSet = dynamic_cast<Foam::fv::cellSetOption*>(&option);

        if (type != "velocityDampingConstraint" || cellSet == nullptr)
        {
            NeoN::Logging::warn(
                "fvOptions '{}' has type '{}', which NeoFOAM does not implement -- it is NOT "
                "applied (OpenFOAM would apply it).",
                std::string(option.name()),
                type
            );
            continue;
        }

        // the entries fv::velocityDampingConstraint::read takes from its coefficients
        const Foam::dictionary& coeffs = option.coeffs();
        velocityDampings_.push_back(
            {cellSet,
             coeffs.get<Foam::scalar>("UMax"),
             coeffs.getOrDefault<Foam::scalar>("C", 1.0),
             selectedCells(rt.exec, *cellSet),
             Foam::returnReduce(cellSet->cells().size(), Foam::sumOp<Foam::label>())}
        );
    }
}

void FvOptions::constrain(PDE<NeoN::Vec3>& eqn)
{
    if (velocityDampings_.empty())
    {
        return;
    }
    eqn.setPostRelaxConstraint([this](auto& ls, const auto& psi) { constrain(ls, psi); });
}

void FvOptions::constrain(
    PDE<NeoN::Vec3>::LinearSystem& ls,
    const PDE<NeoN::Vec3>::VolumeField& psi
)
{
    // as fv::optionList::constrain
    for (auto& damping : velocityDampings_)
    {
        auto& option = *damping.option;
        const Foam::label fieldi = option.applyToField(psi.name);
        if (fieldi == -1)
        {
            continue;
        }
        option.setApplied(fieldi);
        if (!option.isActive())
        {
            continue;
        }

        Foam::label nDamped = static_cast<Foam::label>(
            applyVelocityDamping(ls, psi, damping.UMax, damping.C, damping.cells)
        );
        Foam::reduce(nDamped, Foam::sumOp<Foam::label>());

        NeoN::Logging::info(
            "velocityDampingConstraint {} damped {} ({}%) of cells, with max limit {}",
            std::string(option.name()),
            nDamped,
            percent(nDamped, damping.nTotCells),
            damping.UMax
        );
    }
}

} // namespace NeoFOAM
