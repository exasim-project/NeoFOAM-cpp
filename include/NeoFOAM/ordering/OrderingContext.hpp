// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#pragma once

#include "NeoN/NeoN.hpp"
#include "NeoFOAM/ordering/graph/CSRGraph.hpp"

namespace NeoFOAM::ordering
{
class OrderingContext
{
public:
    explicit OrderingContext(const NeoN::UnstructuredMesh& mesh);

    [[nodiscard]] NeoN::sizeType nCells() const noexcept;

    [[nodiscard]] std::vector<NeoN::Vec3> cellCenters() const;

    [[nodiscard]] CSRGraph cellGraph() const;

private:
    const NeoN::UnstructuredMesh& mesh_;
}

} // namespace NeoFOAM::ordering