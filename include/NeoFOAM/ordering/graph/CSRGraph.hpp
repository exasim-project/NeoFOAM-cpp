// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#pragma once

#include "NeoN/NeoN.hpp"

namespace NeoFOAM::ordering
{
class CSRGraph
{
public:
        [[nodiscard]] NeoN::sizeType nVertices() const noexcept;

        [[nodiscard]] NeoN::sizeType nEdges() const noexcept;

        [[nodiscard]] std::span<const NeoN::localIdx> rowOffsets() const noexcept;

        [[nodiscard]] std::span<const NeoN::localIdx> columnIndices() const noexcept;
private:
    // Internal storage for the graph representation
}
} // namespace NeoFOAM::ordering