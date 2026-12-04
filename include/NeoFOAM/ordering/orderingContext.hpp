// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#pragma once

#include "NeoN/NeoN.hpp"
#include "NeoFOAM/ordering/graph/csrGraph.hpp"

namespace NeoFOAM::ordering
{
/**
 * @brief Provides mesh-derived information required by ordering algorithms.
 *
 * OrderingContext acts as a read-only interface between NeoN::UnstructuredMesh
 * and the ordering algorithms. It provides access to the number of cells,
 * cell-center coordinates, and the cell adjacency graph.
 *
 * The context does not own the mesh. It stores a non-owning reference to the
 * source mesh, which must remain valid throughout the lifetime of the context.
 *
 * Cell-center coordinates are explicitly copied to host memory when requested.
 * The context does not modify the source mesh or compute permutations.
 *
 * @note The source mesh must not be modified while the context is in use.
 *
 * @note The caller is responsible for ensuring that any returned data remains
 *       valid for the duration of its use.
 *
 * @see CSRGraph
 */
class OrderingContext
{
public:

    /**
     * @brief Constructs an ordering context for the given mesh.
     *
     * @param mesh Source mesh from which ordering information is obtained.
     *
     * @note The context does not take ownership of the mesh. The mesh must
     *       outlive the context.
     */
    explicit OrderingContext(const NeoN::UnstructuredMesh& mesh)
        : mesh_(mesh)
    {}


    /**
     * @brief Returns the number of cells in the source mesh.
     *
     * @return Number of mesh cells.
     */
    [[nodiscard]] NeoN::sizeType nCells() const noexcept { return mesh_.nCells(); }


    /**
     * @brief Returns the cell-center coordinates in host memory.
     *
     * Copies the cell-center coordinates from the source mesh to host memory.
     *
     * @return Host-resident cell-center coordinates.
     *
     * @note Calling this method may involve a device-to-host data transfer,
     *       depending on the memory space of the source data.
     */
    [[nodiscard]] NeoN::vectorVector cellCenters() const
    {
        return mesh_.cellCenters().copyToHost();
    }


    /**
     * @brief Constructs and returns the cell adjacency graph.
     *
     * The graph represents mesh cells as vertices, with an undirected edge
     * between two vertices when the corresponding cells share an internal face.
     *
     * @return Cell adjacency graph in CSR representation.
     *
     * @note The returned graph is independent of the source mesh and is owned
     *       by the caller.
     */
    [[nodiscard]] CSRGraph cellGraph() const;

private:

    const NeoN::UnstructuredMesh& mesh_;
};

} // namespace NeoFOAM::ordering
