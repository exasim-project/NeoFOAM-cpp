// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2023 NeoFOAM authors

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main

#include "common.hpp"
#include "constrainHbyA.H"

namespace fvc = Foam::fvc;
namespace fvm = Foam::fvm;

namespace dsl = NeoN::dsl;
namespace nnfvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

extern Foam::Time* timePtr; // A single time object

TEST_CASE("Distributed UnstructuredMesh")
{
    SECTION("Parallel sanity check")
    {
        REQUIRE(Foam::Pstream::parRun());
        REQUIRE(Foam::Pstream::nProcs() == 3);
    }

    float epsilon = 1e-32;
    Foam::Time& runTime = *timePtr;
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto rt = nf::createAdapterRunTime(runTime, exec);
    auto& mesh = rt.mesh;

    const bool patches = rt.nfMesh.processorBoundaryMode() == NeoN::ProcessorBoundaryMode::patches;
    const auto& bMesh = rt.nfMesh.boundaryMesh();
    const auto& procPatches = rt.nfMesh.procPatches();

    SECTION("Parallel mesh sanity check")
    {
        REQUIRE(rt.nfMesh.nCells() == 9);
        REQUIRE(rt.nfMesh.isDistributed());
    }
    // the processor faces are internal faces with ghost cells, or processor patches after the
    // physical patches
    SECTION_IF(rt.mpiEnvironment.rank() == 1, "Correct boundary Mesh on rank 1")
    {
        REQUIRE(bMesh.nBoundaries() == (patches ? 5 : 3));
        REQUIRE(bMesh.nProcBoundaryPatches() == (patches ? 2 : 0));
        REQUIRE(bMesh.nBoundaryFaces() == 12);
        REQUIRE(rt.nfMesh.nProcBoundaryFaces() == (patches ? 18 : 0));
        REQUIRE(rt.nfMesh.nProcFaces() == (patches ? 0 : 18));
        REQUIRE(procPatches.neighbourRank == std::vector<NeoN::localIdx> {0, 2});
    }
    SECTION_IF(rt.mpiEnvironment.rank() != 1, "Correct boundaryMesh on !rank 1")
    {
        REQUIRE(bMesh.nBoundaries() == (patches ? 4 : 3));
        REQUIRE(bMesh.nProcBoundaryPatches() == (patches ? 1 : 0));
        REQUIRE(bMesh.nBoundaryFaces() == 21);
        REQUIRE(rt.nfMesh.nProcBoundaryFaces() == (patches ? 9 : 0));
        REQUIRE(rt.nfMesh.nProcFaces() == (patches ? 0 : 9));
        REQUIRE(procPatches.neighbourRank == std::vector<NeoN::localIdx> {1});
    }
}
