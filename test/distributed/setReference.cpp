// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main

#include <cmath>

#include "common.hpp"

#include "labelIOList.H"

#include "NeoFOAM/compatibility/setRefCell.hpp"

namespace dsl = NeoN::dsl;
namespace nnfvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

using NeoFOAM::EqualsInternal;

extern Foam::Time* timePtr; // A single time object (parallel runtime set up by the MPI catch main)

// A reference cell owned by a rank other than the master must be pinned on that rank. T is
// zero-gradient everywhere and starts uniform (so the explicit non-orthogonal correction
// vanishes): laplacian(T) = 0 then has a solution only up to a constant, and pinned to 1.5 in one
// cell the solution is 1.5 everywhere. Without the pin (e.g. a reference applied on the master
// rank only) the rhs stays zero and the solve stays at 0. The rhs is checked on the owning rank
// and the solution against OpenFOAM's fvMatrix::setReference on every rank. The diagonals are
// not compared: OpenFOAM keeps the processor-face coefficients out of fvMatrix::diag().
TEST_CASE("Distributed setReference parallel sanity")
{
    REQUIRE(Foam::Pstream::parRun());
    REQUIRE(Foam::Pstream::nProcs() == 3);
}

TEST_CASE("Distributed setReference pins a cell owned by a non-master rank")
{
    Foam::Time& runTime = *timePtr;
    auto [execName, exec] = GENERATE(distributedSolverExecutor());

    auto rt = nf::createAdapterRunTime(runTime, exec);
    auto& mesh = rt.mesh;
    rt.fvSchemesDict = nf::mapFvSchemes(rt.fvSchemesDict);
    auto& solverDict = rt.fvSolutionDict.subDict("solvers");
    solverDict.subDict("T") = nf::mapFvSolution(solverDict.subDict("T"));

    auto ofT = nf::randomScalarField(runTime, mesh, "T");
    ofT.primitiveFieldRef() = 0.0;
    ofT.correctBoundaryConditions();
    REQUIRE(ofT.needReference());

    // the first cell of rank 1, as a cell of the undecomposed mesh
    const Foam::labelIOList cellProcAddressing(Foam::IOobject(
        "cellProcAddressing",
        mesh.facesInstance(),
        Foam::polyMesh::meshSubDir,
        mesh,
        Foam::IOobject::MUST_READ
    ));
    const Foam::label candidate =
        Foam::Pstream::myProcNo() == 1 && cellProcAddressing.size() ? cellProcAddressing[0] : -1;
    const Foam::label globalRefCell = Foam::returnReduce(candidate, Foam::maxOp<Foam::label>());
    REQUIRE(globalRefCell >= 0);

    Foam::dictionary dict;
    dict.add("TRefCell", globalRefCell);
    dict.add("TRefValue", 1.5);
    Foam::label refCell = -1;
    Foam::scalar refValue = 0;
    REQUIRE(nf::setRefCell(ofT, dict, refCell, refValue));
    // owned by rank 1 only
    CHECK((refCell >= 0) == (Foam::Pstream::myProcNo() == 1));

    Foam::surfaceScalarField ofGamma(
        Foam::IOobject(
            "gamma",
            runTime.timeName(),
            mesh,
            Foam::IOobject::NO_READ,
            Foam::IOobject::NO_WRITE
        ),
        mesh,
        Foam::dimensionedScalar("gamma", Foam::dimless, 1.0)
    );
    auto nfGamma = nf::constructFrom(rt.exec, rt.nfMesh, ofGamma);

    auto& vectorCollection = nnfvcc::VectorCollection::instance(rt.db, "VectorCollection");
    auto& nfT = nf::constructAndRegister(vectorCollection, rt, ofT, false);

    Foam::fvScalarMatrix ofEqn(Foam::fvm::laplacian(ofGamma, ofT));
    ofEqn.setReference(refCell, refValue);
    Foam::solve(ofEqn);

    // the pinned rhs on the owning rank, the solution against OpenFOAM's, and the solution is the
    // pinned value. CHECK per rank: a rank leaving early would hang the others in the reduction.
    auto requirePinned = [&](nf::PDE<NeoN::scalar>& eqn)
    {
        // setReference doubles the diagonal of the reference cell and adds diag * value to its
        // rhs; every other rhs entry is zero
        const auto diagH = eqn.linearSystem().matrix().diag().copyToHost();
        const auto rhsH = eqn.linearSystem().rhs().copyToHost();
        const auto diag = diagH.view();
        const auto rhs = rhsH.view();
        for (NeoN::localIdx i = 0; i < static_cast<NeoN::localIdx>(rhs.size()); ++i)
        {
            const double expected = i == refCell ? 0.5 * diag[i] * refValue : 0.0;
            CHECK(std::abs(rhs[i] - expected) < 1e-12);
        }
        CHECK_THAT(nfT, EqualsInternal(ofT, ApproxScalar(1e-8)));

        const auto cellsH = nfT.internalVector().copyToHost();
        const auto cells = cellsH.view();
        double maxDeviation = 0.0;
        for (NeoN::localIdx i = 0; i < static_cast<NeoN::localIdx>(cells.size()); ++i)
        {
            maxDeviation = std::max(maxDeviation, std::abs(cells[i] - 1.5));
        }
        REQUIRE(Foam::returnReduce(maxDeviation, Foam::maxOp<double>()) < 1e-8);
    };

    SECTION("PDE::solve() on " + execName)
    {
        nf::PDE<NeoN::scalar> eqn(dsl::imp::laplacian(nfGamma, nfT), nfT, rt);
        eqn.setReference(refCell, refValue);
        eqn.solve();
        requirePinned(eqn);
    }

    SECTION("cached nf::Solver on " + execName)
    {
        nf::PDE<NeoN::scalar> eqn(dsl::imp::laplacian(nfGamma, nfT), nfT, rt);
        eqn.setReference(refCell, refValue);
        auto solver = nf::Solver(nfT, rt);
        solver.solve(eqn);
        requirePinned(eqn);
    }
}
