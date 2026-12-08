// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "common.hpp"

namespace dsl = NeoN::dsl;
namespace nnfvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

using NeoFOAM::EqualsBoundary;

extern Foam::Time* timePtr; // A single time object (parallel runtime set up by the MPI catch main)

namespace
{

Foam::scalar toFoam(NeoN::scalar v) { return v; }

Foam::vector toFoam(const NeoN::Vec3& v) { return Foam::vector(v[0], v[1], v[2]); }

double maxAbsDiff(NeoN::scalar a, NeoN::scalar b) { return std::abs(a - b); }

double maxAbsDiff(const NeoN::Vec3& a, const NeoN::Vec3& b)
{
    return std::max({std::abs(a[0] - b[0]), std::abs(a[1] - b[1]), std::abs(a[2] - b[2])});
}

}

// PDE solves update the boundary and processor values of the solved field, so the solvers
// don't call correctBoundaryConditions() after a solve. Check this for each solve path.
TEST_CASE("Distributed post-solve refresh parallel sanity")
{
    REQUIRE(Foam::Pstream::parRun());
    REQUIRE(Foam::Pstream::nProcs() == 3);
}

TEST_CASE("Distributed post-solve refresh of boundary and processor values")
{
    Foam::Time& runTime = *timePtr;
    auto [execName, exec] = GENERATE(distributedSolverExecutor());

    auto rt = nf::createAdapterRunTime(runTime, exec);
    auto& mesh = rt.mesh;
    rt.fvSchemesDict = nf::mapFvSchemes(rt.fvSchemesDict);
    auto& solverDict = rt.fvSolutionDict.subDict("solvers");
    solverDict.subDict("U") = nf::mapFvSolution(solverDict.subDict("U"));
    solverDict.subDict("p") = nf::mapFvSolution(solverDict.subDict("p"));

    auto ofU = nf::randomVectorField(runTime, mesh, "U");
    auto ofp = nf::randomScalarField(runTime, mesh, "p");
    ofp.correctBoundaryConditions();
    ofU.correctBoundaryConditions();
    auto& oldOfU = ofU.oldTime();
    oldOfU.primitiveFieldRef() = Foam::vector(0.0, 0.0, 0.0);
    oldOfU.correctBoundaryConditions();

    auto& vectorCollection = nnfvcc::VectorCollection::instance(rt.db, "VectorCollection");
    auto& nfP = nf::constructAndRegister(vectorCollection, rt, ofp, false);
    auto& nfU = nf::constructAndRegister(vectorCollection, rt, ofU);
    auto& nfOldU = nnfvcc::oldTime(nfU);
    NeoN::fill(nfOldU.internalVector(), NeoN::Vec3(0.0, 0.0, 0.0));
    nfOldU.correctBoundaryConditions();

    Foam::surfaceScalarField ofPhi(
        Foam::IOobject(
            "phi",
            runTime.timeName(),
            mesh,
            Foam::IOobject::NO_READ,
            Foam::IOobject::NO_WRITE
        ),
        Foam::fvc::flux(ofU)
    );
    Foam::surfaceScalarField ofNu(
        Foam::IOobject(
            "nu",
            runTime.timeName(),
            mesh,
            Foam::IOobject::NO_READ,
            Foam::IOobject::NO_WRITE
        ),
        mesh,
        Foam::dimensionedScalar("nu", Foam::dimensionSet(0, 2, -1, 0, 0), 0.01)
    );
    // fvSchemes has laplacian(Gamma,p)
    Foam::surfaceScalarField ofGamma(
        Foam::IOobject(
            "Gamma",
            runTime.timeName(),
            mesh,
            Foam::IOobject::NO_READ,
            Foam::IOobject::NO_WRITE
        ),
        mesh,
        Foam::dimensionedScalar("Gamma", Foam::dimless, 1.0)
    );
    auto nfPhi = nf::constructFrom(rt.exec, rt.nfMesh, ofPhi);
    auto nfNu = nf::constructFrom(rt.exec, rt.nfMesh, ofNu);
    auto nfGamma = nf::constructFrom(rt.exec, rt.nfMesh, ofGamma);

    auto makeUEqn = [&]()
    {
        return nf::PDE<NeoN::Vec3>(
            dsl::imp::ddt(nfU) + dsl::imp::div(nfPhi, nfU) - dsl::imp::laplacian(nfNu, nfU),
            nfU,
            rt
        );
    };

    // boundary values before the solve
    const auto uBndBefore = nfU.boundaryData().value().copyToHost();
    const auto pBndBefore = nfP.boundaryData().value().copyToHost();

    // copy the solved cell values to OpenFOAM, update its boundaries and compare
    auto requireRefreshed = [&](auto& nfField, const auto& ofField, const auto& bndBefore)
    {
        using OfField = std::decay_t<decltype(ofField)>;
        OfField ofExpected(Foam::word(ofField.name() + "Expected"), ofField);
        const auto cellsH = nfField.internalVector().copyToHost();
        const auto cells = cellsH.view();
        auto& ofCells = ofExpected.primitiveFieldRef();
        forAll(ofCells, celli)
        {
            ofCells[celli] = toFoam(cells[static_cast<NeoN::localIdx>(celli)]);
        }
        ofExpected.correctBoundaryConditions();

        using ValueType = std::decay_t<decltype(cells[0])>;
        if constexpr (std::is_same_v<ValueType, NeoN::scalar>)
        {
            REQUIRE_THAT(nfField.boundaryData(), EqualsBoundary(ofExpected, ApproxScalar(1e-12)));
        }
        else
        {
            REQUIRE_THAT(nfField.boundaryData(), EqualsBoundary(ofExpected, ApproxVector(1e-12)));
        }

        // make sure the boundary values changed, otherwise stale values would pass
        auto nfExpected = nf::constructFrom(rt.exec, rt.nfMesh, ofExpected);
        const auto bndAfterH = nfExpected.boundaryData().value().copyToHost();
        const auto before = bndBefore.view();
        const auto after = bndAfterH.view();
        double maxChange = 0.0;
        const auto nBnd = static_cast<NeoN::localIdx>(before.size());
        for (NeoN::localIdx i = 0; i < nBnd; ++i)
        {
            maxChange = std::max(maxChange, maxAbsDiff(after[i], before[i]));
        }
        REQUIRE(maxChange > 1e-6);
    };

    SECTION("PDE::solve() refreshes boundaries and processor halos on " + execName)
    {
        auto uEqn = makeUEqn();
        uEqn.solve();
        requireRefreshed(nfU, ofU, uBndBefore);
    }

    SECTION(
        "PDE::solve(rhs) with momentum source refreshes boundaries and processor halos on "
        + execName
    )
    {
        auto uEqn = makeUEqn();
        uEqn.solve(-1.0 * dsl::exp::grad(nfP));
        requireRefreshed(nfU, ofU, uBndBefore);
    }

    SECTION("cached nf::Solver refreshes boundaries and processor halos on " + execName)
    {
        auto uEqn = makeUEqn();
        auto uSolver = nf::Solver(nfU, rt);
        uSolver.solve(uEqn);
        requireRefreshed(nfU, ofU, uBndBefore);
    }

    SECTION(
        "cached nf::Solver with momentum source refreshes boundaries and processor halos on "
        + execName
    )
    {
        auto uEqn = makeUEqn();
        auto uSolver = nf::Solver(nfU, rt);
        uSolver.solve(uEqn, -1.0 * dsl::exp::grad(nfP));
        requireRefreshed(nfU, ofU, uBndBefore);
    }

    // same path as the pressure solve in neoIcoFoam, neoPisoFoam and neoPimpleFoam
    SECTION(
        "cached nf::Solver for a scalar pressure equation refreshes boundaries and processor "
        "halos on "
        + execName
    )
    {
        nf::PDE<NeoN::scalar> pEqn(dsl::imp::laplacian(nfGamma, nfP), nfP, rt);
        auto pSolver = nf::Solver(nfP, rt);
        pSolver.solve(pEqn);
        requireRefreshed(nfP, ofp, pBndBefore);
    }
}
