// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main

#include <cmath>

#include "common.hpp"

namespace dsl = NeoN::dsl;
namespace nnfvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

using NeoFOAM::EqualsBoundary;

extern Foam::Time* timePtr;

// The post-solve boundary refresh uses the PDE's boundary context. S is inletOutlet on the inlet
// patch, where U flows in: with phi in the context the refreshed inlet faces take the inlet value
// (2), as OpenFOAM's fvMatrix::solve does; without it inletOutlet cannot tell inflow from outflow
// and keeps the cell value (zero gradient). Callers that read the boundary right after the solve
// (bound() in the turbulence models) depend on it.
TEST_CASE("Post-solve boundary refresh with a boundary context")
{
    Foam::Time& runTime = *timePtr;
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto rt = nf::createAdapterRunTime(runTime, exec);
    auto& mesh = rt.mesh;
    rt.fvSchemesDict = nf::mapFvSchemes(rt.fvSchemesDict);
    auto& solverDict = rt.fvSolutionDict.subDict("solvers");
    solverDict.subDict("S") = nf::mapFvSolution(solverDict.subDict("S"));

    Foam::volVectorField ofU(
        Foam::IOobject("U", runTime.timeName(), mesh, Foam::IOobject::MUST_READ),
        mesh
    );
    // registered as "phi": OpenFOAM's inletOutlet finds it in the object registry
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
    auto ofS = nf::randomScalarField(runTime, mesh, "S");
    ofS.oldTime().primitiveFieldRef() = 0.0;
    ofS.oldTime().correctBoundaryConditions();

    auto& vectorCollection = nnfvcc::VectorCollection::instance(rt.db, "VectorCollection");
    auto& nfS = nf::constructAndRegister(vectorCollection, rt, ofS);
    auto& nfOldS = nnfvcc::oldTime(nfS);
    NeoN::fill(nfOldS.internalVector(), NeoN::scalar(0));
    nfOldS.correctBoundaryConditions();
    auto nfU = nf::constructFrom(rt.exec, rt.nfMesh, ofU);
    auto nfPhi = nf::constructFrom(rt.exec, rt.nfMesh, ofPhi);
    auto nfGamma = nf::constructFrom(rt.exec, rt.nfMesh, ofGamma);

    nnfvcc::BoundaryContext ctx;
    ctx.insert("phi", nfPhi);
    ctx.insert("U", nfU);

    auto makeEqn = [&]() {
        return nf::PDE<NeoN::scalar>(
            dsl::imp::ddt(nfS) - dsl::imp::laplacian(nfGamma, nfS),
            nfS,
            rt
        );
    };

    const Foam::label inlet = mesh.boundaryMesh().findPatchID("inlet");
    REQUIRE(inlet >= 0);
    REQUIRE(Foam::max(ofPhi.boundaryField()[inlet]) < 0); // U flows in on every face

    // OpenFOAM's boundary for the solved cells; the inlet faces must hold the inlet value
    auto requireInletValue = [&]()
    {
        Foam::volScalarField ofExpected("SExpected", ofS);
        const auto cellsH = nfS.internalVector().copyToHost();
        const auto cells = cellsH.view();
        forAll(ofExpected, celli)
        {
            ofExpected[celli] = cells[static_cast<NeoN::localIdx>(celli)];
        }
        ofExpected.correctBoundaryConditions();
        REQUIRE(Foam::max(Foam::mag(ofExpected.boundaryField()[inlet] - 2.0)) < 1e-12);
        REQUIRE_THAT(nfS.boundaryData(), EqualsBoundary(ofExpected, ApproxScalar(1e-12)));
    };

    SECTION("PDE::solve() with the boundary context on " + execName)
    {
        auto eqn = makeEqn();
        eqn.setBoundaryContext(ctx);
        eqn.solve();
        requireInletValue();
    }

    SECTION("cached nf::Solver with the boundary context on " + execName)
    {
        auto eqn = makeEqn();
        eqn.setBoundaryContext(ctx);
        auto solver = nf::Solver(nfS, rt);
        solver.solve(eqn);
        requireInletValue();
    }

    SECTION("PDE::solve() without a boundary context keeps the cell value on " + execName)
    {
        auto eqn = makeEqn();
        eqn.solve();

        const auto inletStart = mesh.boundaryMesh()[inlet].start() - mesh.nInternalFaces();
        const auto nInletFaces = mesh.boundaryMesh()[inlet].size();
        const auto bndH = nfS.boundaryData().value().copyToHost();
        const auto cellsH = nfS.internalVector().copyToHost();
        const auto& faceCells = mesh.boundaryMesh()[inlet].faceCells();
        for (Foam::label facei = 0; facei < nInletFaces; ++facei)
        {
            const auto bndValue = bndH.view()[static_cast<NeoN::localIdx>(inletStart + facei)];
            const auto cellValue = cellsH.view()[static_cast<NeoN::localIdx>(faceCells[facei])];
            REQUIRE(std::abs(bndValue - cellValue) < 1e-12);
            REQUIRE(std::abs(bndValue - 2.0) > 1e-6);
        }
    }
}
