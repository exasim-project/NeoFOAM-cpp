// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// Test for NeoFOAM::FvOptions against OpenFOAM's fv::options: for the options in
// setup_fvOptions/system/fvOptions, fvOptions.constrain(UEqn) must add the same diagonal as
// OpenFOAM's fvOptions.constrain on an fvMatrix of the same U. The file covers selectionMode all
// and points, an option outside its time window, a switched-off option and an option type
// NeoFOAM does not implement.

#define CATCH_CONFIG_RUNNER

#include <cmath>

#include "common.hpp"

#include "NeoFOAM/fvOptions/fvOptions.hpp"

#include "fvOptions.H"

#include <vector>

namespace dsl = NeoN::dsl;
namespace nf = NeoFOAM;

extern Foam::Time* timePtr;

namespace
{

// Host-side diagonal value of every row, found by scanning the CSR column indices.
template<typename LinearSystem>
std::vector<NeoN::scalar> hostDiag(const LinearSystem& ls)
{
    auto rowOffs = ls.matrix().rowOffs().copyToHost();
    auto colIdxs = ls.matrix().colIdxs().copyToHost();
    auto values = ls.matrix().values().copyToHost();
    const auto rowOffsV = rowOffs.view();
    const auto colIdxsV = colIdxs.view();
    std::vector<NeoN::scalar> diag(rowOffsV.size() - 1, 0.0);
    for (std::size_t row = 0; row + 1 < rowOffsV.size(); ++row)
    {
        for (auto idx = rowOffsV[row]; idx < rowOffsV[row + 1]; ++idx)
        {
            if (static_cast<std::size_t>(colIdxsV[static_cast<std::size_t>(idx)]) == row)
            {
                diag[row] = values.view()[static_cast<std::size_t>(idx)];
            }
        }
    }
    return diag;
}

} // namespace

TEST_CASE("FvOptions")
{
    Foam::Time& runTime = *timePtr;
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto rt = nf::createAdapterRunTime(runTime, exec);
    auto& mesh = rt.mesh;
    rt.fvSchemesDict = nf::mapFvSchemes(rt.fvSchemesDict);
    auto& solverDict = rt.fvSolutionDict.subDict("solvers");
    solverDict.subDict("U") = nf::mapFvSolution(solverDict.subDict("U"));
    solverDict.subDict("W") = nf::mapFvSolution(solverDict.subDict("W"));

    // Random U has |U| <= sqrt(12); push cells 0 and 3 above UMax of dampAll (5)
    // and cell 7, which holds dampPoint's point, above its UMax (4) only.
    auto ofU = randomVectorField(runTime, mesh, "U");
    ofU.primitiveFieldRef()[0] = Foam::vector(10.0, -3.0, 1.0);
    ofU.primitiveFieldRef()[3] = Foam::vector(6.0, 0.0, 0.0);
    ofU.primitiveFieldRef()[7] = Foam::vector(0.0, 0.0, 4.6);
    ofU.correctBoundaryConditions();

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

    auto& vectorCollection =
        NeoN::finiteVolume::cellCentred::VectorCollection::instance(rt.db, "VectorCollection");
    auto& nfU = NeoFOAM::constructAndRegister(vectorCollection, rt, ofU, false);
    auto nfNu = NeoFOAM::constructFrom(rt.exec, rt.nfMesh, ofNu);

    nf::FvOptions fvOptions(rt);
    // the five options are read, the four velocityDampingConstraints are kept
    REQUIRE(static_cast<Foam::fv::optionList&>(Foam::fv::options::New(mesh)).size() == 5);
    REQUIRE(fvOptions.size() == 4);

    // OpenFOAM's diagonal contribution: constrain an fvMatrix of U with a zero diagonal
    Foam::fvVectorMatrix ofEqn(ofU, Foam::dimless);
    ofEqn.diag() = 0.0;
    Foam::fv::options::New(mesh).constrain(ofEqn);
    const Foam::scalarField& ofBoost = ofEqn.diag();

    // cells 0 and 3 are damped by dampAll, cell 7 (|U| = 4.6) only by dampPoint
    for (Foam::label celli = 0; celli < mesh.nCells(); ++celli)
    {
        const bool damped = celli == 0 || celli == 3 || celli == 7;
        REQUIRE((ofBoost[celli] > 0) == damped);
    }

    SECTION("constrain adds OpenFOAM's diagonal on " + execName)
    {
        nf::PDE<NeoN::Vec3> refEqn(dsl::imp::laplacian(nfNu, nfU), nfU, rt);
        const auto refDiag = hostDiag(refEqn.assembleAndRelax());

        nf::PDE<NeoN::Vec3> UEqn(dsl::imp::laplacian(nfNu, nfU), nfU, rt);
        fvOptions.constrain(UEqn);
        const auto diag = hostDiag(UEqn.assembleAndRelax());

        // the two assemblies may round differently on GPUs (atomic accumulation), so an
        // undamped cell's boost is zero only up to the round-off of the diagonal
        for (Foam::label celli = 0; celli < mesh.nCells(); ++celli)
        {
            const auto i = static_cast<std::size_t>(celli);
            REQUIRE(
                diag[i] - refDiag[i]
                == Catch::Approx(ofBoost[celli]).epsilon(1e-12).margin(1e-12 * std::abs(refDiag[i]))
            );
        }
    }

    SECTION("options for U do not constrain another field on " + execName)
    {
        // a copy of U, so cells 0, 3 and 7 exceed the UMax of the options for U
        Foam::volVectorField ofW("W", ofU);
        auto& nfW = NeoFOAM::constructAndRegister(vectorCollection, rt, ofW, false);

        nf::PDE<NeoN::Vec3> refEqn(dsl::imp::laplacian(nfNu, nfW), nfW, rt);
        const auto refDiag = hostDiag(refEqn.assembleAndRelax());

        nf::PDE<NeoN::Vec3> wEqn(dsl::imp::laplacian(nfNu, nfW), nfW, rt);
        fvOptions.constrain(wEqn);
        const auto diag = hostDiag(wEqn.assembleAndRelax());

        REQUIRE(diag.size() == refDiag.size());
        for (std::size_t i = 0; i < diag.size(); ++i)
        {
            REQUIRE(diag[i] == Catch::Approx(refDiag[i]).epsilon(1e-12));
        }
    }
}
