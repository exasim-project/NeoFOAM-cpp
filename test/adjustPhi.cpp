// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// Test for NeoFOAM::adjustPhi against OpenFOAM's adjustPhi on setup_adjustPhi: a box with a
// fixed-velocity inlet (x = 0), a zeroGradient (or inletOutlet) outlet (x = 1) and no-slip
// walls. p is zeroGradient everywhere, so it needs a reference and the outflow is scaled to
// balance the inflow; pFixed fixes the outlet value, so nothing is adjusted.

#define CATCH_CONFIG_RUNNER

#include "common.hpp"

#include "NeoFOAM/algorithms/pressureVelocityCoupling.hpp"

#include "adjustPhi.H"

#include <random>

namespace nf = NeoFOAM;

extern Foam::Time* timePtr;

namespace
{

template<typename FieldType>
FieldType readField(const Foam::Time& runTime, const Foam::fvMesh& mesh, const Foam::word& name)
{
    return FieldType(
        Foam::IOobject(
            name,
            runTime.timeName(),
            mesh,
            Foam::IOobject::MUST_READ,
            Foam::IOobject::NO_WRITE
        ),
        mesh
    );
}

/* A velocity read from disk whose cells move along x with a random speed in [1, 2], so the
 * zeroGradient outflow exceeds the unit inflow. */
Foam::volVectorField
readVelocity(const Foam::Time& runTime, const Foam::fvMesh& mesh, const Foam::word& name)
{
    auto U = readField<Foam::volVectorField>(runTime, mesh, name);
    std::mt19937 gen(42);
    std::uniform_real_distribution<> dis(1.0, 2.0);
    for (auto& u : U.primitiveFieldRef())
    {
        u = Foam::vector(dis(gen), 0.1 * dis(gen), 0.0);
    }
    // the outlet takes the cell values (zeroGradient, or inletOutlet on outflow); assigned
    // directly, as evaluating inletOutlet would look up a phi that does not exist yet
    auto& outletU = U.boundaryFieldRef()[mesh.boundaryMesh().findPatchID("outlet")];
    outletU == outletU.patchInternalField();
    return U;
}

} // namespace

TEST_CASE("adjustPhi")
{
    Foam::Time& runTime = *timePtr;
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto rt = nf::createAdapterRunTime(runTime, exec);
    auto& mesh = rt.mesh;

    auto ofP = readField<Foam::volScalarField>(runTime, mesh, "p");
    auto ofPFixed = readField<Foam::volScalarField>(runTime, mesh, "pFixed");
    auto nfP = nf::constructFrom(rt.exec, rt.nfMesh, ofP);
    auto nfPFixed = nf::constructFrom(rt.exec, rt.nfMesh, ofPFixed);

    REQUIRE(ofP.needReference());
    REQUIRE(!ofPFixed.needReference());

    SECTION("needReference as OpenFOAM on " + execName)
    {
        REQUIRE(nf::needReference(nfP));
        REQUIRE(!nf::needReference(nfPFixed));
    }

    for (const Foam::word uName : {"U", "UinletOutlet"})
    {
        auto ofU = readVelocity(runTime, mesh, uName);
        auto nfU = nf::constructFrom(rt.exec, rt.nfMesh, ofU);

        Foam::surfaceScalarField ofPhi("phi", Foam::fvc::flux(ofU));
        auto nfPhi = nf::constructFrom(rt.exec, rt.nfMesh, ofPhi);
        const Foam::surfaceScalarField ofPhi0("phi0", ofPhi);

        SECTION("scales the outflow when p needs a reference, " + uName + " on " + execName)
        {
            const bool ofClosed = Foam::adjustPhi(ofPhi, ofU, ofP);
            const bool nfClosed = nf::adjustPhi(nfPhi, nfU, nfP);

            REQUIRE(nfClosed == ofClosed);
            REQUIRE(!nfClosed);
            // the outlet flux was scaled, so the comparison is not trivially the unadjusted one
            const auto outlet = mesh.boundaryMesh().findPatchID("outlet");
            REQUIRE(ofPhi.boundaryField()[outlet][0] < ofPhi0.boundaryField()[outlet][0]);

            REQUIRE_THAT(nfPhi, EqualsInternal(ofPhi, ApproxScalar(1e-15)));
            REQUIRE_THAT(nfPhi.boundaryData(), EqualsBoundary(ofPhi, ApproxScalar(1e-14)));
        }

        SECTION("leaves phi unchanged when p fixes a value, " + uName + " on " + execName)
        {
            REQUIRE(!Foam::adjustPhi(ofPhi, ofU, ofPFixed));
            REQUIRE(!nf::adjustPhi(nfPhi, nfU, nfPFixed));

            REQUIRE_THAT(nfPhi.boundaryData(), EqualsBoundary(ofPhi0, ApproxScalar(0.0)));
        }
    }

    SECTION("reports a closed boundary on " + execName)
    {
        auto ofU = readVelocity(runTime, mesh, "U");
        auto nfU = nf::constructFrom(rt.exec, rt.nfMesh, ofU);
        Foam::surfaceScalarField ofPhi("phi", Foam::fvc::flux(ofU));
        for (auto& phip : ofPhi.boundaryFieldRef())
        {
            phip = 0.0;
        }
        auto nfPhi = nf::constructFrom(rt.exec, rt.nfMesh, ofPhi);

        REQUIRE(Foam::adjustPhi(ofPhi, ofU, ofP));
        REQUIRE(nf::adjustPhi(nfPhi, nfU, nfP));
        REQUIRE_THAT(nfPhi.boundaryData(), EqualsBoundary(ofPhi, ApproxScalar(0.0)));
    }
}
