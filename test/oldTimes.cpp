// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "common.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

extern Foam::Time* timePtr;    // A single time object
extern Foam::argList* argsPtr; // Some forks want argList access at createMesh.H
extern Foam::fvMesh* meshPtr;  // A single mesh object

TEST_CASE("rotateOldTimes(collection) rotates only fields marked with keepOldTimes", "[oldTimes]")
{
    Foam::Time& runTime = *timePtr;
    NeoN::mpi::Environment mpiEnviron;

    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto meshPtr = NeoFOAM::createMesh(exec, runTime);
    NeoFOAM::MeshAdapter& mesh = *meshPtr;

    runTime.setDeltaT(1);
    runTime.setTime(0.0, 0);
    auto rt = nf::createAdapterRunTime(runTime, exec);
    auto& collection = fvcc::VectorCollection::instance(rt.db, "VectorCollection");

    // one field of each type rotateOldTimes(collection) supports
    auto ofT = nf::randomScalarField(mesh, "T");
    Foam::volVectorField ofU(
        Foam::IOobject(
            "U",
            runTime.timeName(),
            mesh,
            Foam::IOobject::NO_READ,
            Foam::IOobject::NO_WRITE,
            Foam::IOobject::NO_REGISTER
        ),
        mesh,
        Foam::dimensionedVector(Foam::dimVelocity, Foam::vector(1, 2, 3))
    );
    Foam::surfaceScalarField ofPhi(
        Foam::IOobject(
            "phi",
            runTime.timeName(),
            mesh,
            Foam::IOobject::NO_READ,
            Foam::IOobject::NO_WRITE,
            Foam::IOobject::NO_REGISTER
        ),
        mesh,
        Foam::dimensionedScalar(Foam::dimVelocity * Foam::dimArea, 1.0)
    );

    auto& T = nf::constructAndRegister(collection, rt, ofT, false);
    auto& U = nf::constructAndRegister(collection, rt, ofU, false);
    auto& phi = nf::constructAndRegister(collection, rt, ofPhi, false);

    nf::keepOldTimes(U);
    nf::keepOldTimes(phi);

    SECTION("marking allocates nothing on " + execName)
    {
        // NOTE oldTimeLevel cannot be queried here: its const lookup of the old-time
        // collection throws until a rotation has created it
        REQUIRE(collection.size() == 3);
        REQUIRE_FALSE(rt.db.contains("VectorCollection_oldTime"));
    }

    SECTION("marked fields gain one old time per rotation, up to two, on " + execName)
    {
        nf::rotateOldTimes(rt);
        REQUIRE(fvcc::oldTimeLevel(U) == 1);
        REQUIRE(fvcc::oldTimeLevel(phi) == 1);
        REQUIRE(fvcc::oldTimeLevel(T) == 0);
        REQUIRE(collection.size() == 5); // + U_0, phi_0

        nf::rotateOldTimes(rt);
        REQUIRE(fvcc::oldTimeLevel(U) == 2);
        REQUIRE(fvcc::oldTimeLevel(phi) == 2);
        REQUIRE(fvcc::oldTimeLevel(T) == 0);
        REQUIRE(collection.size() == 7); // + U_0_0, phi_0_0

        // the old-time fields themselves are not marked, so no U_0_0_0 is created
        nf::rotateOldTimes(rt);
        REQUIRE(fvcc::oldTimeLevel(U) == 2);
        REQUIRE(collection.size() == 7);
    }

    SECTION("rotation copies the current values into the old time on " + execName)
    {
        nf::rotateOldTimes(rt);
        NeoN::fill(U.internalVector(), NeoN::Vec3(4.0, 5.0, 6.0));

        nf::rotateOldTimes(rt);
        auto u0 = fvcc::oldTime(U).internalVector().copyToHost();
        auto u00 = fvcc::oldTime(fvcc::oldTime(U)).internalVector().copyToHost();
        auto u0View = u0.view();
        auto u00View = u00.view();
        REQUIRE(u0View.size() > 0);
        for (std::size_t i = 0; i < u0View.size(); ++i)
        {
            REQUIRE(u0View[i] == NeoN::Vec3(4.0, 5.0, 6.0));
            REQUIRE(u00View[i] == NeoN::Vec3(1.0, 2.0, 3.0));
        }
    }
}
