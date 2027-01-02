// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2023 NeoFOAM authors

#include "NeoFOAM/datastructures/meshAdapter.hpp"
#include "NeoFOAM/auxiliary/readers.hpp"

#include <numeric>
#include <optional>

#include "processorFvPatch.H"
#include "surfaceFields.H"

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //


namespace NeoFOAM
{

template<typename FieldT>
FieldT flatBCField(
    const Foam::fvMesh& mesh,
    std::function<FieldT(const Foam::fvPatch&)> f,
    bool withProcessorPatches
)
{
    // the physical patches, then the processor patches if asked for
    Foam::DynamicList<typename FieldT::value_type> result;
    for (const bool processor : {false, true})
    {
        if (processor && !withProcessorPatches) break;
        for (const auto& patch : mesh.boundary())
        {
            if (bool(Foam::isA<Foam::processorFvPatch>(patch)) != processor) continue;
            result.push_back(f(patch));
        }
    }
    return FieldT(std::move(result));
}

NeoN::ProcessorBoundaryMode readProcessorBoundaryMode(const Foam::Time& runTime)
{
    const auto mode =
        runTime.controlDict().getOrDefault<Foam::word>("processorBoundaryMode", "ghostCells");
    if (mode == "ghostCells") return NeoN::ProcessorBoundaryMode::ghostCells;
    if (mode == "patches") return NeoN::ProcessorBoundaryMode::patches;
    FatalErrorInFunction << "processorBoundaryMode " << mode
                         << " in controlDict, expected ghostCells or patches"
                         << Foam::exit(Foam::FatalError);
    return NeoN::ProcessorBoundaryMode::ghostCells;
}

defineTypeNameAndDebug(MeshAdapter, 0);

std::vector<std::string> computePatchNames(const Foam::fvMesh& mesh)
{
    std::vector<std::string> names;
    const Foam::fvBoundaryMesh& bMesh = mesh.boundary();
    forAll(bMesh, patchI)
    {
        if (!Foam::isA<Foam::processorFvPatch>(bMesh[patchI]))
        {
            names.push_back(bMesh[patchI].name());
        }
    }
    return names;
}

std::vector<NeoN::localIdx> computeOffset(const Foam::fvMesh& mesh)
{
    std::vector<NeoN::localIdx> result {0};
    const Foam::fvBoundaryMesh& bMesh = mesh.boundary();
    forAll(bMesh, patchI)
    {
        const Foam::fvPatch& patch = bMesh[patchI];
        if (!Foam::isA<Foam::processorFvPatch>(patch))
        {
            result.push_back(result.back() + patch.size());
        }
    }
    return result;
}

NeoN::ProcessorPatches computeProcessorPatches(const Foam::fvMesh& mesh)
{
    NeoN::ProcessorPatches result;
    // a processor case of a parallel run: every rank joins the collectives, also one whose part
    // has no processor faces
    result.distributed = Foam::Pstream::parRun() && Foam::Pstream::nProcs() > 1;
    const Foam::fvBoundaryMesh& bMesh = mesh.boundary();
    forAll(bMesh, patchI)
    {
        const auto* procPatch = Foam::isA<Foam::processorFvPatch>(bMesh[patchI]);
        if (procPatch)
        {
            result.offset.push_back(result.offset.back() + procPatch->size());
            result.neighbourRank.push_back(static_cast<NeoN::localIdx>(procPatch->neighbProcNo()));
        }
    }
    return result;
}

std::vector<Foam::label> computeFacePermutation(const Foam::fvMesh& mesh)
{
    const Foam::fvBoundaryMesh& bMesh = mesh.boundary();
    std::vector<Foam::label> faces(static_cast<std::size_t>(mesh.nInternalFaces()));
    std::iota(faces.begin(), faces.end(), 0);
    for (const bool processor : {true, false})
    {
        forAll(bMesh, patchI)
        {
            // an empty fvPatch has no faces, so there may be fewer faces than mesh.nFaces()
            const Foam::fvPatch& patch = bMesh[patchI];
            const bool isProcessor = Foam::isA<Foam::processorFvPatch>(patch);
            if (isProcessor != processor) continue;
            forAll(patch, i)
            {
                faces.push_back(patch.start() + i);
            }
        }
    }
    return faces;
}

namespace
{

/* @brief the entries of the faces of @p values, an OpenFOAM all-face list, in the order @p faces */
template<typename Type>
Foam::Field<Type> permuted(const Foam::UList<Type>& values, const std::vector<Foam::label>& faces)
{
    Foam::Field<Type> result(static_cast<Foam::label>(faces.size()));
    forAll(result, i)
    {
        result[i] = values[faces[static_cast<std::size_t>(i)]];
    }
    return result;
}

}

NeoN::UnstructuredMesh readOpenFOAMMesh(
    const NeoN::Executor exec,
    const Foam::fvMesh& mesh,
    bool fullMeshOnGPU,
    std::optional<NeoN::ProcessorBoundaryMode> procMode
)
{
    const auto mode = procMode.value_or(readProcessorBoundaryMode(mesh.time()));
    // with processor patches the boundary mesh holds them after the physical patches
    const bool patches = mode == NeoN::ProcessorBoundaryMode::patches;

    // Executor of "optional" fields
    const NeoN::Executor optExec = fullMeshOnGPU ? exec : NeoN::SerialExecutor {};

    Foam::scalarField magFaceAreas(mag(mesh.faceAreas()));

    Foam::labelList faceCells = flatBCField<Foam::labelList>(
        mesh,
        [](const Foam::fvPatch& patch) { return patch.faceCells(); },
        patches
    );
    Foam::vectorField cf = flatBCField<Foam::vectorField>(
        mesh,
        [](const Foam::fvPatch& patch) { return patch.Cf(); },
        patches
    );
    Foam::vectorField cn = flatBCField<Foam::vectorField>(
        mesh,
        [](const Foam::fvPatch& patch) { return Foam::vectorField(patch.Cn()); },
        patches
    );
    Foam::vectorField sf = flatBCField<Foam::vectorField>(
        mesh,
        [](const Foam::fvPatch& patch) { return patch.Sf(); },
        patches
    );
    Foam::scalarField magSf = flatBCField<Foam::scalarField>(
        mesh,
        [](const Foam::fvPatch& patch) { return patch.magSf(); },
        patches
    );
    Foam::vectorField nf = flatBCField<Foam::vectorField>(
        mesh,
        [](const Foam::fvPatch& patch) { return Foam::vectorField(patch.nf()); },
        patches
    );
    Foam::vectorField delta = flatBCField<Foam::vectorField>(
        mesh,
        [](const Foam::fvPatch& patch) { return Foam::vectorField(patch.delta()); },
        patches
    );
    Foam::scalarField weights = flatBCField<Foam::scalarField>(
        mesh,
        [](const Foam::fvPatch& patch) { return patch.weights(); },
        patches
    );
    Foam::scalarField deltaCoeffs = flatBCField<Foam::scalarField>(
        mesh,
        [](const Foam::fvPatch& patch) { return patch.deltaCoeffs(); },
        patches
    );
    std::vector<NeoN::localIdx> offset = computeOffset(mesh);
    auto procPatches = computeProcessorPatches(mesh);
    procPatches.mode = mode;
    if (patches)
    {
        for (NeoN::localIdx p = 0; p < procPatches.nPatches(); ++p)
        {
            offset.push_back(
                offset.back() + procPatches.offset[static_cast<std::size_t>(p + 1)]
                - procPatches.offset[static_cast<std::size_t>(p)]
            );
        }
    }
    NeoN::BoundaryMesh bMesh(
        exec,
        fromFoamField(exec, faceCells),
        fromFoamField(exec, cf),
        fromFoamField(exec, cn),
        fromFoamField(exec, sf),
        fromFoamField(exec, magSf),
        fromFoamField(exec, nf),
        fromFoamField(exec, delta),
        fromFoamField(exec, weights),
        fromFoamField(exec, deltaCoeffs),
        offset,
        patches ? procPatches.nPatches() : 0
    );

    // The faces in NeoN's order [internal | processor | physical]: OpenFOAM's processor patches
    // become internal faces whose neighbour is the ghost cell nCells + g, in patch order. Their
    // geometry is the processorFvPatch's, for parity with OpenFOAM.
    // With processor patches the faces stay in OpenFOAM's order and the neighbours are those of
    // the internal faces.
    const Foam::label nProcFaces = procPatches.nProcFaces();
    if (patches)
    {
        std::optional<NeoN::ProcessorFaceGeometry> procGeometry;
        if (nProcFaces > 0)
        {
            procGeometry = NeoN::ProcessorFaceGeometry {
                fromFoamField(exec, processorPatchValues(mesh.weights().boundaryField())),
                fromFoamField(
                    exec,
                    processorPatchValues(mesh.nonOrthDeltaCoeffs().boundaryField())
                ),
                fromFoamField(
                    exec,
                    processorPatchValues(mesh.nonOrthCorrectionVectors().boundaryField())
                )
            };
        }
        return NeoN::UnstructuredMesh(
            exec,
            fromFoamField(optExec, mesh.points()),
            fromFoamField(exec, mesh.cellVolumes()),
            fromFoamField(exec, mesh.cellCentres()),
            fromFoamField(exec, mesh.faceAreas()),
            fromFoamField(exec, mesh.faceCentres()),
            fromFoamField(exec, magFaceAreas),
            fromFoamField(exec, mesh.faceOwner()),
            fromFoamField(exec, mesh.faceNeighbour()),
            bMesh,
            std::move(procPatches),
            std::move(procGeometry)
        );
    }
    const auto faces = computeFacePermutation(mesh);
    Foam::labelList neighbours(mesh.nInternalFaces() + nProcFaces);
    forAll(neighbours, facei)
    {
        neighbours[facei] = facei < mesh.nInternalFaces()
                              ? mesh.faceNeighbour()[facei]
                              : mesh.nCells() + facei - mesh.nInternalFaces();
    }
    std::optional<NeoN::ProcessorFaceGeometry> procGeometry;
    if (nProcFaces > 0)
    {
        procGeometry = NeoN::ProcessorFaceGeometry {
            fromFoamField(exec, processorPatchValues(mesh.weights().boundaryField())),
            fromFoamField(exec, processorPatchValues(mesh.nonOrthDeltaCoeffs().boundaryField())),
            fromFoamField(
                exec,
                processorPatchValues(mesh.nonOrthCorrectionVectors().boundaryField())
            )
        };
    }

    NeoN::UnstructuredMesh uMesh(
        exec,
        fromFoamField(optExec, mesh.points()),
        fromFoamField(exec, mesh.cellVolumes()),
        fromFoamField(exec, mesh.cellCentres()),
        fromFoamField(exec, permuted(mesh.faceAreas(), faces)),
        fromFoamField(exec, permuted(mesh.faceCentres(), faces)),
        fromFoamField(exec, permuted(magFaceAreas, faces)),
        fromFoamField(exec, Foam::labelList(permuted(mesh.faceOwner(), faces))),
        fromFoamField(exec, neighbours),
        bMesh,
        std::move(procPatches),
        std::move(procGeometry)
    );

    return uMesh;
}

MeshAdapter::MeshAdapter(const NeoN::Executor exec, const Foam::IOobject& io, const bool doInit)
    : fvMesh(io, doInit)
    , nfMesh_(readOpenFOAMMesh(exec, *this))
{
    if (doInit)
    {
        init(false); // do not initialise lower levels
    }
}


MeshAdapter::MeshAdapter(
    const NeoN::Executor exec,
    const Foam::IOobject& io,
    const Foam::zero,
    bool syncPar
)
    : fvMesh(io, Foam::zero {}, syncPar)
    , nfMesh_(readOpenFOAMMesh(exec, *this))
{}


MeshAdapter::MeshAdapter(
    const NeoN::Executor exec,
    const Foam::IOobject& io,
    Foam::pointField&& points,
    Foam::faceList&& faces,
    Foam::labelList&& allOwner,
    Foam::labelList&& allNeighbour,
    const bool syncPar
)
    : fvMesh(
        io,
        std::move(points),
        std::move(faces),
        std::move(allOwner),
        std::move(allNeighbour),
        syncPar
    )
    , nfMesh_(readOpenFOAMMesh(exec, *this))
{}


MeshAdapter::MeshAdapter(
    const NeoN::Executor exec,
    const Foam::IOobject& io,
    Foam::pointField&& points,
    Foam::faceList&& faces,
    Foam::cellList&& cells,
    const bool syncPar
)
    : fvMesh(io, std::move(points), std::move(faces), std::move(cells), syncPar)
    , nfMesh_(readOpenFOAMMesh(exec, *this))
{}

}
