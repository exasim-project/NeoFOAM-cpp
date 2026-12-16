// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
#pragma once

#include <functional>
#include <string>

#include "NeoN/core/logging.hpp"

#include "fvMesh.H"
#include "regIOobject.H"

#include "NeoFOAM/auxiliary/writers.hpp"

namespace NeoFOAM
{

/**
 * @brief Registry entry that writes a NeoN field when OpenFOAM writes the mesh's objects.
 *
 * It is registered in the mesh's objectRegistry with AUTO_WRITE, so `runTime.write()` calls
 * writeObject() at every write time (writeControl, writeNow, writeAndEnd), which writes the
 * field with NeoFOAM::write. Its registry name is "NeoFOAM:<field name>", so it does not hide
 * an OpenFOAM field of the same name that NeoFOAM::write looks up.
 *
 * It refers to the field: the field must outlive any write of the mesh, or be removed with
 * stopAutoWrite() before it is destroyed. Create it with autoWrite().
 */
class FieldWriter : public Foam::regIOobject
{
public:

    static Foam::word registryName(const std::string& fieldName)
    {
        return Foam::word("NeoFOAM:" + fieldName);
    }

    /**
     * @param fieldName name of the written field
     * @param field address of the field, identifies the writer in stopAutoWrite()
     * @param writeField writes the field into the current time directory
     */
    FieldWriter(
        const std::string& fieldName,
        const void* field,
        const Foam::fvMesh& mesh,
        std::function<void()> writeField
    )
        : Foam::regIOobject(Foam::IOobject(
            registryName(fieldName),
            mesh.time().timeName(),
            mesh,
            Foam::IOobject::NO_READ,
            Foam::IOobject::AUTO_WRITE,
            Foam::IOobject::REGISTER
        ))
        , fieldName_(fieldName)
        , field_(field)
        , writeField_(std::move(writeField))
    {}

    bool writes(const void* field) const { return field_ == field; }

    /** @brief Writes the field as an OpenFOAM field file into the current time directory. */
    bool writeObject(Foam::IOstreamOption, const bool) const override
    {
        NeoN::Logging::info("Writing {}", fieldName_);
        writeField_();
        return true;
    }

    /** @brief Not used: writeObject() writes the field file itself. */
    bool writeData(Foam::Ostream&) const override { return true; }

private:

    std::string fieldName_;
    const void* field_;
    std::function<void()> writeField_;
};

namespace detail
{
inline void storeWriter(
    const std::string& fieldName,
    const void* field,
    const Foam::fvMesh& mesh,
    std::function<void()> writeField
)
{
    // fvMesh inherits checkOut from both objectRegistry and polyMesh
    const auto& registry = static_cast<const Foam::objectRegistry&>(mesh);
    registry.checkOut(FieldWriter::registryName(fieldName));
    Foam::regIOobject::store(new FieldWriter(fieldName, field, mesh, std::move(writeField)));
}
}

/**
 * @brief Write field at every write time of `runTime.write()`, like an AUTO_WRITE OpenFOAM
 * field registered in the mesh.
 *
 * Replaces a writer registered earlier for a field of the same name. The field must outlive
 * the mesh's writes; a field destroyed before the mesh must call stopAutoWrite() first.
 */
template<typename FieldType>
void autoWrite(const FieldType& field, const Foam::fvMesh& mesh)
{
    detail::storeWriter(
        field.name,
        &field,
        mesh,
        [&field, &mesh]() { NeoFOAM::write(field, mesh); }
    );
}

/**
 * @brief As autoWrite(field, mesh), for a surface field written with the given dimensions and
 * orientation, e.g. those of OpenFOAM's phi (a NeoN field carries neither).
 */
inline void autoWrite(
    const fvcc::SurfaceField<NeoN::scalar>& field,
    const Foam::fvMesh& mesh,
    const Foam::dimensionSet& dimensions,
    bool oriented
)
{
    detail::storeWriter(
        field.name,
        &field,
        mesh,
        [&field, &mesh, dimensions, oriented]()
        { NeoFOAM::write(field, mesh, dimensions, oriented); }
    );
}

/**
 * @brief Stop writing field: removes its writer from the mesh's registry.
 *
 * Does nothing if the writer registered under the field's name belongs to another field.
 */
template<typename FieldType>
void stopAutoWrite(const FieldType& field, const Foam::fvMesh& mesh)
{
    const auto name = FieldWriter::registryName(field.name);
    const auto* writer = mesh.cfindObject<FieldWriter>(name);
    if (writer != nullptr && writer->writes(&field))
    {
        static_cast<const Foam::objectRegistry&>(mesh).checkOut(name);
    }
}

} // namespace NeoFOAM
