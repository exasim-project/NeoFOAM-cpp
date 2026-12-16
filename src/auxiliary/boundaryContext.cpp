// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#include "NeoFOAM/auxiliary/boundaryContext.hpp"

#include "NeoN/core/database/fieldCollection.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"

namespace NeoFOAM
{

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace
{

/** @brief Insert @p fieldDoc's field into @p ctx if it holds a FieldType; returns whether it
 * did. */
template<typename FieldType>
bool insertIfType(fvcc::BoundaryContext& ctx, fvcc::VectorDocument& fieldDoc)
{
    if (!fieldDoc.doc().isType<FieldType>("field"))
    {
        return false;
    }
    const auto& field = fieldDoc.field<FieldType>();
    ctx.insert(field.name, field);
    return true;
}

} // namespace

fvcc::BoundaryContext boundaryContext(RunTime& rt)
{
    fvcc::BoundaryContext ctx;
    auto& collection = fvcc::VectorCollection::instance(rt.db, "VectorCollection");
    for (const auto& key : collection.find([](const NeoN::Document&) { return true; }))
    {
        auto& fieldDoc = collection.fieldDoc(key);
        insertIfType<fvcc::VolumeField<NeoN::scalar>>(ctx, fieldDoc)
            || insertIfType<fvcc::VolumeField<NeoN::Vec3>>(ctx, fieldDoc)
            || insertIfType<fvcc::VolumeField<NeoN::Tensor>>(ctx, fieldDoc)
            || insertIfType<fvcc::SurfaceField<NeoN::scalar>>(ctx, fieldDoc);
    }
    return ctx;
}

} // namespace NeoFOAM
