// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#include "NeoN/core/database/oldTimeCollection.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "NeoFOAM/auxiliary/oldTimes.hpp"

namespace NeoFOAM
{

namespace
{

/** @brief Rotate the field of @p fieldDoc if it holds a FieldType; returns whether it did. */
template<typename FieldType>
bool rotateIfType(fvcc::VectorDocument& fieldDoc)
{
    if (!fieldDoc.doc().isType<FieldType>("field"))
    {
        return false;
    }
    fvcc::rotateOldTimes(fieldDoc.field<FieldType>());
    return true;
}

} // namespace

void rotateOldTimes(NeoN::finiteVolume::cellCentred::VectorCollection& collection)
{
    // Collect the keys first: rotating registers new old-time fields (U_0, U_0_0) in this
    // collection, which must not happen while iterating over it.
    const auto keys = collection.find(
        [](const NeoN::Document& doc)
        { return doc.isType<bool>(keepOldTimesKey) && doc.get<bool>(keepOldTimesKey); }
    );

    for (const auto& key : keys)
    {
        auto& fieldDoc = collection.fieldDoc(key);
        const bool rotated = rotateIfType<fvcc::VolumeField<NeoN::scalar>>(fieldDoc)
                          || rotateIfType<fvcc::VolumeField<NeoN::Vec3>>(fieldDoc)
                          || rotateIfType<fvcc::SurfaceField<NeoN::scalar>>(fieldDoc);
        if (!rotated)
        {
            NF_THROW(
                "rotateOldTimes: field '" << key
                                          << "' is marked with keepOldTimes but its type is not "
                                             "supported (VolumeField<scalar>, VolumeField<Vec3>, "
                                             "SurfaceField<scalar>)"
            );
        }
    }
}

void rotateOldTimes(RunTime& rt)
{
    rotateOldTimes(
        NeoN::finiteVolume::cellCentred::VectorCollection::instance(rt.db, "VectorCollection")
    );
}

} // namespace NeoFOAM
