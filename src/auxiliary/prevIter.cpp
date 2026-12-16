// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#include "NeoFOAM/auxiliary/prevIter.hpp"

#include "NeoN/core/database/fieldCollection.hpp"
#include "NeoN/core/database/oldTimeCollection.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/dsl/solver.hpp"

#include "NeoFOAM/compatibility/fvSolution.hpp"

namespace NeoFOAM
{

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace
{

/** @brief Store the previous iteration of @p fieldDoc's field if it holds a FieldType with a
 * field relaxation factor; returns whether the field is a FieldType.
 *
 * A factor for either iteration counts: relax(field, rt, true) reads <field>Final without
 * falling back to <field>, so a case with only `pFinal` still needs the snapshot. */
template<typename FieldType>
bool storeIfType(fvcc::VectorDocument& fieldDoc, const NeoN::Dictionary& fvSolution)
{
    if (!fieldDoc.doc().isType<FieldType>("field"))
    {
        return false;
    }
    const auto& field = fieldDoc.field<FieldType>();
    if (lookupFieldRelaxation(fvSolution, field.name, false).has_value()
        || lookupFieldRelaxation(fvSolution, field.name, true).has_value())
    {
        fieldDoc.doc().insert(prevIterKey, NeoN::dsl::fieldRelaxationSnapshot(field));
    }
    return true;
}

template<typename ValueType>
void relaxImpl(fvcc::VolumeField<ValueType>& field, RunTime& rt, bool finalIter)
{
    const auto alpha = lookupFieldRelaxation(rt.fvSolutionDict, field.name, finalIter);
    if (!alpha.has_value())
    {
        return;
    }

    auto& doc = fvcc::VectorCollection::instance(field).fieldDoc(field.key).doc();
    NF_ASSERT(
        doc.template isType<NeoN::Vector<ValueType>>(prevIterKey),
        "relax: field '" << field.name
                         << "' has a field relaxation factor but no previous iteration; call "
                            "storePrevIterFields(rt) at the start of the iteration"
    );
    NeoN::dsl::applyFieldRelaxation(
        field,
        doc.template get<NeoN::Vector<ValueType>>(prevIterKey),
        *alpha
    );
}

} // namespace

void storePrevIterFields(RunTime& rt)
{
    auto& collection = fvcc::VectorCollection::instance(rt.db, "VectorCollection");
    const auto keys = collection.find([](const NeoN::Document&) { return true; });

    // The old-time fields (U_0, U_0_0, ...) live in the same collection but are never
    // field-relaxed, so a `default` field factor must not snapshot them. Their collection exists
    // once a field has an old time; looking it up does not create it.
    const auto oldTimeName = collection.name() + "_oldTime";
    const fvcc::OldTimeCollection* oldTimes =
        rt.db.contains(oldTimeName) ? &fvcc::OldTimeCollection::instance(collection) : nullptr;

    for (const auto& key : keys)
    {
        if (oldTimes != nullptr && !oldTimes->findPreviousTime(key).empty())
        {
            continue;
        }
        auto& fieldDoc = collection.fieldDoc(key);
        if (!storeIfType<fvcc::VolumeField<NeoN::scalar>>(fieldDoc, rt.fvSolutionDict))
        {
            storeIfType<fvcc::VolumeField<NeoN::Vec3>>(fieldDoc, rt.fvSolutionDict);
        }
    }
}

void relax(fvcc::VolumeField<NeoN::scalar>& field, RunTime& rt, bool finalIter)
{
    relaxImpl(field, rt, finalIter);
}

void relax(fvcc::VolumeField<NeoN::Vec3>& field, RunTime& rt, bool finalIter)
{
    relaxImpl(field, rt, finalIter);
}

} // namespace NeoFOAM
