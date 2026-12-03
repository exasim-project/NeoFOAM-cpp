// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
#pragma once

#include <string>

#include "NeoN/core/database/fieldCollection.hpp"

#include "NeoFOAM/datastructures/runTime.hpp"

namespace NeoFOAM
{

/** @brief Key of the flag in a field's VectorDocument that marks it for old-time rotation. */
inline const std::string keepOldTimesKey = "keepOldTimes";

/**
 * @brief Mark a registered field so that rotateOldTimes(collection) rotates it every time step.
 *
 * Marking does not allocate or rotate anything: the field keeps no old times until the first
 * rotateOldTimes(collection) call, which gives it one old time (BDF1 startup); the second call
 * gives it two (BDF2). Only fields with a time derivative, or whose old value is read (e.g. phi
 * in ddtFluxCorr), need to be marked.
 *
 * @param field  A field registered in a VectorCollection.
 */
template<typename FieldType>
void keepOldTimes(FieldType& field)
{
    auto& collection = NeoN::finiteVolume::cellCentred::VectorCollection::instance(field);
    collection.fieldDoc(field.key).doc().insert(keepOldTimesKey, true);
}

/**
 * @brief Rotate the old times of every field in @p collection marked with keepOldTimes().
 *
 * Unmarked fields (e.g. p, nut) and the old-time fields themselves (U_0, U_0_0, ...) are not
 * touched. Supports the field types NeoN's rotateOldTimes is instantiated for:
 * VolumeField<scalar>, VolumeField<Vec3> and SurfaceField<scalar>.
 */
void rotateOldTimes(NeoN::finiteVolume::cellCentred::VectorCollection& collection);

/** @brief rotateOldTimes(collection) on the "VectorCollection" of the run time's database. */
void rotateOldTimes(RunTime& rt);

} // namespace NeoFOAM
