#ifndef PHARE_AMR_FORBIDDEN_TAGS_HPP
#define PHARE_AMR_FORBIDDEN_TAGS_HPP

// A finer level may have to stay away from parts of the domain (IMessenger::forbiddenBoxes). The
// tags that would bring it there are removed before they are clustered.

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "core/def.hpp"

#include "amr/tagging/tag_cells.hpp"
#include "amr/utilities/box/amr_box.hpp"
#include "amr/resources_manager/amr_utils.hpp"
#include "amr/utilities/scoped_cell_variable.hpp"

#include <SAMRAI/hier/Box.h>
#include <SAMRAI/hier/PatchLevel.h>
#include <SAMRAI/hier/PatchHierarchy.h>
#include <SAMRAI/pdat/CellIndex.h>

#include <algorithm>
#include <array>
#include <map>
#include <utility>
#include <cstddef>
#include <functional>

namespace PHARE::amr
{
//! true for a box, in the index space of a level, that this level must not have
using ForbiddenBoxes = std::function<bool(SAMRAI::hier::Box const&)>;

//! cells of a tile in each direction (SAMRAI::mesh::TileClustering)
inline constexpr int clusteringTileSize = 8;


/**
 * @brief The boxes of the next finer level that one tag of `level` makes, tested once each.
 *
 * SAMRAI refines the cells within the tag buffer of a tag, and with the tile clustering the whole
 * tiles that hold these cells. Tiles are counted from the lower corner of the domain. One that the
 * end of the domain cuts is, in a periodic direction, grown to the smallest patch size.
 *
 * The Berger-Rigoutsos clustering (tileSize 1 here) may also put in a box cells that no tag asks
 * for: they are not seen.
 */
template<std::size_t dimension>
class BoxesMadeByTags
{
    using Cell = std::array<int, dimension>;

public:
    BoxesMadeByTags(SAMRAI::hier::PatchHierarchy const& hierarchy,
                    SAMRAI::hier::PatchLevel const& level, int const tagBuffer, int const tileSize,
                    ForbiddenBoxes isForbidden)
        : tagBuffer_{tagBuffer}
        , tileSize_{tileSize}
        , ratio_{hierarchy.getRatioToCoarserLevel(level.getLevelNumber() + 1)}
        , smallestPatch_{hierarchy.getSmallestPatchSize(level.getLevelNumber() + 1)}
        , periodicCells_{periodicCellsFor<dimension>(hierarchy, level)}
        , isForbidden_{std::move(isForbidden)}
    {
        auto domain = hierarchy.getGridGeometry()->getPhysicalDomain().getBoundingBox();
        domain.refine(level.getRatioToLevelZero());
        domain_ = phare_box_from<dimension>(domain);
    }

    NO_DISCARD bool anyForbidden(SAMRAI::hier::Index const& tagged,
                                 SAMRAI::hier::BlockId const& block)
    {
        for (auto const& buffered : cellsAround(tagged, block, tagBuffer_))
        {
            Cell cell;
            for (std::size_t d = 0; d < dimension; ++d)
                cell[d] = buffered(static_cast<int>(d));
            cell = periodicCells_.inDomain(cell);
            if (core::isIn(core::Point{cell}, domain_) and tileIsForbidden_(cell))
                return true;
        }
        return false;
    }

private:
    bool tileIsForbidden_(Cell const& cell)
    {
        Cell lower;
        for (std::size_t d = 0; d < dimension; ++d)
            lower[d] = cell[d] - (cell[d] - domain_.lower[d]) % tileSize_;

        auto const [tile, isNew] = tested_.try_emplace(lower, false);
        if (isNew)
            tile->second = isForbidden_(finerBoxOf_(lower));
        return tile->second;
    }

    SAMRAI::hier::Box finerBoxOf_(Cell const& lower) const
    {
        core::Box<int, dimension> box{core::Point{lower}, core::Point{lower}};
        for (std::size_t d = 0; d < dimension; ++d)
        {
            auto const dir   = static_cast<int>(d);
            box.upper[d]     = std::min(lower[d] + tileSize_ - 1, domain_.upper[d]);
            int const asked  = (smallestPatch_[dir] + ratio_[dir] - 1) / ratio_[dir];
            int const missed = asked - (box.upper[d] - box.lower[d] + 1);
            if (tileSize_ > 1 and periodicCells_.period[d] != 0 and missed > 0)
            {
                box.lower[d] -= missed;
                box.upper[d] += missed;
            }
        }
        auto finer = samrai_box_from(box);
        finer.refine(ratio_);
        return finer;
    }

    int const tagBuffer_;
    int const tileSize_;
    SAMRAI::hier::IntVector const ratio_;
    SAMRAI::hier::IntVector const smallestPatch_;
    PeriodicCells<dimension> const periodicCells_;
    ForbiddenBoxes const isForbidden_;
    core::Box<int, dimension> domain_;
    std::map<Cell, bool> tested_;
};


//! removes the tags of `level` that would make a forbidden box
template<std::size_t dimension>
void removeForbiddenTags(BoxesMadeByTags<dimension> boxes, SAMRAI::hier::PatchLevel const& level,
                         int const tagIndex)
{
    for (auto const& patch : level)
    {
        auto tags            = cellData<int>(*patch, tagIndex);
        auto const& patchBox = patch->getBox();
        for (auto const& cell : patchBox)
        {
            auto& tag = (*tags)(SAMRAI::pdat::CellIndex{cell});
            if (isTagged(tag) and boxes.anyForbidden(cell, patchBox.getBlockId()))
                tag = 0;
        }
    }
}

} // namespace PHARE::amr

#endif
