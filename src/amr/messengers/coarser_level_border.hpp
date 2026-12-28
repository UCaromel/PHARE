#ifndef PHARE_AMR_COARSER_LEVEL_BORDER_HPP
#define PHARE_AMR_COARSER_LEVEL_BORDER_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "core/def.hpp"

#include "amr/utilities/box/amr_box.hpp"

#include <SAMRAI/hier/Box.h>
#include <SAMRAI/hier/BoxContainer.h>
#include <SAMRAI/hier/BoxLevel.h>
#include <SAMRAI/hier/IntVector.h>
#include <SAMRAI/hier/PatchHierarchy.h>
#include <SAMRAI/hier/PatchLevel.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHARE::amr
{
/**
 * @brief How close a box of a level comes to the border of the next coarser level, as this one is
 * now.
 *
 * The ghosts of a level are filled from the next coarser level alone if this one covers the cells
 * the fill reads around it. SAMRAI's nesting buffer does not ensure it at a regrid: the new level is
 * made on the coarser level about to be replaced, and may touch its border.
 *
 * The physical faces are not a border, and a periodic face is one where the coarser level does not
 * go on across it. Every rank sees all the boxes of the coarser level: all have the same answer.
 * Making this object is MPI-collective.
 */
template<std::size_t dimension>
class CoarserLevelBorder
{
    using Box       = SAMRAI::hier::Box;
    using IntVector = SAMRAI::hier::IntVector;

public:
    //! levelNumber need not exist, the level below must
    CoarserLevelBorder(SAMRAI::hier::PatchHierarchy const& hierarchy, int const levelNumber,
                       int const cellsAsked)
        : levelNumber_{levelNumber}
        , cellsAsked_{cellsAsked}
        , ratioToCoarser_{hierarchy.getRatioToCoarserLevel(levelNumber)}
        , domain_{hierarchy.getGridGeometry()->getPhysicalDomain().getBoundingBox()}
        , period_{hierarchy.getDim()}
    {
        auto const& coarser = *hierarchy.getPatchLevel(levelNumber - 1);
        domain_.refine(coarser.getRatioToLevelZero());
        period_ = hierarchy.getGridGeometry()->getPeriodicShift(coarser.getRatioToLevelZero());

        // a box may itself leave the domain across a periodic face, by less than a smallest patch
        auto reached = domain_;
        reached.grow(IntVector{hierarchy.getDim(), cellsAsked_}
                     + hierarchy.getSmallestPatchSize(levelNumber));

        for (auto const& box : coarser.getBoxLevel()->getGlobalizedVersion().getGlobalBoxes())
            if (!box.isPeriodicImage())
                addWithImages_(box, reached, 0);
    }

    NO_DISCARD bool tooClose(Box const& box) const { return !coversAround_(box, cellsAsked_); }

    //! throws if a box of the level, which must exist, is too close
    void throwIfTooClose(SAMRAI::hier::PatchHierarchy const& hierarchy) const
    {
        auto const& level = *hierarchy.getPatchLevel(levelNumber_);
        for (auto const& box : level.getBoxLevel()->getGlobalizedVersion().getGlobalBoxes())
        {
            if (box.isPeriodicImage() or !tooClose(box))
                continue;

            int cells = 0;
            while (coversAround_(box, cells + 1))
                ++cells;
            auto const coarser = std::to_string(levelNumber_ - 1);
            throw std::runtime_error(
                "level " + std::to_string(levelNumber_) + " comes to " + std::to_string(cells)
                + " cells of level " + coarser + " from the border of level " + coarser
                + ", with its box " + to_str(box) + ": it must stay at least "
                + std::to_string(cellsAsked_)
                + " cells away, for its ghosts to be filled from level " + coarser + " alone");
        }
    }

private:
    void addWithImages_(Box const& box, Box const& reached, int const direction)
    {
        if (direction == static_cast<int>(dimension))
        {
            if (box.intersects(reached))
                coarserBoxes_.push_back(box);
            return;
        }
        addWithImages_(box, reached, direction + 1);
        if (period_[direction] != 0)
            for (int const side : {-1, 1})
            {
                auto image = box;
                image.shift(static_cast<Box::dir_t>(direction), side * period_[direction]);
                addWithImages_(image, reached, direction + 1);
            }
    }

    bool coversAround_(Box const& finerBox, int const cells) const
    {
        auto around = finerBox;
        around.coarsen(ratioToCoarser_);
        around.grow(IntVector{ratioToCoarser_.getDim(), cells});
        for (int d = 0; d < static_cast<int>(dimension); ++d)
            if (period_[d] == 0)
            {
                around.setLower(static_cast<Box::dir_t>(d), std::max(around.lower(d), domain_.lower(d)));
                around.setUpper(static_cast<Box::dir_t>(d), std::min(around.upper(d), domain_.upper(d)));
            }

        SAMRAI::hier::BoxContainer missing{around};
        for (auto const& box : coarserBoxes_)
            if (box.intersects(around))
                missing.removeIntersections(box);
        return missing.empty();
    }

    int const levelNumber_;
    int const cellsAsked_;
    IntVector const ratioToCoarser_;
    Box domain_;       //!< in cells of the coarser level, as all that follows
    IntVector period_; //!< 0 along non periodic directions
    std::vector<Box> coarserBoxes_;
};

} // namespace PHARE::amr

#endif
