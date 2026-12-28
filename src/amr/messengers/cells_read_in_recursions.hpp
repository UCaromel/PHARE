#ifndef PHARE_AMR_MESSENGERS_CELLS_READ_IN_RECURSIONS_HPP
#define PHARE_AMR_MESSENGERS_CELLS_READ_IN_RECURSIONS_HPP

#include "core/def.hpp"
#include "core/utilities/box/box.hpp"

#include "amr/amr_constants.hpp"
#include "amr/utilities/box/amr_box.hpp"
#include "amr/resources_manager/amr_utils.hpp"

#include "SAMRAI/hier/BoxContainer.h"
#include "SAMRAI/hier/PatchHierarchy.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace PHARE::amr
{
/**
 * @brief What the fills of the hybrid levels read, and how far.
 */
struct HybridFillReach
{
    int ghosts;       //!< of the widest field filled, in cells of the level filled
    int stencil;      //!< of the widest refinement, in cells of the level refined from
    int hybridLevels; //!< how many there can be, each may have its border on that of the first one

    /**
     * @brief The number of cells of the last MHD level read around the first hybrid level.
     *
     * A fill of g ghosts lacks ceil(g / 2) cells of the next coarser level, and their refinement
     * reads `stencil` more. What a finer hybrid level reads beyond the first one is refined in turn
     * from the MHD level. `extension` counts cells added to what a level lacks, see
     * CellsReadInRecursions.
     */
    NO_DISCARD int cells(int const extension = 0) const
    {
        auto constexpr ratio = static_cast<int>(refinementRatio);
        int beyond = ghosts, reach = 0;
        for (int i = 0; i < hybridLevels; ++i)
        {
            beyond = (beyond + ratio - 1) / ratio + extension + stencil;
            reach  = std::max(reach, beyond);
        }
        return reach;
    }
};


/**
 * @brief The cells of the MHD levels below the last one that the fills of the hybrid levels read.
 *
 * These fills read the last MHD level around the first hybrid level (HybridFillReach). Where that
 * level does not cover what they read, SAMRAI makes a temporary level there, filled from the next
 * coarser one, and so on down to level 0. For given boxes of the first hybrid level, this gives the
 * cells read on each of these coarser levels, from the boxes of all ranks: every rank finds the
 * same.
 *
 * SAMRAI extends a box of a temporary level closer than `stencil` cells to the edge of the domain,
 * periodic or not, up to that edge: by stencil - 1 cells at most (`extension`). These cells are
 * filled, hence read, but nothing is refined from them.
 *
 * Built on the levels the hierarchy has at that time (MPI collective).
 */
template<std::size_t dimension>
class CellsReadInRecursions
{
    using Box_t   = core::Box<int, dimension>;
    using Point_t = core::Point<int, dimension>;

public:
    struct Cells
    {
        int level;
        Box_t box;
    };

    CellsReadInRecursions(SAMRAI::hier::PatchHierarchy const& hierarchy, int const lastMHDLevel,
                          HybridFillReach const& reach)
        : reach_{reach}
    {
        for (int ln = 0; ln <= lastMHDLevel; ++ln)
        {
            auto const& level = *hierarchy.getPatchLevel(ln);
            auto const ratio  = level.getRatioToLevelZero();
            auto& onLevel     = levels_.emplace_back();

            auto domain = hierarchy.getGridGeometry()->getPhysicalDomain().getBoundingBox();
            domain.refine(ratio);
            onLevel.domain = phare_box_from<dimension>(domain);
            onLevel.shifts = periodicShifts<dimension>(hierarchy, ratio);
            // a cell beyond a periodic face: a patch holds the nodes of that face too
            auto const period = hierarchy.getGridGeometry()->getPeriodicShift(ratio);
            onLevel.around    = onLevel.domain;
            for (std::size_t d = 0; d < dimension; ++d)
                if (period[d] != 0)
                {
                    onLevel.around.lower[d] -= 1;
                    onLevel.around.upper[d] += 1;
                }

            // level 0 covers the domain
            if (ln == 0)
                continue;
            for (auto const& [box, _] : periodicImagesOfLevelBoxes<dimension>(hierarchy, level))
                if (box * onLevel.around)
                    onLevel.covered.pushBack(samrai_box_from(box));
            onLevel.covered.makeTree();
        }
    }

    /**
     * @brief The cells read on the levels coarser than the last MHD level by the fills around
     * `hybridBoxes`, the boxes of the first hybrid level in cells of the last MHD level. They may
     * go beyond a face of the domain (see images).
     */
    NO_DISCARD std::vector<Cells> operator()(std::vector<Box_t> const& hybridBoxes,
                                             int const extension) const
    {
        std::vector<Cells> cells;
        std::vector<Box_t> read;
        for (auto const& box : hybridBoxes)
            read.push_back(core::grow(box, reach_.cells(extension)));

        for (auto ln = static_cast<int>(levels_.size()) - 1; ln > 0; --ln)
        {
            std::vector<Box_t> readBelow;
            for (auto const& box : read)
                for (auto const& image : images(ln, box))
                {
                    SAMRAI::hier::BoxContainer lacking{samrai_box_from(image)};
                    lacking.removeIntersections(levels_[ln].covered);
                    for (auto const& part : lacking)
                        readBelow.push_back(core::grow(coarsen(phare_box_from<dimension>(part)),
                                                       reach_.stencil + extension));
                }
            for (auto const& box : readBelow)
                cells.push_back({ln - 1, box});
            read = std::move(readBelow);
        }
        return cells;
    }

    //! cells(boxes, extension), with the cells SAMRAI adds near the edge of the domain
    NO_DISCARD auto withExtension(std::vector<Box_t> const& hybridBoxes) const
    {
        return (*this)(hybridBoxes, std::max(0, reach_.stencil - 1));
    }

    //! `box` of level ln and its periodic images, each cut to the domain and one cell beyond the
    //! periodic faces
    NO_DISCARD std::vector<Box_t> images(int const ln, Box_t const& box) const
    {
        std::vector<Box_t> found;
        for (auto const& shift : levels_[ln].shifts)
            if (auto const image = core::shift(box, shift) * levels_[ln].around)
                found.push_back(*image);
        return found;
    }

    //! the direction of the first physical face `box` of level ln goes beyond, and whether it is
    //! the upper one
    NO_DISCARD std::optional<std::pair<std::size_t, bool>> faceCrossed(int const ln,
                                                                       Box_t const& box) const
    {
        auto const& domain = levels_[ln].domain;
        auto const& around = levels_[ln].around;
        for (std::size_t d = 0; d < dimension; ++d)
        {
            bool const isPeriodic = around.lower[d] != domain.lower[d];
            if (!isPeriodic and box.lower[d] < domain.lower[d])
                return std::pair{d, false};
            if (!isPeriodic and box.upper[d] > domain.upper[d])
                return std::pair{d, true};
        }
        return std::nullopt;
    }

private:
    struct Level
    {
        Box_t domain;
        Box_t around; //!< the domain and one cell beyond its periodic faces
        std::vector<Point_t> shifts;
        SAMRAI::hier::BoxContainer covered; //!< its boxes and their periodic images
    };

    HybridFillReach reach_;
    std::vector<Level> levels_;
};

} // namespace PHARE::amr

#endif
