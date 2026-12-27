#ifndef PHARE_AMR_FK_HIERARCHY_LEVELS_HPP
#define PHARE_AMR_FK_HIERARCHY_LEVELS_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "core/data/grid/gridlayoutdefs.hpp"

#include "amr/fk/composite_levels.hpp"
#include "amr/fk/level_exchange.hpp"
#include "amr/resources_manager/amr_utils.hpp"
#include "amr/utilities/box/amr_box.hpp"

#include <SAMRAI/hier/IntVector.h>
#include <SAMRAI/hier/PatchHierarchy.h>
#include <SAMRAI/hier/PatchLevel.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>


// CompositeLevels and its arrays from a SAMRAI hierarchy
namespace PHARE::amr::fk
{
// MPI collective. To be made again after a regrid
template<std::size_t dim>
CompositeLevels<dim> compositeLevelsOf(SAMRAI::hier::PatchHierarchy const& hierarchy)
{
    std::vector<std::vector<typename CompositeLevels<dim>::Patch>> levels;
    for (int l = 0; l < hierarchy.getNumberOfLevels(); ++l)
    {
        auto& level         = levels.emplace_back();
        auto const boxLevel = hierarchy.getPatchLevel(l)->getBoxLevel();
        for (auto const& box : boxLevel->getGlobalizedVersion().getGlobalBoxes())
            if (!box.isPeriodicImage())
                level.push_back({phare_box_from<dim>(box), box.getOwnerRank()});
    }

    auto const shift = hierarchy.getGridGeometry()->getPeriodicShift(
        SAMRAI::hier::IntVector::getOne(hierarchy.getDim()));
    Point<dim> period;
    for (std::size_t d = 0; d < dim; ++d)
        if (period[d] = shift[d]; period[d] == 0)
            throw std::runtime_error("compositeLevelsOf: the domain must be periodic");
    return {std::move(levels), period,
            hierarchy.getPatchLevel(0)->getBoxLevel()->getMPI().getRank()};
}


/** the arrays of a field, or vector field, on the patches of level l, in the order of `levels`.
 * They stay valid as long as the patches */
template<typename GridLayout>
auto levelViews(CompositeLevels<GridLayout::dimension> const& levels, std::size_t const l,
                SAMRAI::hier::PatchLevel& level, auto& resourcesManager, auto& resource,
                Quantity const quantity)
{
    auto constexpr dim       = GridLayout::dimension;
    auto constexpr nbrGhosts = static_cast<int>(GridLayout::options.field_ghost_width);
    auto const& local        = levels[l].local;

    LevelViews<dim> views(local.size());
    for (auto& patch : resourcesManager.enumerate(level, resource))
    {
        auto const box = phare_box_from<dim>(patch->getBox());
        auto const it  = std::ranges::find_if(
            local, [&](auto const p) { return levels[l].patches[p].box == box; });
        if (it == local.end())
            throw std::runtime_error("levelViews: the levels are not those of the hierarchy");

        auto& components = views[it - local.begin()];
        auto const add   = [&](auto& field, std::size_t const c) {
            components.push_back(
                {field.data(), Centering<dim>{quantity, c}.samplesOf(grown(box, nbrGhosts))});
        };
        if constexpr (requires { resource.components(); })
            for (std::size_t c = 0; c < 3; ++c)
                add(resource[c], c);
        else
            add(resource, 0);
    }
    return views;
}

} // namespace PHARE::amr::fk

#endif
