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
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>


// CompositeLevels and its arrays from a SAMRAI hierarchy
namespace PHARE::amr::fk
{
// of a level, on all ranks. MPI collective
template<std::size_t dim>
auto patchesOf(SAMRAI::hier::PatchLevel const& level)
{
    std::vector<typename CompositeLevels<dim>::Patch> patches;
    for (auto const& box : level.getBoxLevel()->getGlobalizedVersion().getGlobalBoxes())
        if (!box.isPeriodicImage())
            patches.push_back({phare_box_from<dim>(box), box.getOwnerRank()});
    return patches;
}


/** MPI collective. To be made again after a regrid.
 *
 * finest: if given, only up to this one of the levels that are or were in the hierarchy, on top of
 * the coarser ones of the hierarchy */
template<std::size_t dim>
CompositeLevels<dim> compositeLevelsOf(SAMRAI::hier::PatchHierarchy const& hierarchy,
                                       std::shared_ptr<SAMRAI::hier::PatchLevel> const& finest
                                       = nullptr,
                                       Nesting const nesting = Nesting::checked)
{
    int const nbrLevels = finest ? finest->getLevelNumber() + 1 : hierarchy.getNumberOfLevels();
    std::vector<std::vector<typename CompositeLevels<dim>::Patch>> levels;
    for (int l = 0; l < nbrLevels; ++l)
    {
        bool const isGiven = finest and l == nbrLevels - 1;
        levels.push_back(patchesOf<dim>(*(isGiven ? finest : hierarchy.getPatchLevel(l))));
    }

    auto const shift = hierarchy.getGridGeometry()->getPeriodicShift(
        SAMRAI::hier::IntVector::getOne(hierarchy.getDim()));
    Point<dim> period;
    for (std::size_t d = 0; d < dim; ++d)
        if (period[d] = shift[d]; period[d] == 0)
            throw std::runtime_error("compositeLevelsOf: the domain must be periodic");
    return {std::move(levels), period,
            hierarchy.getPatchLevel(0)->getBoxLevel()->getMPI().getRank(), nesting};
}


/** fn(local patch of `levels`, patch) for the patches of level l, on which `resources` are set */
template<std::size_t dim>
void forEachLocalPatch(CompositeLevels<dim> const& levels, std::size_t const l,
                       SAMRAI::hier::PatchLevel& level, auto& resourcesManager, auto&& fn,
                       auto&... resources)
{
    auto const& local = levels[l].local;
    for (auto& patch : resourcesManager.enumerate(level, resources...))
    {
        auto const box = phare_box_from<dim>(patch->getBox());
        auto const it  = std::ranges::find_if(
            local, [&](auto const p) { return levels[l].patches[p].box == box; });
        if (it == local.end())
            throw std::runtime_error("forEachLocalPatch: the levels are not of the hierarchy");
        fn(static_cast<std::size_t>(it - local.begin()), *patch);
    }
}


// of a field of a patch, ghosts included
template<typename GridLayout>
auto viewOf(auto& field, Box<GridLayout::dimension> const& patchBox, Quantity const quantity,
            std::size_t const component)
{
    auto constexpr dim       = GridLayout::dimension;
    auto constexpr nbrGhosts = static_cast<int>(GridLayout::options.field_ghost_width);
    View<dim> const view{field.data(),
                         Centering<dim>{quantity, component}.samplesOf(grown(patchBox, nbrGhosts))};
    if (view.box.size() != field.size())
        throw std::runtime_error("viewOf: the array of " + field.name()
                                 + " is not that of its quantity");
    return view;
}


/** the arrays of a field, or vector field, on the patches of level l, in the order of `levels`.
 * They stay valid as long as the patches */
template<typename GridLayout>
auto levelViews(CompositeLevels<GridLayout::dimension> const& levels, std::size_t const l,
                SAMRAI::hier::PatchLevel& level, auto& resourcesManager, auto& resource,
                Quantity const quantity)
{
    auto constexpr dim = GridLayout::dimension;
    LevelViews<dim> views(levels[l].local.size());
    forEachLocalPatch(
        levels, l, level, resourcesManager,
        [&](auto const i, auto const&) {
            auto const& box = levels[l].patches[levels[l].local[i]].box;
            if constexpr (requires { resource.components(); })
                for (std::size_t c = 0; c < 3; ++c)
                    views[i].push_back(viewOf<GridLayout>(resource[c], box, quantity, c));
            else
                views[i].push_back(viewOf<GridLayout>(resource, box, quantity, 0));
        },
        resource);
    return views;
}

} // namespace PHARE::amr::fk

#endif
