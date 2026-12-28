#ifndef PHARE_AMR_FK_NEW_LEVEL_FILL_HPP
#define PHARE_AMR_FK_NEW_LEVEL_FILL_HPP

#include "amr/fk/border_maps.hpp"
#include "amr/fk/composite_levels.hpp"
#include "amr/fk/level_exchange.hpp"

#include <cstddef>
#include <vector>


namespace PHARE::amr::fk
{
/**
 * E on the patches given, of the resolution of level l, ghosts excluded, from that of the coarser
 * levels: `coarse`, by level from 0, each with a value everywhere it is. As on the borders
 * (addFineFromCoarse): the fill of a gradient is a gradient, so that a new level brings no charge
 * but that of the interpolated field. Where level l - 1 is missing, its values are first filled
 * from level l - 2, and so on: on the border of level l - 1, E already is that fill.
 *
 * fine: the arrays of the local patches. MPI collective.
 */
template<std::size_t dim>
void fillElectricFromCoarser(CompositeLevels<dim> const& levels, std::size_t const l,
                             typename LevelExchange<dim>::Patches const& patches,
                             std::vector<LevelViews<dim>> const& coarse,
                             LevelViews<dim> const& fine)
{
    auto constexpr E = Quantity::electric;
    auto const samplesOf
        = [](auto const& box, auto const c) { return Centering<dim>{E, c}.samplesOf(box); };
    auto mirrors = patches;
    for (auto& mirror : mirrors)
        mirror.box = coarsened(mirror.box);

    std::vector<std::vector<double>> values;
    LevelViews<dim> views;
    std::vector<Box<dim>> boxes; // of the local patches
    for (std::size_t p = 0; p < patches.size(); ++p)
    {
        if (patches[p].rank != levels.rank())
            continue;
        boxes.push_back(patches[p].box);
        auto& patch = views.emplace_back();
        for (std::size_t c = 0; c < nbrComponents(E); ++c)
        {
            auto const samples = samplesOf(mirrors[p].box, c);
            patch.push_back({values.emplace_back(samples.size()).data(), samples});
        }
    }

    if (l > 1)
        fillElectricFromCoarser(levels, l - 1, mirrors, coarse, views);

    LevelExchange<dim> toMirrors{
        mirrors,
        levels[l - 1].patches,
        levels[l - 1].shifts,
        nbrComponents(E),
        levels.rank(),
        [&](auto p, auto c) { return Boxes<dim>{samplesOf(mirrors[p].box, c)}; },
        [&](auto q, auto c) {
            return levels.owned(l - 1, q, {E, c}, levels[l - 1].shifts,
                                [](auto const& box) { return box; });
        }};
    toMirrors(coarse[l - 1], views, LevelExchange<dim>::Mode::copy);

    for (std::size_t i = 0; i < views.size(); ++i)
    {
        LocalMap<dim> map;
        for (std::size_t c = 0; c < nbrComponents(E); ++c)
            addFineFromCoarse(map, E, c, {samplesOf(boxes[i], c)}, fine[i], views[i]);
        map.apply(views[i], fine[i]);
    }
}


/** Samples of the new level l from those the level it replaces has, ghosts excluded: its patches
 * are those of level l of `oldLevels`, and its copies of a sample are equal. MPI collective. */
template<std::size_t dim>
void copyFromOldLevel(CompositeLevels<dim> const& levels, CompositeLevels<dim> const& oldLevels,
                      std::size_t const l, Quantity const quantity, LevelViews<dim> const& old,
                      LevelViews<dim> const& f)
{
    auto const samplesOf = [&](auto const& patches) {
        return [&](auto p, auto c) {
            return Boxes<dim>{Centering<dim>{quantity, c}.samplesOf(patches[p].box)};
        };
    };
    auto const& patches    = levels[l].patches;
    auto const& oldPatches = oldLevels[l].patches;
    LevelExchange<dim> exchange{
        patches,       oldPatches,         levels[l].shifts,     nbrComponents(quantity),
        levels.rank(), samplesOf(patches), samplesOf(oldPatches)};
    exchange(old, f, LevelExchange<dim>::Mode::copy);
}


} // namespace PHARE::amr::fk

#endif
