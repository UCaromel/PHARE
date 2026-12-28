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
 * E on the patches of level l of `levels`, ghosts excluded, from that of level l - 1, which has a
 * value everywhere. As on the borders (addFineFromCoarse): the fill of a gradient is a gradient, so
 * that a new level brings no charge but that of the interpolated field. MPI collective.
 */
template<std::size_t dim>
void fillElectricFromCoarser(CompositeLevels<dim> const& levels, std::size_t const l,
                             LevelViews<dim> const& coarse, LevelViews<dim> const& fine)
{
    auto constexpr E = Quantity::electric;
    auto const samplesOf
        = [](auto const& box, auto const c) { return Centering<dim>{E, c}.samplesOf(box); };
    auto const& patches = levels[l].patches;
    auto const& from    = levels[l - 1].patches;
    auto mirrors        = patches;
    for (auto& mirror : mirrors)
        mirror.box = coarsened(mirror.box);

    LevelExchange<dim> toMirrors{
        mirrors,
        from,
        levels[l - 1].shifts,
        nbrComponents(E),
        levels.rank(),
        [&](auto p, auto c) { return Boxes<dim>{samplesOf(mirrors[p].box, c)}; },
        [&](auto q, auto c) {
            return levels.owned(l - 1, q, {E, c}, levels[l - 1].shifts,
                                [](auto const& box) { return box; });
        }};

    std::vector<std::vector<double>> values;
    LevelViews<dim> views;
    for (auto const p : levels[l].local)
    {
        auto& patch = views.emplace_back();
        for (std::size_t c = 0; c < nbrComponents(E); ++c)
        {
            auto const samples = samplesOf(mirrors[p].box, c);
            patch.push_back({values.emplace_back(samples.size()).data(), samples});
        }
    }
    toMirrors(coarse, views, LevelExchange<dim>::Mode::copy);

    for (std::size_t i = 0; i < views.size(); ++i)
    {
        LocalMap<dim> map;
        for (std::size_t c = 0; c < nbrComponents(E); ++c)
            addFineFromCoarse(map, E, c, {samplesOf(patches[levels[l].local[i]].box, c)}, fine[i],
                              views[i]);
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
