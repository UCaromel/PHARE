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


/**
 * Before the patches of level l are replaced, or read to fill a new level: the normal B of its
 * border faces that end inside, between two cells of `within`. The fine faces of one coarse face
 * have changed at the same rate since the border is there (addBorderBFromCoarse), their differences
 * are out of date and nothing would ever repair them. They become those the particles read. The
 * mean over the coarse face stays.
 *
 * B of level l - 1 has a value everywhere, under level l too. within: cells of level l, boxes that
 * may overlap. Returns, for each local patch, the coarse cells inside that have such a face: their
 * inner faces must be corrected for div B to stay 0. MPI collective.
 */
template<std::size_t dim>
std::vector<Boxes<dim>> rebuildOldBorderB(CompositeLevels<dim> const& levels, std::size_t const l,
                                          Boxes<dim> const& within, LevelViews<dim> const& coarse,
                                          LevelViews<dim> const& fine)
{
    std::vector<Boxes<dim>> corrected(levels[l].local.size());
    if constexpr (dim == 1) // one fine face in a coarse one
        return corrected;

    auto constexpr B    = Quantity::magnetic;
    auto const& patches = levels[l].patches;
    auto mirrors        = patches;
    for (auto& mirror : mirrors)
        mirror.box = coarsened(mirror.box);
    // and those next to a face, for the slopes
    auto const samplesOf = [&](auto const p, auto const c) {
        return Centering<dim>{B, c}.samplesOf(grown(mirrors[p].box, 1));
    };
    LevelExchange<dim> toMirrors{mirrors,
                                 levels[l - 1].patches,
                                 levels[l - 1].shifts,
                                 dim,
                                 levels.rank(),
                                 [&](auto p, auto c) { return Boxes<dim>{samplesOf(p, c)}; },
                                 [&](auto q, auto c) {
                                     return levels.owned(l - 1, q, {B, c}, levels[l - 1].shifts,
                                                         [](auto const& box) { return box; });
                                 }};

    std::vector<std::vector<double>> values;
    LevelViews<dim> views;
    for (auto const p : levels[l].local)
    {
        auto& patch = views.emplace_back();
        for (std::size_t c = 0; c < dim; ++c)
            patch.push_back({values.emplace_back(samplesOf(p, c).size()).data(), samplesOf(p, c)});
    }
    toMirrors(coarse, views, LevelExchange<dim>::Mode::copy);

    PatchFinder<dim> const finder{within};
    auto const isWithin = [&](Box<dim> const& cells) {
        Boxes<dim> left{cells};
        for (auto const& [i, s] : finder.near(cells, levels[l].shifts))
            left = without(left, core::shift(within[i], levels[l].shifts[s]));
        return left.empty();
    };

    for (std::size_t i = 0; i < views.size(); ++i)
        for (std::size_t c = 0; c < dim; ++c)
            for (int const side : {0, 1})
            {
                auto layer = mirrors[levels[l].local[i]].box; // along the side, inside
                (side == 0 ? layer.upper : layer.lower)[c]
                    = (side == 0 ? layer.lower : layer.upper)[c];
                forEachPoint(layer, [&](auto const& cell) {
                    Box<dim> const inside{cell, cell};
                    auto beyond = inside;
                    beyond.lower[c] += 2 * side - 1;
                    beyond.upper[c] = beyond.lower[c];
                    if (levels.outside(l, refined(beyond)).empty() or !isWithin(refined(beyond))
                        or !isWithin(refined(inside)))
                        return;

                    auto faces     = refined(inside);
                    faces.lower[c] = faces.upper[c] = 2 * (cell[c] + side);
                    auto const& normal              = fine[i][c];
                    auto const mean                 = [&] {
                        double sum = 0.;
                        forEachPoint(faces, [&](auto const& face) { sum += normal(face); });
                        return sum / static_cast<double>(faces.size());
                    };
                    auto const kept = mean();
                    LocalMap<dim> map;
                    addBorderBFromCoarse(map, c, {faces}, fine[i], views[i]);
                    map.apply(views[i], fine[i]);
                    auto const away = kept - mean();
                    forEachPoint(faces, [&](auto const& face) { normal(face) += away; });

                    if (!contains(corrected[i], cell))
                        corrected[i].push_back(inside);
                });
            }
    return corrected;
}

} // namespace PHARE::amr::fk

#endif
