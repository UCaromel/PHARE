#ifndef PHARE_AMR_FK_COMPOSITE_VOLUMES_HPP
#define PHARE_AMR_FK_COMPOSITE_VOLUMES_HPP

#include "amr/fk/composite_levels.hpp"
#include "amr/fk/level_exchange.hpp"

#include <cstddef>


// The volumes (areas in 2D) that samples stand for. For each component those of the unknowns tile
// the domain: with them the field energy is a sum over unknowns, and a uniform B exerts no force on
// E at a border. The scalar products of the solve use them.
namespace PHARE::amr::fk
{
/** E and node fields: adds to the samples of patch p the share of its cells that are not refined,
 * equal between the samples of a cell. CompositeFill::transpose of the result gives the volume of
 * each unknown: what a slaved sample stands for goes to the samples it is computed from. */
template<std::size_t dim>
void addCellVolumes(CompositeLevels<dim> const& levels, std::size_t const l, std::size_t const p,
                    Centering<dim> const& centering, double const cellVolume,
                    View<dim> const& volumes)
{
    std::size_t samplesPerCell = 1;
    for (auto const primal : centering.primal)
        samplesPerCell *= primal ? 2 : 1;

    for (auto const& cells : levels.notRefined(l, levels[l].patches[p].box))
        forEachPoint(cells, [&](auto const& cell) {
            forEachPoint(centering.samplesOf(Box<dim>{cell, cell}), [&](auto const& sample) {
                volumes(sample) += cellVolume / samplesPerCell;
            });
        });
}


/** B: the volume of a face, or cell, that level l advances. 0 on the coarse faces of refined cells,
 * border included: there the fine faces are advanced, and stand for half a coarse cell outside. */
template<std::size_t dim>
double magneticVolume(CompositeLevels<dim> const& levels, std::size_t const l,
                      std::size_t const component, Point<dim> const& sample,
                      double const cellVolume)
{
    Centering<dim> const centering{Quantity::magnetic, component};
    auto const cells = centering.cellsOf(Box<dim>{sample, sample});
    auto const share = 1. / cells.size(); // the 2 cells of a face, or 1

    double volume = 0.;
    bool refined  = false;
    forEachPoint(cells, [&](auto const& cell) {
        Box<dim> const one{cell, cell};
        // half a coarse cell is a fine one, along the normal
        volume += levels.outside(l, one).empty() ? share * cellVolume : cellVolume;
        refined = refined or levels.notRefined(l, one).empty();
    });
    return refined ? 0. : volume;
}

} // namespace PHARE::amr::fk

#endif
