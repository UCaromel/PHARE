#ifndef PHARE_CORE_NUMERICS_MOMENTS_CLOSED_CELL_DEPOSIT_HPP
#define PHARE_CORE_NUMERICS_MOMENTS_CLOSED_CELL_DEPOSIT_HPP

#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/numerics/interpolator/interpolator.hpp"
#include "core/utilities/point/point.hpp"

#include <array>
#include <cstddef>

namespace PHARE::core
{
/**
 * @brief The share of a particle each cell around it gets, the cells of a block sharing only
 * between themselves: fn(cell, share), the shares adding up to one.
 *
 * The share of a cell is the mean, over its corners, of the weights with which the particle is
 * deposited on the nodes: what the particle adds to the cell averages of the deposited moments.
 * The share of a cell outside the block (inBlock(cell) false) goes to the cell of the particle,
 * which must be in the block. The sums over the block are then those of its particles, whatever
 * is linear in them: mass, momentum, kinetic energy.
 */
template<std::size_t interpOrder, typename Particle_t, typename InBlock, typename Fn>
void forEachShareInBlock(Particle_t const& particle, InBlock const& inBlock, Fn&& fn)
{
    auto constexpr dim     = Particle_t::dimension;
    auto constexpr primal  = QtyCentering::primal;
    auto constexpr nbNodes = nbrPointsSupport(interpOrder);
    auto constexpr nbCells = nbNodes + 1;

    Point<int, dim> const own{particle.iCell};
    Point<int, dim> first;
    std::array<std::array<double, nbCells>, dim> shares;
    for (std::size_t d = 0; d < dim; ++d)
    {
        int const shift
            = Interpolator<dim, interpOrder>::template computeStartLeftShift<QtyCentering, primal>(
                particle.delta[d]);
        std::array<double, nbNodes> nodes;
        Weighter<interpOrder>{}.computeWeight(
            detail::interpolator_relative_position<primal>(particle.delta[d], shift), nodes);

        // cell first + k is between the nodes k - 1 and k of the support
        first[d] = own[d] - shift - 1;
        for (std::size_t k = 0; k < nbCells; ++k)
            shares[d][k] = 0.5 * ((k > 0 ? nodes[k - 1] : 0.) + (k < nbNodes ? nodes[k] : 0.));
    }

    std::size_t nbAll = 1;
    for (std::size_t d = 0; d < dim; ++d)
        nbAll *= nbCells;
    for (std::size_t i = 0; i < nbAll; ++i)
    {
        auto cell    = first;
        double share = 1;
        for (std::size_t d = 0, rest = i; d < dim; ++d, rest /= nbCells)
        {
            cell[d] += static_cast<int>(rest % nbCells);
            share *= shares[d][rest % nbCells];
        }
        fn(inBlock(cell) ? cell : own, share);
    }
}

} // namespace PHARE::core

#endif
