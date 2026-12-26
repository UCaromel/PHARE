#ifndef PHARE_CORE_NUMERICS_ECSIM_MASS_MATRIX_HPP
#define PHARE_CORE_NUMERICS_ECSIM_MASS_MATRIX_HPP

#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/models/quantities/hybrid_quantities.hpp"
#include "core/numerics/ecsim/ecsim_interpolator.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>


namespace PHARE::core::detail
{
// A particle reaches 2^dim nodes of each E component, two per direction. Node n is at offset 0 or 1
// along direction d, the last direction runs first.
template<std::size_t dim>
struct MassMatrixOffset
{
    static constexpr int along(std::size_t const n, std::size_t const d)
    {
        return d < dim ? (n >> (dim - 1 - d)) & 1 : 0;
    }
};


// the nodes of component b in a row of component a, relative to the node of the row
template<std::size_t dim>
struct MassMatrixBlock
{
    static constexpr std::size_t nodes = 1 << dim;

    std::size_t begin = 0; // in the row
    std::array<int, 3> lower{0, 0, 0}, width{1, 1, 1};
    std::array<std::size_t, nodes> offsets{}; // of the nodes of a particle, from the first one

    constexpr std::size_t size() const
    {
        return static_cast<std::size_t>(width[0] * width[1] * width[2]);
    }

    // in the row of `node`, of the node `at` of component b
    constexpr std::size_t index(std::array<int, 3> const& at, std::array<int, 3> const& node) const
    {
        auto const i = at[0] - node[0] - lower[0];
        auto const j = at[1] - node[1] - lower[1];
        auto const k = at[2] - node[2] - lower[2];
        return begin + static_cast<std::size_t>((i * width[1] + j) * width[2] + k);
    }
};


template<std::size_t dim>
struct MassMatrixStencil
{
    using Block                        = MassMatrixBlock<dim>;
    static constexpr std::size_t nodes = Block::nodes;

    static constexpr auto makeBlocks(std::array<std::array<QtyCentering, dim>, 3> const& centerings)
    {
        std::array<std::array<Block, 3>, 3> all{};
        for (std::size_t a = 0; a < 3; ++a)
        {
            std::size_t begin = 0;
            for (std::size_t b = 0; b < 3; ++b)
            {
                auto& block = all[a][b];
                block.begin = begin;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    // dual node i is half a cell right of primal node i
                    bool const same = centerings[a][d] == centerings[b][d];
                    block.lower[d]  = !same and centerings[a][d] == QtyCentering::primal ? -2 : -1;
                    block.width[d]  = same ? 3 : 4;
                }
                for (std::size_t n = 0; n < nodes; ++n)
                {
                    using Offset     = MassMatrixOffset<dim>;
                    block.offsets[n] = static_cast<std::size_t>(
                        (Offset::along(n, 0) * block.width[1] + Offset::along(n, 1))
                            * block.width[2]
                        + Offset::along(n, 2));
                }
                begin += block.size();
            }
        }
        return all;
    }
};
} // namespace PHARE::core::detail


namespace PHARE::core
{
/**
 * @brief MassMatrix holds the response of the particles of one patch to the electric field. The
 * current they carry during a step, deposited on the E nodes, is
 *
 *     J = Jhat + M E,   Jhat_a = sum_p q W S_a (alpha v)_a
 *                       M_ab   = sum_p q W beta S_a alpha_ab S_b
 *
 * with S the weights each E component is gathered with, W the weight of the particle, alpha its
 * rotation (see ecsimRotation) and beta = q dt / (2 m).
 *
 * The particles are in the cells of the patch. At order 1 their weights reach one node beyond its
 * physical nodes: `reach` ghost nodes are read by apply, and written by accumulate and apply. The
 * caller sums them over the patches sharing them.
 *
 * Storage: per component a and node, one row with the blocks b = x, y, z, each a small box of
 * nodes around it (3 nodes wide along a direction where a and b have the same centering, 4 if
 * not): 31 values per cell in 1D, 107 in 2D.
 */
template<typename GridLayout>
class MassMatrix
{
public:
    static constexpr std::size_t dimension    = GridLayout::dimension;
    static constexpr std::size_t interp_order = GridLayout::options.interp_order;
    static constexpr int reach                = 1;

    static_assert(interp_order == 1, "MassMatrix: order 1 only");

    using Interpolator_t = EcsimInterpolator<dimension, interp_order>;


    explicit MassMatrix(GridLayout const& layout)
    {
        for (std::size_t c = 0; c < 3; ++c)
        {
            auto& box = boxes_[c];
            for (std::size_t d = 0; d < dimension; ++d)
            {
                auto const direction = static_cast<Direction>(d);
                auto const qty       = quantities[c];
                box.lower[d]  = static_cast<int>(layout.physicalStartIndex(qty, direction)) - reach;
                box.upper[d]  = static_cast<int>(layout.physicalEndIndex(qty, direction)) + reach;
                auto const nd = layout.allocSize(qty)[d];
                box.alloc[d]  = static_cast<int>(nd);
            }
            values_[c].resize(box.size() * rowSize[c]);
        }
    }

    void zero()
    {
        for (auto& v : values_)
            std::ranges::fill(v, 0.);
    }


    /** adds the particles to the matrix, and their Jhat to J. They rotate in B. */
    template<typename Particles, typename VecField>
    void accumulate(Particles const& particles, GridLayout const& layout, VecField const& B,
                    VecField& J, double const charge, double const beta)
    {
        Interpolator_t interpolator;
        std::array<std::array<int, 3>, 3> start{};       // first node of each component
        std::array<std::array<double, nodes>, 3> weight; // of the nodes of each component

        for (auto const& particle : particles)
        {
            interpolator.locate(particle, layout);
            auto const alpha = ecsimRotation(interpolator.template gatherB<GridLayout>(B), beta);
            auto const& v    = particle.v;

            for (std::size_t c = 0; c < 3; ++c)
            {
                std::array<std::array<double, 2>, 3> w{{{1., 0.}, {1., 0.}, {1., 0.}}};
                for (std::size_t d = 0; d < dimension; ++d)
                {
                    start[c][d] = static_cast<int>(interpolator.start(centerings[c][d])[d]);
                    w[d]        = interpolator.weights(centerings[c][d])[d];
                }
                for (std::size_t n = 0; n < nodes; ++n)
                    weight[c][n] = w[0][offset(n, 0)] * w[1][offset(n, 1)] * w[2][offset(n, 2)];
            }

            auto const qW = charge * particle.weight;
            for (std::size_t a = 0; a < 3; ++a)
            {
                auto const current
                    = qW * (alpha[a][0] * v[0] + alpha[a][1] * v[1] + alpha[a][2] * v[2]);
                auto* const Ja = J[a].data();

                for (std::size_t n = 0; n < nodes; ++n)
                {
                    std::array<int, 3> node = start[a];
                    for (std::size_t d = 0; d < dimension; ++d)
                        node[d] += offset(n, d);

                    Ja[boxes_[a].fieldIndex(node)] += current * weight[a][n];

                    auto* const row = &values_[a][boxes_[a].rowIndex(node) * rowSize[a]];
                    auto const coef = qW * beta * weight[a][n];
                    for (std::size_t b = 0; b < 3; ++b)
                    {
                        auto const& block = blocks[a][b];
                        auto const coef_b = coef * alpha[a][b];
                        auto* const first = row + block.index(start[b], node);
                        for (std::size_t m = 0; m < nodes; ++m)
                            first[block.offsets[m]] += coef_b * weight[b][m];
                    }
                }
            }
        }
    }


    /** Y = M E on the physical nodes of the patch and `reach` ghosts, Y = 0 on the others */
    template<typename VecField>
    void apply(VecField const& E, VecField& Y) const
    {
        for (std::size_t a = 0; a < 3; ++a)
        {
            auto const& box = boxes_[a];
            auto* const out = Y[a].data();
            std::fill(out, out + Y[a].size(), 0.);

            auto const* row = values_[a].data();
            std::array<int, 3> node;
            for (node[0] = box.lower[0]; node[0] <= box.upper[0]; ++node[0])
                for (node[1] = box.lower[1]; node[1] <= box.upper[1]; ++node[1])
                    for (node[2] = box.lower[2]; node[2] <= box.upper[2]; ++node[2])
                    {
                        double sum = 0.;
                        for (std::size_t b = 0; b < 3; ++b)
                            sum += rowTimes_(row, blocks[a][b], node, E[b].data(), boxes_[b]);
                        out[box.fieldIndex(node)] = sum;
                        row += rowSize[a];
                    }
        }
    }

    std::size_t bytes() const
    {
        return (values_[0].capacity() + values_[1].capacity() + values_[2].capacity())
               * sizeof(double);
    }


private:
    using Scalar = HybridQuantity::Scalar;

    using Stencil = detail::MassMatrixStencil<dimension>;
    using Block   = Stencil::Block;

    static constexpr std::array quantities{Scalar::Ex, Scalar::Ey, Scalar::Ez};
    static constexpr std::array<std::array<QtyCentering, dimension>, 3> centerings{
        GridLayout::centering(Scalar::Ex), GridLayout::centering(Scalar::Ey),
        GridLayout::centering(Scalar::Ez)};

    static constexpr auto nodes  = Stencil::nodes;
    static constexpr auto blocks = Stencil::makeBlocks(centerings);

    static constexpr int offset(std::size_t const n, std::size_t const d)
    {
        return detail::MassMatrixOffset<dimension>::along(n, d);
    }

    static constexpr std::array<std::size_t, 3> rowSize{blocks[0][2].begin + blocks[0][2].size(),
                                                        blocks[1][2].begin + blocks[1][2].size(),
                                                        blocks[2][2].begin + blocks[2][2].size()};


    // physical nodes of a component grown by `reach`, and the shape of its array
    struct NodeBox
    {
        std::array<int, 3> lower{0, 0, 0}, upper{0, 0, 0}, alloc{1, 1, 1};

        std::size_t size() const
        {
            std::size_t s = 1;
            for (std::size_t d = 0; d < 3; ++d)
                s *= static_cast<std::size_t>(upper[d] - lower[d] + 1);
            return s;
        }
        std::size_t rowIndex(std::array<int, 3> const& node) const
        {
            return static_cast<std::size_t>(
                ((node[0] - lower[0]) * (upper[1] - lower[1] + 1) + node[1] - lower[1])
                    * (upper[2] - lower[2] + 1)
                + node[2] - lower[2]);
        }
        std::size_t fieldIndex(std::array<int, 3> const& node) const
        {
            return static_cast<std::size_t>((node[0] * alloc[1] + node[1]) * alloc[2] + node[2]);
        }
    };


    // the part of a row in block b, without the nodes out of reach: no particle has put anything
    // there, and their values may not exist
    static double rowTimes_(double const* row, Block const& block, std::array<int, 3> const& node,
                            double const* field, NodeBox const& box)
    {
        std::array<int, 3> first, last;
        for (std::size_t d = 0; d < 3; ++d)
        {
            first[d] = std::max(node[d] + block.lower[d], box.lower[d]);
            last[d]  = std::min(node[d] + block.lower[d] + block.width[d] - 1, box.upper[d]);
        }

        double sum = 0.;
        for (int i = first[0]; i <= last[0]; ++i)
            for (int j = first[1]; j <= last[1]; ++j)
            {
                auto const* m = row + block.index({i, j, first[2]}, node);
                auto const* e = field + box.fieldIndex({i, j, first[2]});
                for (int k = 0; k <= last[2] - first[2]; ++k)
                    sum += m[k] * e[k];
            }
        return sum;
    }


    std::array<NodeBox, 3> boxes_;
    std::array<std::vector<double>, 3> values_;
};

} // namespace PHARE::core

#endif
