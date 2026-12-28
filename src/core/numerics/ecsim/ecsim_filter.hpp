#ifndef PHARE_CORE_NUMERICS_ECSIM_ECSIM_FILTER_HPP
#define PHARE_CORE_NUMERICS_ECSIM_ECSIM_FILTER_HPP

#include "core/data/field/field_traits.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/numerics/ecsim/mass_matrix.hpp"
#include "core/utilities/scratch.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>


namespace PHARE::core
{
/**
 * @brief EcsimFilter is the smoothing F between the fields of the grid and those the particles
 * read. In every direction of the grid
 *
 *     (F f)_i = w_0 f_i + sum_{m = 1..reach} w_m (f_{i-m} + f_{i+m})
 *
 *     two_pass  1/2, 9/32, 0, -1/32    binomial and compensation: 1 - O(k^4) at long waves
 *     binomial  1/2, 1/4               1 - O(k^2)
 *     none      1
 *
 * the first two being zero for waves of 2 cells, which a particle cannot tell from a constant.
 * A density that alternates from cell to cell then has no electric field to push it back, and one
 * grows at a level border. F is therefore blended with the identity, (1 - blend) F + blend, in
 * every direction: these waves keep a response `blend`.
 *
 * Total energy is conserved for any F if what the particles deposit goes through the transpose of
 * F. On one patch that is not F: F reads `reach` more ghosts than it writes, so its transpose
 * writes `reach` more ghosts than it reads. transpose() scatters where apply() gathers, sweep by
 * sweep in reverse order. The caller then sums its result over the patches.
 *
 * Particles reach `particleReach` ghost nodes: apply() gives these and the physical nodes, and
 * transpose() starts from them.
 */
template<typename GridLayout>
class EcsimFilter
{
    static constexpr auto dimension = GridLayout::dimension;
    static constexpr auto pad       = 3 - dimension;
    using Nodes_t                   = std::array<std::size_t, 3>;

public:
    static constexpr int particleReach = MassMatrix<GridLayout>::reach;
    static constexpr int maxReach      = 3;

    static_assert(GridLayout::options.field_ghost_width >= particleReach + maxReach);

    explicit EcsimFilter(std::string const& name, double const blend = 0.)
    {
        if (name == "two_pass")
            set_({1. / 2, 9. / 32, 0., -1. / 32}, 3, blend);
        else if (name == "binomial")
            set_({1. / 2, 1. / 4, 0., 0.}, 1, blend);
        else if (name != "none")
            throw std::runtime_error("EcsimFilter: unknown filter " + name);
    }

    bool active() const { return reach_ > 0; }

    // w_0 to w_maxReach, in one direction, blend included
    std::array<double, maxReach + 1> const& weights() const { return weights_; }

    // ghost layers of a field read by the particles through the filter
    int ghosts() const { return particleReach + static_cast<int>(reach_); }


    /** out = F in. Reads ghosts() layers of `in`. The other nodes of `out` are left as they are. */
    template<IsField Field>
    void apply(GridLayout const& layout, Field const& in, Field& out) const
    {
        Shape const shape{layout, in};
        Scratch<double> scratch{2 * in.size()};

        double const* src = in.data();
        for (std::size_t d = 0; d < dimension; ++d)
        {
            auto* const dst
                = d == dimension - 1 ? out.data() : scratch.data() + (d % 2) * in.size();
            gather_(src, dst, shape, d);
            src = dst;
        }
    }


    /** field <- transpose(F) field. Reads particleReach ghost layers, fills ghosts() of them and
     * sets the others to 0. */
    template<IsField Field>
    void transpose(GridLayout const& layout, Field& field) const
    {
        Shape const shape{layout, field};
        auto const size = field.size();
        Scratch<double> scratch{2 * size};

        double const* src = field.data();
        if constexpr (dimension == 1)
        {
            std::copy_n(field.data(), size, scratch.data());
            src = scratch.data();
        }
        for (std::size_t d = dimension; d-- > 0;)
        {
            auto* const dst = d == 0 ? field.data() : scratch.data() + (d % 2) * size;
            std::fill_n(dst, size, 0.);
            scatter_(src, dst, shape, d);
            src = dst;
        }
    }


    // each component of a vector field
    template<typename VecField>
        requires(!IsField<VecField>)
    void apply(GridLayout const& layout, VecField const& in, VecField& out) const
    {
        for (std::size_t c = 0; c < 3; ++c)
            apply(layout, in[c], out[c]);
    }

    template<typename VecField>
        requires(!IsField<VecField>)
    void transpose(GridLayout const& layout, VecField& vecfield) const
    {
        for (std::size_t c = 0; c < 3; ++c)
            transpose(layout, vecfield[c]);
    }


private:
    // nodes the particles reach, indexes padded to 3 directions at the front, the last contiguous
    struct Shape
    {
        Shape(GridLayout const& layout, auto const& field)
        {
            Nodes_t nodes{1, 1, 1};
            for (std::size_t d = 0; d < dimension; ++d)
            {
                auto const direction = static_cast<Direction>(d);
                nodes[pad + d]       = field.shape()[d];
                lower[pad + d]       = layout.physicalStartIndex(field, direction) - particleReach;
                upper[pad + d]       = layout.physicalEndIndex(field, direction) + particleReach;
            }
            strides = {nodes[1] * nodes[2], nodes[2], 1};
        }

        Nodes_t lower{0, 0, 0}, upper{0, 0, 0}, strides{};
    };


    // fn(first node of the row, number of nodes) on the nodes sweep d of apply() writes: along the
    // directions still to sweep, the next sweeps need `reach` more on each side
    void forEachRow_(Shape const& shape, std::size_t const d, auto&& fn) const
    {
        auto from = shape.lower, to = shape.upper;
        for (std::size_t e = d + 1; e < dimension; ++e)
        {
            assert(from[pad + e] >= reach_);
            from[pad + e] -= reach_;
            to[pad + e] += reach_;
        }
        for (auto i = from[0]; i <= to[0]; ++i)
            for (auto j = from[1]; j <= to[1]; ++j)
                fn(i * shape.strides[0] + j * shape.strides[1] + from[2], to[2] - from[2] + 1);
    }

    void gather_(double const* const src, double* const dst, Shape const& shape,
                 std::size_t const d) const
    {
        auto const stride = shape.strides[pad + d];
        forEachRow_(shape, d, [&](std::size_t const first, std::size_t const n) {
            double const* const in       = src + first;
            double* __restrict const out = dst + first;
            for (std::size_t k = 0; k < n; ++k)
                out[k] = weights_[0] * in[k];
            for (std::size_t m = 1; m <= reach_; ++m)
            {
                if (weights_[m] == 0.)
                    continue;
                double const* const left  = in - m * stride;
                double const* const right = in + m * stride;
                for (std::size_t k = 0; k < n; ++k)
                    out[k] += weights_[m] * (left[k] + right[k]);
            }
        });
    }

    void scatter_(double const* const src, double* const dst, Shape const& shape,
                  std::size_t const d) const
    {
        auto const stride = shape.strides[pad + d];
        forEachRow_(shape, d, [&](std::size_t const first, std::size_t const n) {
            double const* __restrict const in = src + first;
            double* const out                 = dst + first;
            for (std::size_t k = 0; k < n; ++k)
                out[k] += weights_[0] * in[k];
            for (std::size_t m = 1; m <= reach_; ++m)
            {
                if (weights_[m] == 0.)
                    continue;
                double* const left  = out - m * stride;
                double* const right = out + m * stride;
                for (std::size_t k = 0; k < n; ++k)
                    left[k] += weights_[m] * in[k];
                for (std::size_t k = 0; k < n; ++k)
                    right[k] += weights_[m] * in[k];
            }
        });
    }

    void set_(std::array<double, maxReach + 1> const& weights, std::size_t const reach,
              double const blend)
    {
        for (std::size_t m = 0; m < weights.size(); ++m)
            weights_[m] = (1. - blend) * weights[m] + (m == 0 ? blend : 0.);
        reach_ = reach;
    }

    std::array<double, maxReach + 1> weights_{1., 0., 0., 0.};
    std::size_t reach_ = 0;
};

} // namespace PHARE::core

#endif
