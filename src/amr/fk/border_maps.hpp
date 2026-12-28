#ifndef PHARE_AMR_FK_BORDER_MAPS_HPP
#define PHARE_AMR_FK_BORDER_MAPS_HPP

#include "amr/fk/composite_levels.hpp"
#include "amr/fk/level_exchange.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>


// What the samples of a fine level and those of the coarser level give each other, on one fine
// patch and its mirror: the same patch seen with coarse cells, and a few more around.
namespace PHARE::amr::fk
{
/** to = map from, a few terms per sample. One loop gives the map and its transpose. */
template<std::size_t dim>
class LocalMap
{
    struct Term
    {
        std::size_t component, index;
        double weight;
    };
    struct Row
    {
        std::size_t component, index, end;
    };

public:
    void addRow(std::vector<View<dim>> const& to, std::size_t const component,
                Point<dim> const& sample)
    {
        rows_.push_back({component, to[component].index(sample), terms_.size()});
    }

    // to the last row
    void addTerm(std::vector<View<dim>> const& from, std::size_t const component,
                 Point<dim> const& sample, double const weight)
    {
        addTerm(component, from[component].index(sample), weight);
    }

    void addTerm(std::size_t const component, std::size_t const index, double const weight)
    {
        if (weight == 0.)
            return;
        terms_.push_back({component, index, weight});
        rows_.back().end = terms_.size();
    }

    // to = map from, on the samples of the map
    void apply(std::vector<View<dim>> const& from, std::vector<View<dim>> const& to) const
    {
        forEachRow_([&](Row const& row, auto const& terms) {
            to[row.component].data[row.index] = sum_(terms, from);
        });
    }

    // to = keep to + map from, with a `keep` for each row, in their order
    void apply(std::vector<View<dim>> const& from, std::vector<View<dim>> const& to,
               std::vector<double> const& keep) const
    {
        auto k = keep.begin();
        forEachRow_([&](Row const& row, auto const& terms) {
            auto& value = to[row.component].data[row.index];
            value       = *k++ * value + sum_(terms, from);
        });
    }

    // from += transpose(map) to, then to = 0 on the samples of the map
    void moveTransposed(std::vector<View<dim>> const& to, std::vector<View<dim>> const& from) const
    {
        forEachRow_([&](Row const& row, auto const& terms) {
            auto& value = to[row.component].data[row.index];
            give_(terms, value, from);
            value = 0.;
        });
    }

    // the transpose of apply with `keep`: from += transpose(map) to, then to = keep to
    void moveTransposed(std::vector<View<dim>> const& to, std::vector<View<dim>> const& from,
                        std::vector<double> const& keep) const
    {
        auto k = keep.begin();
        forEachRow_([&](Row const& row, auto const& terms) {
            auto& value = to[row.component].data[row.index];
            give_(terms, value, from);
            value *= *k++;
        });
    }

private:
    static double sum_(auto const& terms, std::vector<View<dim>> const& from)
    {
        double sum = 0.;
        for (auto const& term : terms)
            sum += term.weight * from[term.component].data[term.index];
        return sum;
    }

    static void give_(auto const& terms, double const value, std::vector<View<dim>> const& from)
    {
        for (auto const& term : terms)
            from[term.component].data[term.index] += term.weight * value;
    }

    void forEachRow_(auto&& fn) const
    {
        std::size_t begin = 0;
        for (auto const& row : rows_)
        {
            fn(row, std::span{terms_.data() + begin, row.end - begin});
            begin = row.end;
        }
    }

    std::vector<Row> rows_;
    std::vector<Term> terms_;
};


// products of one-directional stencils: fn(sample, weight)
template<std::size_t dim>
void forEachProduct(std::array<std::vector<std::pair<int, double>>, dim> const& stencils, auto&& fn)
{
    Box<dim> choices;
    for (std::size_t d = 0; d < dim; ++d)
    {
        choices.lower[d] = 0;
        choices.upper[d] = static_cast<int>(stencils[d].size()) - 1;
    }
    forEachPoint(choices, [&](auto const& choice) {
        Point<dim> sample;
        double weight = 1.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            sample[d] = stencils[d][choice[d]].first;
            weight *= stencils[d][choice[d]].second;
        }
        fn(sample, weight);
    });
}


/** The coarse samples a fine sample of E, or of a node field, is interpolated from: the gradient of
 * the bilinear fill of nodes. A component of E is constant along itself in a coarse cell, linear
 * across. fn(coarse sample, weight) */
template<std::size_t dim>
void forEachCoarseOf(Centering<dim> const& centering, Point<dim> const& sample, auto&& fn)
{
    std::array<std::vector<std::pair<int, double>>, dim> stencils;
    for (std::size_t d = 0; d < dim; ++d)
    {
        int const below = sample[d] >> 1;
        if (!centering.primal[d] or sample[d] % 2 == 0)
            stencils[d] = {{below, 1.}};
        else
            stencils[d] = {{below, 0.5}, {below + 1, 0.5}};
    }
    forEachProduct<dim>(stencils, fn);
}

// the same for B, multilinear
template<std::size_t dim>
void forEachCoarseOfB(Centering<dim> const& centering, Point<dim> const& sample, auto&& fn)
{
    std::array<std::vector<std::pair<int, double>>, dim> stencils;
    for (std::size_t d = 0; d < dim; ++d)
    {
        int const coarse = sample[d] >> 1;
        bool const odd   = sample[d] % 2 != 0;
        if (!centering.primal[d]) // a quarter of a coarse cell from the coarse sample
            stencils[d] = {{coarse, 0.75}, {odd ? coarse + 1 : coarse - 1, 0.25}};
        else if (odd)
            stencils[d] = {{coarse, 0.5}, {coarse + 1, 0.5}};
        else
            stencils[d] = {{coarse, 1.}};
    }
    forEachProduct<dim>(stencils, fn);
}


/** Fine E, or node field, on and beyond the border, from the coarse one. Reads coarse samples of
 * cells that are not refined only */
template<std::size_t dim>
void addFineFromCoarse(LocalMap<dim>& map, Quantity const quantity, std::size_t const component,
                       Boxes<dim> const& samples, std::vector<View<dim>> const& fine,
                       std::vector<View<dim>> const& mirror)
{
    Centering<dim> const centering{quantity, component};
    for (auto const& box : samples)
        forEachPoint(box, [&](auto const& sample) {
            map.addRow(fine, component, sample);
            forEachCoarseOf(centering, sample, [&](auto const& coarse, double const weight) {
                map.addTerm(mirror, component, coarse, weight);
            });
        });
}


/**
 * Coarse E, or node field, on samples that touch refined cells only, from the fine one: the
 * gradient of the nodes averaged with 1/4 1/2 1/4 along each direction, while the nodes on the
 * border keep their value. Reads the fine samples up to 1 from the coarse one.
 *
 * Injecting the fine E instead conserves energy as well, but its transpose puts the charge of the
 * coarse particles on every second fine node, which filtered fine particles cannot screen.
 *
 * isInside(node): the coarse node touches refined cells only.
 */
template<std::size_t dim>
void addCoarseFromFine(LocalMap<dim>& map, Quantity const quantity, std::size_t const component,
                       Boxes<dim> const& samples, std::vector<View<dim>> const& mirror,
                       std::vector<View<dim>> const& fine, auto&& isInside)
{
    using Stencil    = std::vector<std::pair<int, double>>;
    auto const nodes = [](int const coarse) {
        return Stencil{{2 * coarse - 1, 0.25}, {2 * coarse, 0.5}, {2 * coarse + 1, 0.25}};
    };
    bool const isEdge = quantity == Quantity::electric and component < dim;

    auto const addEdge = [&](Point<dim> const& sample) {
        auto const along = component;
        auto end         = sample;
        ++end[along];
        std::array const inside{isInside(sample), isInside(end)};

        // from a node average to the next one, along the edge
        int const first = 2 * sample[along];
        std::array<Stencil, dim> stencils;
        stencils[along]     = {{first - 1, inside[0] ? 0.125 : 0.},
                               {first, inside[0] ? 0.375 : 0.5},
                               {first + 1, inside[1] ? 0.375 : 0.5},
                               {first + 2, inside[1] ? 0.125 : 0.}};
        bool const averaged = inside[0] or inside[1];
        for (std::size_t d = 0; d < dim; ++d)
            if (d != along)
                stencils[d] = averaged ? nodes(sample[d]) : Stencil{{2 * sample[d], 1.}};
        forEachProduct<dim>(stencils, [&](auto const& at, double const weight) {
            map.addTerm(fine, along, at, weight);
        });

        // from the value of an end on the border to its average across the edge
        for (std::size_t side = 0; averaged and side < 2; ++side)
        {
            if (inside[side])
                continue;
            double const sign = side == 0 ? 1. : -1.;
            stencils[along]   = {{first + 2 * static_cast<int>(side), 1.}};
            for (std::size_t across = 0; across < dim; ++across)
            {
                if (across == along)
                    continue;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    int const node = 2 * sample[d];
                    if (d == across)
                        stencils[d] = {{node, 0.125 * sign}, {node - 1, -0.125 * sign}};
                    else if (d != along) // 3D: half with the other average before, half after
                        stencils[d] = {{node - 1, 0.125}, {node, 0.75}, {node + 1, 0.125}};
                }
                forEachProduct<dim>(stencils, [&](auto const& at, double const weight) {
                    map.addTerm(fine, across, at, weight);
                });
            }
        }
    };

    for (auto const& box : samples)
        forEachPoint(box, [&](auto const& sample) {
            map.addRow(mirror, component, sample);
            if (isEdge)
                return addEdge(sample);
            std::array<Stencil, dim> stencils;
            for (std::size_t d = 0; d < dim; ++d)
                stencils[d] = nodes(sample[d]);
            forEachProduct<dim>(stencils, [&](auto const& at, double const weight) {
                map.addTerm(fine, component, at, weight);
            });
        });
}


// coarse B on the faces of refined cells: the mean of the fine ones on the same face
template<std::size_t dim>
void addCoarseBFromFine(LocalMap<dim>& map, std::size_t const component, Boxes<dim> const& samples,
                        std::vector<View<dim>> const& mirror, std::vector<View<dim>> const& fine)
{
    Centering<dim> const centering{Quantity::magnetic, component};
    for (auto const& box : samples)
        forEachPoint(box, [&](auto const& sample) {
            std::array<std::vector<std::pair<int, double>>, dim> stencils;
            for (std::size_t d = 0; d < dim; ++d)
                if (centering.primal[d])
                    stencils[d] = {{2 * sample[d], 1.}};
                else
                    stencils[d] = {{2 * sample[d], 0.5}, {2 * sample[d] + 1, 0.5}};
            map.addRow(mirror, component, sample);
            forEachProduct<dim>(stencils, [&](auto const& at, double const weight) {
                map.addTerm(fine, component, at, weight);
            });
        });
}


// fine B beyond the border: multilinear in the coarse ones
template<std::size_t dim>
void addFineBFromCoarse(LocalMap<dim>& map, std::size_t const component, Boxes<dim> const& samples,
                        std::vector<View<dim>> const& fine, std::vector<View<dim>> const& mirror)
{
    Centering<dim> const centering{Quantity::magnetic, component};
    for (auto const& box : samples)
        forEachPoint(box, [&](auto const& sample) {
            map.addRow(fine, component, sample);
            forEachCoarseOfB(centering, sample, [&](auto const& at, double const weight) {
                map.addTerm(mirror, component, at, weight);
            });
        });
}


/**
 * Fine normal B on the border, as the particles read it: the coarse one, with its centered slope
 * along the border. E is linear along a coarse edge there, so the fine faces of one coarse face all
 * change at the same rate and their differences keep their t = 0 value for ever. Their mean is
 * right, hence this.
 */
template<std::size_t dim>
void addBorderBFromCoarse(LocalMap<dim>& map, std::size_t const component,
                          Boxes<dim> const& samples, std::vector<View<dim>> const& fine,
                          std::vector<View<dim>> const& mirror)
{
    for (auto const& box : samples)
        forEachPoint(box, [&](auto const& sample) {
            auto coarse = sample;
            for (std::size_t d = 0; d < dim; ++d)
                coarse[d] >>= 1;
            map.addRow(fine, component, sample);
            map.addTerm(mirror, component, coarse, 1.);
            for (std::size_t d = 0; d < dim; ++d)
            {
                if (d == component)
                    continue;
                double const slope = sample[d] % 2 != 0 ? 0.125 : -0.125;
                auto next = coarse, previous = coarse;
                ++next[d];
                --previous[d];
                map.addTerm(mirror, component, next, slope);
                map.addTerm(mirror, component, previous, -slope);
            }
        });
}

} // namespace PHARE::amr::fk

#endif
