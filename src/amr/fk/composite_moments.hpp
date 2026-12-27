#ifndef PHARE_AMR_FK_COMPOSITE_MOMENTS_HPP
#define PHARE_AMR_FK_COMPOSITE_MOMENTS_HPP

#include "amr/fk/composite_fill.hpp"
#include "amr/fk/composite_levels.hpp"
#include "amr/fk/composite_unknowns.hpp"

#include <cstddef>
#include <vector>


namespace PHARE::amr::fk
{
/**
 * @brief CompositeMoments completes node densities (of number, flux, momentum...) that the
 * particles of each patch deposited on its own nodes, ghosts included, for the diagnostics.
 *
 * A particle is on one level only: near a border a node lacks what the particles of the other level
 * give, and coarse nodes under a finer level have nothing. What was deposited goes to the unknowns
 * with the transposed fill, which keeps its sum, is divided by their volumes, and fills all the
 * nodes: under a finer level the coarse nodes then hold the average of the fine ones.
 */
template<std::size_t dim>
class CompositeMoments
{
public:
    using Views = std::vector<LevelViews<dim>>;

    CompositeMoments(CompositeLevels<dim> const& levels, std::size_t const nbrFields)
        : fill_{levels, Quantity::node, {.strip = FillWidths::everywhere, .nodeFields = nbrFields}}
        , unknowns_{unknownsOf_(levels)}
    {
    }

    // [level][local patch][field]
    void operator()(Views const& densities)
    {
        timesCellVolumes(densities, 1.);
        fill_.transpose(densities);

        std::size_t patch = 0;
        for (auto const& level : densities)
            for (auto const& fields : level)
                for (auto const& unknowns = unknowns_[patch++]; auto const& [at, volume] : unknowns)
                    for (auto const& field : fields)
                        field.data[at] /= volume;
        fill_.fill(densities);
    }

    ExchangeCount const& count() const { return fill_.count(); }

private:
    struct Unknown
    {
        std::size_t at; // in the array
        double volume;
    };

    static std::vector<std::vector<Unknown>> unknownsOf_(CompositeLevels<dim> const& levels)
    {
        CompositeFill<dim> fill{levels, Quantity::node};
        NodeArrays<dim> const nodes{levels, fill.ghosts()};
        CompositeUnknowns<dim> const unknowns{levels, Quantity::node, fill, nodes.views};

        std::vector<std::size_t> firstPatch{0};
        for (std::size_t l = 0; l < levels.size(); ++l)
            firstPatch.push_back(firstPatch.back() + levels[l].local.size());
        std::vector<std::vector<Unknown>> ofPatches(firstPatch.back());
        std::size_t n = 0;
        unknowns.forEachSample([&](auto const l, auto const i, auto, auto const& sample) {
            ofPatches[firstPatch[l] + i].push_back(
                {nodes.views[l][i][0].index(sample), unknowns.volumes()[n++]});
        });
        return ofPatches;
    }

    CompositeFill<dim> fill_;
    std::vector<std::vector<Unknown>> unknowns_; // [patch of this rank, all levels]
};

} // namespace PHARE::amr::fk

#endif
