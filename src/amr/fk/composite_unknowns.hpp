#ifndef PHARE_AMR_FK_COMPOSITE_UNKNOWNS_HPP
#define PHARE_AMR_FK_COMPOSITE_UNKNOWNS_HPP

#include "amr/fk/composite_fill.hpp"
#include "amr/fk/composite_levels.hpp"
#include "amr/fk/composite_volumes.hpp"
#include "amr/fk/level_exchange.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>


namespace PHARE::amr::fk
{
/** fn(level, local patch, component) */
template<std::size_t dim>
void forEachArray(CompositeLevels<dim> const& levels, Quantity const quantity, auto&& fn)
{
    for (std::size_t l = 0; l < levels.size(); ++l)
        for (std::size_t i = 0; i < levels[l].local.size(); ++i)
            for (std::size_t c = 0; c < nbrComponents(quantity); ++c)
                fn(l, i, c);
}

/** fn(level, array) for all the components of all the patches */
template<std::size_t dim>
void forEachView(std::vector<LevelViews<dim>> const& views, auto&& fn)
{
    for (std::size_t l = 0; l < views.size(); ++l)
        for (auto const& patch : views[l])
            for (auto const& view : patch)
                fn(l, view);
}

template<std::size_t dim>
void setAll(std::vector<LevelViews<dim>> const& views, double const value)
{
    forEachView(views,
                [&](auto, auto const& view) { std::fill_n(view.data, view.box.size(), value); });
}

// of a cell of level l, in cells of level 0
template<std::size_t dim>
double cellVolume(std::size_t const l)
{
    return 1. / (std::size_t{1} << (dim * l));
}

// densities to amounts, for CompositeFill::transpose
template<std::size_t dim>
void timesCellVolumes(std::vector<LevelViews<dim>> const& views, double const coef)
{
    forEachView(views, [&](auto l, auto const& view) {
        auto const factor = coef * cellVolume<dim>(l);
        for (std::size_t n = 0; n < view.box.size(); ++n)
            view.data[n] *= factor;
    });
}


/**
 * @brief CompositeUnknowns lists the unknowns of E, or of a node field, over all the levels (see
 * CompositeFill), on the patches of this rank: level, patch, component. An unknown shared by
 * patches has one entry in each, all with the same bits. Volumes are in cells of level 0.
 */
template<std::size_t dim>
class CompositeUnknowns
{
public:
    using Views  = std::vector<LevelViews<dim>>;
    using Vector = std::vector<double>;

    /** fill: of the same quantity. scratch: arrays with its ghosts, overwritten */
    CompositeUnknowns(CompositeLevels<dim> const& levels, Quantity const quantity,
                      CompositeFill<dim>& fill, Views const& scratch)
        : levels_{levels}
        , quantity_{quantity}
    {
        std::vector<std::size_t> holders;
        forEachArray(levels_, quantity_, [&](auto, auto, auto) { indexes_.emplace_back(); });
        std::vector<Boxes<dim>> samplesAround; // those of the patches around, for each array
        forEachArray(levels_, quantity_, [&](auto l, auto i, auto c) {
            auto& around    = samplesAround.emplace_back();
            auto const& box = levels_[l].patches[levels_[l].local[i]].box;
            for (auto const& [q, s] : levels_.near(l, grown(box, 1)))
                around.push_back(
                    core::shift(Centering<dim>{quantity_, c}.samplesOf(levels_[l].patches[q].box),
                                levels_[l].shifts[s]));
        });
        forEachSample([&](auto const l, auto const i, auto const c, auto const& sample) {
            auto const array = array_(l, i, c);
            indexes_[array].push_back(scratch[l][i][c].index(sample));
            holders.push_back(std::ranges::count_if(
                samplesAround[array], [&](auto const& box) { return core::isIn(sample, box); }));
        });

        setAll(scratch, 0.);
        forEachArray(levels_, quantity_, [&](auto l, auto i, auto c) {
            addCellVolumes(levels_, l, levels_[l].local[i], Centering<dim>{quantity_, c},
                           cellVolume<dim>(l), scratch[l][i][c]);
        });
        fill.transpose(scratch);
        volumes_.resize(holders.size());
        toVector(scratch, volumes_);
        weights_ = volumes_;
        for (std::size_t n = 0; n < weights_.size(); ++n)
            weights_[n] /= holders[n];
    }


    std::size_t size() const { return volumes_.size(); }

    Vector const& volumes() const { return volumes_; }

    // the volumes over the number of patches holding the unknown: weights of scalar products
    Vector const& weights() const { return weights_; }


    // fn(level, local patch, component, sample), in the order of the vectors
    void forEachSample(auto&& fn) const
    {
        forEachArray(levels_, quantity_, [&](auto l, auto i, auto c) {
            Centering<dim> const centering{quantity_, c};
            Box<dim> const samples
                = centering.samplesOf(levels_[l].patches[levels_[l].local[i]].box);
            for (auto const& box : without(levels_.inside(l, centering, samples),
                                           levels_.covered(l, centering, samples)))
                forEachPoint(box, [&](auto const& sample) { fn(l, i, c, sample); });
        });
    }

    // fn(entry of the vectors, array of f, index in it)
    void forEach(Views const& f, auto&& fn) const
    {
        std::size_t n = 0, array = 0;
        forEachArray(levels_, quantity_, [&](auto l, auto i, auto c) {
            auto const& view = f[l][i][c];
            for (auto const at : indexes_[array])
                fn(n++, view, at);
            ++array;
        });
    }

    void toVector(Views const& f, Vector& values) const
    {
        values.resize(size());
        forEach(f, [&](std::size_t const n, View<dim> const& view, std::size_t const at) {
            values[n] = view.data[at];
        });
    }

    // on the unknowns only
    void toViews(Vector const& values, Views const& f) const
    {
        forEach(f, [&](std::size_t const n, View<dim> const& view, std::size_t const at) {
            view.data[at] = values[n];
        });
    }

private:
    std::size_t array_(std::size_t const l, std::size_t const i, std::size_t const c) const
    {
        std::size_t patches = i;
        for (std::size_t k = 0; k < l; ++k)
            patches += levels_[k].local.size();
        return patches * nbrComponents(quantity_) + c;
    }

    CompositeLevels<dim> const& levels_;
    Quantity quantity_;
    std::vector<std::vector<std::size_t>> indexes_; // of each array, in the order of forEachArray
    Vector volumes_, weights_;
};


/** Arrays of one node field on the patches of this rank */
template<std::size_t dim>
class NodeArrays
{
public:
    NodeArrays(CompositeLevels<dim> const& levels, int const ghosts)
    {
        for (std::size_t l = 0; l < levels.size(); ++l)
        {
            auto& onLevel = views.emplace_back();
            for (auto const p : levels[l].local)
            {
                auto const samples = Centering<dim>{Quantity::node, 0}.samplesOf(
                    grown(levels[l].patches[p].box, ghosts));
                auto& array = values_.emplace_back(samples.size(), 0.);
                onLevel.push_back({View<dim>{array.data(), samples}});
            }
        }
    }
    NodeArrays(NodeArrays const&) = delete;

    std::vector<LevelViews<dim>> views;

private:
    std::vector<std::vector<double>> values_; // moving an inner vector keeps its data
};

} // namespace PHARE::amr::fk

#endif
