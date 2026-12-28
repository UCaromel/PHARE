#ifndef PHARE_AMR_FK_FILTER_BRIDGE_HPP
#define PHARE_AMR_FK_FILTER_BRIDGE_HPP

#include "amr/fk/border_maps.hpp"
#include "amr/fk/composite_fill.hpp"
#include "amr/fk/composite_levels.hpp"
#include "amr/fk/composite_unknowns.hpp"
#include "amr/fk/level_exchange.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace PHARE::amr::fk
{
/**
 * @brief FilterBridge joins at the borders the filtered fields that the particles of each level
 * read.
 *
 * The filter F (EcsimFilter) is as wide in cells on every level, so twice as wide in length on the
 * coarser of two. A particle that changes level would then change its filtered charge at once, with
 * no current for it, and the electron shift would answer with layers of raw charge along the
 * border. Instead the particles of level l read, for a node field phi with values phi_l on level l,
 *
 *     N_0 = F phi_0        N_l = b F phi_l + (1 - b) P N_(l-1)
 *
 * P being the interpolation of the borders, and b 0 beyond the border and up to half a coarse cell
 * inside, 1 from half a cell + `width`, linear between. A particle crosses one cell of its level at
 * most, and its charge is taken in the middle of its step: when it changes level it is where b = 0,
 * and both levels read N_(l-1) there, however thin level l - 1 is.
 *
 * For E, so that the gradient of phi is read as the gradient of N phi (which is Gauss's law for the
 * current the particles give), with be = b on the edge and bn on its nodes:
 *
 *     T_l E = b F E_l + (1 - b) P T_(l-1) E + (grad bn - be grad) X_l
 *     X_l   = F phi_l - P N_(l-1) = (F - 1) phi_l + (phi_l - P phi_(l-1)) - P x_(l-1)
 *     x_l   = N_l - phi_l = bn (F - 1) phi_l + (1 - bn) (P x_(l-1) - (phi_l - P phi_(l-1)))
 *
 * where all the differences of phi are sums of E along lines of the grid, x then y then z. For B,
 * which does no work, b F B_l + (1 - b) P (read B)_(l-1).
 *
 * apply() reads fields that CompositeFill has filled down to strip() coarse cells under a finer
 * level. transpose() is its exact transpose, before that of the fill. Both go through the levels in
 * order, one exchange each per border.
 */
template<std::size_t dim>
class FilterBridge
{
    using Exchange = LevelExchange<dim>;
    using Mode     = Exchange::Mode;

public:
    using Views = CompositeFill<dim>::Views;

    static constexpr int filterReach = 3;
    using FilterWeights              = std::array<double, filterReach + 1>; // of EcsimFilter

    // coarse cells under a finer level where the raw fields are read
    static constexpr int strip(int const width) { return depth_(width) + filterReach; }

    /** width: in cells of the coarser level, > 0. meshSize: of level 0. ghosts: of the arrays */
    FilterBridge(CompositeLevels<dim> const& levels, Quantity const quantity,
                 FilterWeights const& weights, int const width,
                 std::array<double, dim> const& meshSize, int const ghosts = FillWidths{}.ghosts)
        : levels_{levels}
        , quantity_{quantity}
        , nbrFields_{nbrComponents(quantity)}
        , weights_{weights}
        , width_{width}
        , meshSize_{meshSize}
        , ghosts_{ghosts}
        , x_{levels, ghosts}
        , toFiner_{levels, ghosts}
        , nodes_(levels.size())
    {
        if (width < 1 or ghosts < particleReach + filterReach)
            throw std::runtime_error("FilterBridge: a width of 1 coarse cell or more, 4 ghosts");
        for (std::size_t d = 0; d < dim; ++d) // one periodic image is looked at on each side
            if (strip(width) + ghosts > levels[0].period[d])
                throw std::runtime_error("FilterBridge: a width of " + std::to_string(width)
                                         + " coarse cells is too large for the domain");
        for (std::size_t c = 0; c < nbrFields_; ++c)
            centerings_.emplace_back(quantity, c);
        if (isE_())
            centerings_.emplace_back(Quantity::node, 0); // x_l, given to the next level

        borders_.reserve(levels.size()); // the maps know the arrays of the mirrors by address
        for (std::size_t l = 0; l < levels.size(); ++l)
        {
            if (l > 0)
                borders_.push_back(makeBorder_(l));
            nodes_[l].resize(levels[l].local.size());
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                addRows_(l, i);
        }
    }
    FilterBridge(FilterBridge const&) = delete;


    /** read: what the particles read, on their nodes, from the filled fields `raw`.
     * filterLevel(l) must do read = F raw on the patches of level l */
    void apply(Views const& raw, Views const& read, auto&& filterLevel)
    {
        for (std::size_t l = 0; l < levels_.size(); ++l)
        {
            if (l > 0)
                exchange_(*borders_[l - 1].toMirror, given_(l - 1, read), borders_[l - 1].mirrors,
                          Mode::copy);
            if (isE_())
                forEachPatch_(l, [&](auto const i) {
                    nodes_[l][i].apply(sourcesOfNodes_(l, i, raw), nodesOf_(l, i));
                });
            filterLevel(l);
            if (l > 0)
                forEachPatch_(l, [&](auto const i) {
                    auto const& border = borders_[l - 1];
                    border.read[i].apply(sourcesOfRead_(l, i), read[l][i], border.keep[i]);
                });
        }
    }


    /** f, densities that the particles of each patch gave to their nodes, becomes the transpose of
     * apply() on them, ghosts included. filterLevelTransposed(l) must do f = transpose(F) f on the
     * patches of level l */
    void transpose(Views const& f, auto&& filterLevelTransposed)
    {
        setAll(toFiner_.views, 0.);
        for (std::size_t l = levels_.size(); l-- > 0;)
        {
            if (l > 0)
                forEachPatch_(l, [&](auto const i) {
                    auto const& border = borders_[l - 1];
                    for (auto const& view : border.mirrors[i])
                        std::fill_n(view.data, view.box.size(), 0.);
                    auto const& x = x_.views[l][i][0];
                    std::fill_n(x.data, x.box.size(), 0.);
                    border.read[i].moveTransposed(f[l][i], sourcesOfRead_(l, i), border.keep[i]);
                });
            filterLevelTransposed(l);
            if (isE_())
                forEachPatch_(l, [&](auto const i) {
                    nodes_[l][i].moveTransposed(nodesOf_(l, i), sourcesOfNodes_(l, i, f));
                });
            if (l > 0)
            {
                // a density of level l, over the volume of the cells of level l - 1
                for (auto const& patch : borders_[l - 1].mirrors)
                    for (auto const& view : patch)
                        for (std::size_t n = 0; n < view.box.size(); ++n)
                            view.data[n] *= cellVolume<dim>(1);
                exchange_(*borders_[l - 1].toCoarse, borders_[l - 1].mirrors, given_(l - 1, f),
                          Mode::add);
            }
        }
    }


    // of all calls so far, on this rank
    ExchangeCount const& count() const { return count_; }


private:
    static constexpr int particleReach = 1;

    // coarse cells inside a border where the filtered coarse field is read
    static constexpr int depth_(int const width) { return width + 1; }

    // of a fine level and the one below
    struct Border
    {
        std::vector<std::vector<std::vector<double>>> values; // of the mirrors
        LevelViews<dim> mirrors;                              // T_(l-1) or N_(l-1), then x_(l-1)
        std::optional<Exchange> toMirror, toCoarse;
        // read = keep read + map (mirrors, X_l), by patch
        std::vector<LocalMap<dim>> read;
        std::vector<std::vector<double>> keep;
    };

    using Terms = std::map<std::pair<std::size_t, std::size_t>, double>; // {component, index}


    bool isE_() const { return quantity_ == Quantity::electric; }

    Box<dim> const& box_(std::size_t const l, std::size_t const i) const
    {
        return levels_[l].patches[levels_[l].local[i]].box;
    }

    void forEachPatch_(std::size_t const l, auto&& fn) const
    {
        for (std::size_t i = 0; i < levels_[l].local.size(); ++i)
            fn(i);
    }

    // targets of the maps nodes_
    enum { X, x };
    std::vector<View<dim>> nodesOf_(std::size_t const l, std::size_t const i) const
    {
        return {x_.views[l][i][0], toFiner_.views[l][i][0]};
    }

    std::vector<View<dim>> sourcesOfNodes_(std::size_t const l, std::size_t const i,
                                           Views const& raw) const
    {
        auto sources = raw[l][i];
        if (l > 0)
            sources.push_back(borders_[l - 1].mirrors[i][nbrFields_]);
        return sources;
    }

    std::vector<View<dim>> sourcesOfRead_(std::size_t const l, std::size_t const i) const
    {
        auto sources = borders_[l - 1].mirrors[i];
        if (isE_())
            sources[nbrFields_] = x_.views[l][i][0];
        return sources;
    }

    // what level l gives to the mirrors of the next one
    LevelViews<dim> given_(std::size_t const l, Views const& read) const
    {
        auto views = read[l];
        if (isE_())
            for (std::size_t i = 0; i < views.size(); ++i)
                views[i].push_back(toFiner_.views[l][i][0]);
        return views;
    }

    void exchange_(Exchange& exchange, LevelViews<dim> const& src, LevelViews<dim> const& dst,
                   Mode const mode)
    {
        exchange(src, dst, mode);
        count_ += exchange.count();
    }


    Border makeBorder_(std::size_t const l) const
    {
        auto mirrors = levels_[l].patches;
        for (auto& mirror : mirrors)
            mirror.box = coarsened(mirror.box);
        auto const samples = [&](auto p, auto c) {
            return centerings_[c].samplesOf(grown(mirrors[p].box, particleReach));
        };
        // beyond the border, and down to depth_ inside
        auto const needed = [&](auto p, auto c) {
            auto const depth = depth_(width_);
            Boxes<dim> const all{samples(p, c)};
            auto deeper = all;
            for (auto const& cells : levels_.notRefined(l - 1, grown(all[0], depth + 1)))
                deeper = without(deeper, centerings_[c].samplesOf(grown(cells, depth)));
            return without(all, deeper);
        };
        auto const owned = [&](auto p, auto c) {
            return levels_.owned(l - 1, p, centerings_[c], levels_[l - 1].shifts,
                                 [](auto const& box) { return box; });
        };

        auto const& coarse = levels_[l - 1].patches;
        auto const& shifts = levels_[l - 1].shifts;
        Border border;
        border.toMirror.emplace(mirrors, coarse, shifts, centerings_.size(), levels_.rank(), needed,
                                owned);
        if (quantity_ != Quantity::magnetic)
            border.toCoarse.emplace(coarse, mirrors, shifts, centerings_.size(), levels_.rank(),
                                    owned, needed);
        for (auto const p : levels_[l].local)
        {
            auto& values = border.values.emplace_back(centerings_.size());
            auto& views  = border.mirrors.emplace_back();
            for (std::size_t c = 0; c < centerings_.size(); ++c)
            {
                values[c].resize(samples(p, c).size());
                views.push_back({values[c].data(), samples(p, c)});
            }
        }
        border.read.resize(levels_[l].local.size());
        border.keep.resize(levels_[l].local.size());
        return border;
    }


    // from a sample to the nearest of the cells, the largest of the directions, in half cells
    static int distance_(Centering<dim> const& centering, Point<dim> const& sample,
                         Boxes<dim> const& cells)
    {
        int nearest = std::numeric_limits<int>::max();
        for (auto const& box : cells)
        {
            int distance = 0;
            for (std::size_t d = 0; d < dim; ++d)
            {
                int const at = 2 * sample[d] + !centering.primal[d];
                distance = std::max({distance, 2 * box.lower[d] - at, at - 2 * (box.upper[d] + 1)});
            }
            nearest = std::min(nearest, distance);
        }
        return nearest;
    }

    // from the distance to the border, in half cells of the fine level: quarters of a coarse cell
    double blend_(int const distance) const
    {
        return std::clamp((distance - 2.) / (4. * width_), 0., 1.);
    }


    void addRows_(std::size_t const l, std::size_t const i)
    {
        auto const& box = box_(l, i);
        // cells outside the level, as far as the ramp goes
        auto const outside = levels_.outside(l, grown(box, 2 * depth_(width_) + particleReach + 1));
        Centering<dim> const node{Quantity::node, 0};
        auto const blendAt = [&](auto const& centering, auto const& sample) {
            return blend_(distance_(centering, sample, outside));
        };

        std::set<std::array<int, dim>> nodes; // where X_l is read
        for (std::size_t c = 0; l > 0 and c < nbrFields_; ++c)
        {
            auto& border          = borders_[l - 1];
            auto const& centering = centerings_[c];
            auto const all        = centering.samplesOf(grown(box, ghosts_));
            View<dim> const read{nullptr, all};
            std::vector<View<dim>> const target(nbrFields_, read);

            forEachPoint(grown(centering.samplesOf(box), particleReach), [&](auto const& sample) {
                double const b = blendAt(centering, sample);
                std::array<std::pair<Point<dim>, double>, 2> ends{};
                if (isE_() and c < dim)
                {
                    auto next = sample;
                    ++next[c];
                    auto const inverse = (1 << l) / meshSize_[c];
                    ends               = {std::pair{sample, (b - blendAt(node, sample)) * inverse},
                                          std::pair{next, (blendAt(node, next) - b) * inverse}};
                }
                if (b == 1. and ends[0].second == 0. and ends[1].second == 0.)
                    return;

                border.read[i].addRow(target, c, sample);
                border.keep[i].push_back(b);
                auto const addCoarse = [&](auto const& coarse, double const weight) {
                    border.read[i].addTerm(border.mirrors[i], c, coarse, (1. - b) * weight);
                };
                if (quantity_ == Quantity::magnetic)
                    forEachCoarseOfB(centering, sample, addCoarse);
                else
                    forEachCoarseOf(centering, sample, addCoarse);
                for (auto const& [at, weight] : ends)
                    if (weight != 0.)
                    {
                        border.read[i].addTerm(nbrFields_, x_.views[l][i][0].index(at), weight);
                        nodes.insert(at.toArray());
                    }
            });
        }
        if (!isE_())
            return;

        Terms lines, jump; // (F - 1) phi_l,  P x_(l-1) - (phi_l - P phi_(l-1))
        auto const addNode = [&](auto const target, Point<dim> const& at, double const ofLines,
                                 double const ofJump) {
            lines.clear();
            jump.clear();
            if (ofLines != 0.)
                addFilterMinusOne_(lines, l, i, at);
            if (ofJump != 0.)
                addJump_(jump, l, i, at);
            nodes_[l][i].addRow(nodesOf_(l, i), target, at);
            for (auto const& [from, weight] : lines)
                nodes_[l][i].addTerm(from.first, from.second, ofLines * weight);
            for (auto const& [from, weight] : jump)
                nodes_[l][i].addTerm(from.first, from.second, ofJump * weight);
        };
        for (auto const& at : nodes)
            addNode(X, Point<dim>{at}, 1., -1.);

        if (l + 1 == levels_.size())
            return;
        // x_l on the nodes of the refined cells, near their border
        auto const depth      = depth_(width_);
        auto const notRefined = levels_.notRefined(l, grown(box, depth + 1));
        auto const refinedCells
            = without(Boxes<dim>{grown(box, 1)}, levels_.notRefined(l, grown(box, 1)));
        for (auto const& owned : levels_.owned(l, levels_[l].local[i], node, levels_[l].shifts,
                                               [](auto const& cells) { return cells; }))
            forEachPoint(owned, [&](auto const& at) {
                if (distance_(node, at, notRefined) > 2 * depth
                    or std::ranges::none_of(refinedCells, [&](auto const& cells) {
                           return core::isIn(at, node.samplesOf(cells));
                       }))
                    return;
                double const b = l > 0 ? blendAt(node, at) : 1.;
                addNode(x, at, b, 1. - b);
            });
    }


    // += weight (phi(end) - phi(at)), phi being the field of which E is the gradient, `end` being
    // `to` along direction d
    void addLine_(Terms& terms, std::size_t const l, std::size_t const i, Point<dim> at,
                  std::size_t const d, int const to, double const weight) const
    {
        View<dim> const E{
            nullptr, Centering<dim>{Quantity::electric, d}.samplesOf(grown(box_(l, i), ghosts_))};
        double const length = weight * meshSize_[d] / (1 << l);
        int const from      = at[d];
        for (at[d] = std::min(from, to); at[d] < std::max(from, to); ++at[d])
            terms[{d, E.index(at)}] += to > from ? length : -length;
    }


    void addFilterMinusOne_(Terms& terms, std::size_t const l, std::size_t const i,
                            Point<dim> const& at) const
    {
        for (std::size_t d = 0; d < dim; ++d)
        {
            Box<dim> offsets{core::ConstArray<int, dim>(0), core::ConstArray<int, dim>(0)};
            for (std::size_t before = 0; before < d; ++before)
            {
                offsets.lower[before] = -filterReach;
                offsets.upper[before] = filterReach;
            }
            forEachPoint(offsets, [&](auto const& offset) {
                double weight = 1.;
                for (std::size_t before = 0; before < d; ++before)
                    weight *= weights_[std::abs(offset[before])];
                if (weight == 0.)
                    return;
                auto const from = at + offset;
                for (int m = -filterReach; m <= filterReach; ++m)
                    if (auto const w = weights_[std::abs(m)]; m != 0 and w != 0.)
                        addLine_(terms, l, i, from, d, from[d] + m, weight * w);
            });
        }
    }


    // the coarse phi is the average of the fine one on the nodes that refined cells surround, the
    // same on those of the border: see addCoarseFromFine
    void addJump_(Terms& terms, std::size_t const l, std::size_t const i,
                  Point<dim> const& at) const
    {
        Centering<dim> const node{Quantity::node, 0};
        auto const& given = borders_[l - 1].mirrors[i][nbrFields_];
        forEachCoarseOf(node, at, [&](auto const& coarse, double const weight) {
            terms[{nbrFields_, given.index(coarse)}] += weight;

            bool const isAverage = !levels_.covered(l - 1, node, Box<dim>{coarse, coarse}).empty();
            std::array<std::vector<std::pair<int, double>>, dim> stencils;
            for (std::size_t d = 0; d < dim; ++d)
                if (int const fine = 2 * coarse[d]; isAverage)
                    stencils[d] = {{fine - 1, 0.25}, {fine, 0.5}, {fine + 1, 0.25}};
                else
                    stencils[d] = {{fine, 1.}};
            forEachProduct<dim>(stencils, [&](auto const& to, double const share) {
                auto from = at;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    addLine_(terms, l, i, from, d, to[d], weight * share);
                    from[d] = to[d];
                }
            });
        });
    }


    CompositeLevels<dim> const& levels_;
    Quantity quantity_;
    std::size_t nbrFields_;
    FilterWeights weights_;
    int width_;
    std::array<double, dim> meshSize_;
    int ghosts_;
    std::vector<Centering<dim>> centerings_;        // of what is exchanged
    NodeArrays<dim> x_, toFiner_;                   // X_l and x_l above
    std::vector<std::vector<LocalMap<dim>>> nodes_; // (E_l, x_(l-1)) to them. [level][patch]
    std::vector<Border> borders_;                   // by level, from 1
    ExchangeCount count_;
};

} // namespace PHARE::amr::fk

#endif
