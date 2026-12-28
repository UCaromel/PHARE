#ifndef PHARE_AMR_FK_COMPOSITE_FILL_HPP
#define PHARE_AMR_FK_COMPOSITE_FILL_HPP

#include "amr/fk/border_maps.hpp"
#include "amr/fk/composite_levels.hpp"
#include "amr/fk/level_exchange.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>


namespace PHARE::amr::fk
{
struct FillWidths
{
    // ghosts of the fields, filled around each patch: what a particle reads, 1, and the filter, 3
    int ghosts = 4;
    // coarse samples filled inside the refined region, from its border: read by the coarse
    // particles, all outside: 1 + 3 too, and more if they are deposited further than their cell
    int strip = 4;
    // node fields filled together, as the components of one
    std::size_t nodeFields = 1;

    // for `strip`: the whole refined region, for what reads the coarse level alone (diagnostics,
    // tagging)
    static constexpr int everywhere = 1 << 20;
};


/**
 * @brief CompositeFill gives a value to all the samples of a field the particles of each level
 * read, from its unknowns: the samples that no finer level covers, those of a fine level being
 * strictly inside its border.
 *
 *   down   coarse samples to the mirror of each fine patch, coarsest level first
 *          then the fine samples on the border, and the ghosts beyond
 *   up     finest level first: fine averages on the mirror, to the samples they cover
 *   halo   ghosts from the other patches of the level
 *
 * hence 1 schedule for one level, and 3 more for each of the others. The linear map from unknowns
 * to samples is written Q. transpose() applies its exact transpose, whatever the borders, which is
 * what makes total energy constant.
 *
 * For B the order is up then down, as fine ghosts read covered coarse samples. There is no
 * transpose: B does no work. The fine normal B on the border is replaced by what particles must
 * read (addBorderBFromCoarse): fill a copy.
 *
 * [level][local patch][component] values: the arrays of the patches in the order of
 * CompositeLevels, with FillWidths::ghosts ghosts.
 */
template<std::size_t dim>
class CompositeFill
{
    using Exchange = LevelExchange<dim>;
    using Mode     = Exchange::Mode;

public:
    using Views = std::vector<LevelViews<dim>>;

    CompositeFill(CompositeLevels<dim> const& levels, Quantity const quantity,
                  FillWidths const widths = {}, bool const rebuildBorderB = true)
        : levels_{levels}
        , quantity_{quantity}
        , nbrComponents_{quantity == Quantity::node ? widths.nodeFields : nbrComponents(quantity)}
        , widths_{widths}
        , mirrorGhosts_{widths.ghosts / 2 + 1}
    {
        if (widths.ghosts < 2 or widths.ghosts % 2 != 0 or mirrorGhosts_ >= levels.nestingWidth)
            throw std::runtime_error("CompositeFill: 2, 4, ... ghosts, less than the nesting");
        for (std::size_t c = 0; c < nbrComponents_; ++c)
            centerings_.emplace_back(quantity, c);

        for (std::size_t l = 0; l < levels.size(); ++l)
        {
            halo_.push_back(makeHalo_(l));
            if (quantity != Quantity::magnetic)
                haloSum_.push_back(makeHaloSum_(l));
            if (l > 0)
                borders_.push_back(makeBorder_(l, rebuildBorderB));
        }
    }

    // the samples a patch holds, ghosts included
    Box<dim> samples(std::size_t const l, std::size_t const p, std::size_t const c) const
    {
        return centerings_[c].samplesOf(grown(levels_[l].patches[p].box, widths_.ghosts));
    }


    void fill(Views const& f)
    {
        if (quantity_ == Quantity::magnetic)
            return fillB_(f);

        for (std::size_t l = 1; l < levels_.size(); ++l)
            down_(l, f);
        for (std::size_t l = levels_.size(); l-- > 0;)
        {
            exchange_(halo_[l], f[l], f[l], Mode::copy);
            if (l > 0)
                up_(l, f);
        }
    }


    /** f, what the particles of each patch gave to all the samples it holds, becomes transpose(Q) f
     * on the unknowns, with the same bits on all the patches holding one. The rest is overwritten.
     */
    void transpose(Views const& f)
    {
        for (std::size_t l = 0; l < levels_.size(); ++l)
        {
            if (l > 0)
            {
                auto& border = borders_[l - 1];
                border.setMirrors(0.);
                exchange_(border.upTransposed, f[l - 1], border.mirrors, Mode::copy);
                for (std::size_t i = 0; i < border.up.size(); ++i)
                    border.up[i].moveTransposed(border.mirrors[i], f[l][i]);
            }
            exchange_(haloSum_[l], f[l], f[l], Mode::sum);
        }
        for (std::size_t l = levels_.size(); l-- > 1;)
        {
            auto& border = borders_[l - 1];
            border.setMirrors(0.);
            for (std::size_t i = 0; i < border.down.size(); ++i)
                border.down[i].moveTransposed(f[l][i], border.mirrors[i]);
            exchange_(border.downTransposed, border.mirrors, f[l - 1], Mode::add);
        }
    }


    // the coarse samples under finer levels only, from the fine ones. B: what is on the border of a
    // fine level is not touched
    void average(Views const& f)
    {
        for (std::size_t l = levels_.size(); l-- > 1;)
            up_(l, f);
    }


    int ghosts() const { return widths_.ghosts; }

    // of all calls so far, on this rank
    ExchangeCount const& count() const { return count_; }


    /** cells of the window whose samples the fill gives, and more: those read by the particles of
     * level l, and by the averages for the coarser level */
    Boxes<dim> needed(std::size_t const l, Box<dim> const& window) const
    {
        auto boxes = levels_.notRefined(l, grown(window, widths_.strip));
        for (auto& box : boxes)
            box = grown(box, widths_.strip);
        if (l > 0)
            for (auto const& box : needed(l - 1, grown(coarsened(window), 1)))
                boxes.push_back(grown(refined(box), 1));
        return boxes; // may overlap
    }

private:
    // of a fine level and the one below
    struct Border
    {
        std::vector<std::vector<std::vector<double>>> values; // of the mirrors
        LevelViews<dim> mirrors;
        std::vector<LocalMap<dim>> down, up;
        std::optional<Exchange> toMirror, toCoarse, downTransposed, upTransposed;

        void setMirrors(double const value)
        {
            for (auto& patch : values)
                for (auto& component : patch)
                    std::ranges::fill(component, value);
        }
    };


    // what the finer level gives: strictly inside its border for E and nodes, and on it for B
    Boxes<dim> covered_(std::size_t const l, std::size_t const c, Box<dim> const& samples) const
    {
        if (quantity_ != Quantity::magnetic)
            return levels_.covered(l, centerings_[c], samples);

        auto const window = centerings_[c].cellsOf(samples);
        Boxes<dim> notCovered{samples};
        for (auto const& cells : without(Boxes<dim>{window}, levels_.notRefined(l, window)))
            notCovered = without(notCovered, centerings_[c].samplesOf(cells));
        return without(Boxes<dim>{samples}, notCovered);
    }

    Boxes<dim> strip_(std::size_t const l, std::size_t const c, Box<dim> const& samples) const
    {
        auto left = covered_(l, c, samples);
        if (widths_.strip >= FillWidths::everywhere)
            return left;
        Boxes<dim> const all{left};
        for (auto const& cells : needed(l, grown(samples, 1)))
            left = without(left, centerings_[c].samplesOf(cells));
        return without(all, left);
    }

    Box<dim> physical_(std::size_t const l, std::size_t const p, std::size_t const c) const
    {
        return centerings_[c].samplesOf(levels_[l].patches[p].box);
    }

    auto owned_(std::size_t const l, std::size_t const p, std::size_t const c) const
    {
        return levels_.owned(l, p, centerings_[c], levels_[l].shifts,
                             [](auto const& box) { return box; });
    }

    // the exchanges only depend on what is inside the level: on its border and beyond, each patch
    // computes its own samples from the coarser level
    Boxes<dim> inside_(std::size_t const l, std::size_t const c, Box<dim> const& samples) const
    {
        return levels_.inside(l, centerings_[c], samples);
    }

    Exchange exchangeOf_(auto const& dst, auto const& src, std::size_t const l, auto&& to,
                         auto&& from) const
    {
        return Exchange{dst, src, levels_[l].shifts, nbrComponents_, levels_.rank(), to, from};
    }

    Exchange makeHalo_(std::size_t const l) const
    {
        auto const& patches = levels_[l].patches;
        return exchangeOf_(
            patches, patches, l,
            [&](auto p, auto c) {
                auto const all = samples(l, p, c);
                auto const in
                    = quantity_ == Quantity::magnetic ? Boxes<dim>{all} : inside_(l, c, all);
                return without(in, physical_(l, p, c));
            },
            [&](auto q, auto c) { return owned_(l, q, c); });
    }

    Exchange makeHaloSum_(std::size_t const l) const
    {
        auto const& patches = levels_[l].patches;
        return exchangeOf_(
            patches, patches, l, [&](auto p, auto c) { return inside_(l, c, physical_(l, p, c)); },
            [&](auto q, auto c) { return Boxes<dim>{samples(l, q, c)}; });
    }

    Border makeBorder_(std::size_t const l, bool const rebuildBorderB) const
    {
        bool const isB     = quantity_ == Quantity::magnetic;
        auto const& fine   = levels_[l];
        auto const& coarse = levels_[l - 1].patches;
        auto mirrors       = fine.patches;
        for (auto& mirror : mirrors)
            mirror.box = coarsened(mirror.box);

        auto const mirrorSamples = [&](auto p, auto c) {
            return centerings_[c].samplesOf(grown(mirrors[p].box, mirrorGhosts_));
        };
        // coarse samples the map down of a patch may read
        auto const readDown = [&](auto p, auto c) {
            Boxes<dim> const all{mirrorSamples(p, c)};
            return isB ? all : without(all, covered_(l - 1, c, all[0]));
        };
        // coarse samples a patch averages, each on one patch
        auto const averaged = [&](auto p, auto c) {
            auto const mine = levels_.owned(l, p, centerings_[c], levels_[l - 1].shifts,
                                            [](auto const& box) { return coarsened(box); });
            return common(mine, strip_(l - 1, c, centerings_[c].samplesOf(mirrors[p].box)));
        };
        auto const physical = [&](auto p, auto c) { return Boxes<dim>{physical_(l - 1, p, c)}; };
        auto const owned    = [&](auto p, auto c) { return owned_(l - 1, p, c); };

        Border border;
        border.toMirror = exchangeOf_(mirrors, coarse, l - 1, readDown, owned);
        border.toCoarse = exchangeOf_(coarse, mirrors, l - 1, physical, averaged);
        if (!isB)
        {
            // the nesting keeps them off the border of the coarse level
            border.downTransposed = exchangeOf_(coarse, mirrors, l - 1, physical, readDown);
            border.upTransposed   = exchangeOf_(mirrors, coarse, l - 1, averaged, owned);
        }

        for (auto const p : fine.local)
        {
            auto& values = border.values.emplace_back(nbrComponents_);
            auto& mirror = border.mirrors.emplace_back();
            std::vector<View<dim>> patch; // for the indexes only
            for (std::size_t c = 0; c < nbrComponents_; ++c)
            {
                values[c].resize(mirrorSamples(p, c).size());
                mirror.push_back({values[c].data(), mirrorSamples(p, c)});
                patch.push_back({nullptr, samples(l, p, c)});
            }

            auto& down = border.down.emplace_back();
            auto& up   = border.up.emplace_back();
            for (std::size_t c = 0; c < nbrComponents_; ++c)
            {
                auto const all     = samples(l, p, c);
                auto const inLevel = inside_(l, c, all);
                auto const beyond  = without(Boxes<dim>{all}, inLevel); // and on the border
                if (!isB)
                {
                    addFineFromCoarse(down, quantity_, c, beyond, patch, mirror);
                    addCoarseFromFine(
                        up, quantity_, c, averaged(p, c), mirror, patch, [&](auto const& node) {
                            return !levels_
                                        .covered(l - 1, {Quantity::node, 0}, Box<dim>{node, node})
                                        .empty();
                        });
                    continue;
                }

                addCoarseBFromFine(up, c, averaged(p, c), mirror, patch);
                // of the samples that touch a cell outside, those that also touch one inside
                Boxes<dim> outsideOnly = beyond;
                auto const window      = centerings_[c].cellsOf(all);
                for (auto const& cells : without(Boxes<dim>{window}, levels_.outside(l, window)))
                    outsideOnly = without(outsideOnly, centerings_[c].samplesOf(cells));
                auto const onBorder = without(beyond, outsideOnly);

                addFineBFromCoarse(down, c, outsideOnly, patch, mirror);
                if (rebuildBorderB)
                    addBorderBFromCoarse(down, c, common(onBorder, {physical_(l, p, c)}), patch,
                                         mirror);
            }
        }
        return border;
    }


    void down_(std::size_t const l, Views const& f)
    {
        auto& border = borders_[l - 1];
        exchange_(border.toMirror, f[l - 1], border.mirrors, Mode::copy);
        for (std::size_t i = 0; i < border.down.size(); ++i)
            border.down[i].apply(border.mirrors[i], f[l][i]);
    }

    void up_(std::size_t const l, Views const& f)
    {
        auto& border = borders_[l - 1];
        for (std::size_t i = 0; i < border.up.size(); ++i)
            border.up[i].apply(f[l][i], border.mirrors[i]);
        exchange_(border.toCoarse, border.mirrors, f[l - 1], Mode::copy);
    }

    void fillB_(Views const& f)
    {
        for (std::size_t l = levels_.size(); l-- > 1;)
            up_(l, f);
        for (std::size_t l = 0; l < levels_.size(); ++l)
        {
            if (l > 0)
                down_(l, f);
            exchange_(halo_[l], f[l], f[l], Mode::copy);
        }
    }

    void exchange_(auto& exchange, LevelViews<dim> const& src, LevelViews<dim> const& dst,
                   Mode const mode)
    {
        auto& e = [&]() -> Exchange& {
            if constexpr (requires { exchange.value(); })
                return *exchange;
            else
                return exchange;
        }();
        e(src, dst, mode);
        count_ += e.count();
    }


    CompositeLevels<dim> const& levels_;
    Quantity quantity_;
    std::size_t nbrComponents_;
    FillWidths widths_;
    int mirrorGhosts_;
    std::vector<Centering<dim>> centerings_;
    std::vector<Exchange> halo_, haloSum_; // by level
    std::vector<Border> borders_;          // by level, from 1
    ExchangeCount count_;
};

} // namespace PHARE::amr::fk

#endif
