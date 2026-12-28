#ifndef PHARE_AMR_FK_COMPOSITE_LEVELS_HPP
#define PHARE_AMR_FK_COMPOSITE_LEVELS_HPP

#include "core/utilities/box/box.hpp"
#include "core/utilities/point/point.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


// Which cells and field samples of nested levels of ratio 2 are refined, on a border, or owned by
// a patch, by box algebra: any union of boxes will do (L shapes, contacts at a corner, boxes
// thinner than the regions built around them, boxes across a periodic boundary).
namespace PHARE::amr::fk
{
template<std::size_t dim>
using Box = core::Box<int, dim>;
template<std::size_t dim>
using Point = core::Point<int, dim>;
template<std::size_t dim>
using Boxes = std::vector<Box<dim>>; // disjoint unless said


// what is left of `boxes` without `hole`
template<std::size_t dim>
Boxes<dim> without(Boxes<dim> const& boxes, Box<dim> const& hole)
{
    Boxes<dim> left;
    for (auto box : boxes)
    {
        auto const common = box * hole;
        if (!common)
        {
            left.push_back(box);
            continue;
        }
        for (std::size_t d = 0; d < dim; ++d)
        {
            if (box.lower[d] < common->lower[d])
            {
                left.push_back(box);
                left.back().upper[d] = common->lower[d] - 1;
            }
            if (box.upper[d] > common->upper[d])
            {
                left.push_back(box);
                left.back().lower[d] = common->upper[d] + 1;
            }
            box.lower[d] = common->lower[d];
            box.upper[d] = common->upper[d];
        }
    }
    return left;
}

template<std::size_t dim>
Boxes<dim> without(Boxes<dim> boxes, Boxes<dim> const& holes)
{
    for (auto const& hole : holes)
        boxes = without(boxes, hole);
    return boxes;
}

template<std::size_t dim>
Boxes<dim> common(Boxes<dim> const& as, Boxes<dim> const& bs)
{
    Boxes<dim> both;
    for (auto const& a : as)
        for (auto const& b : bs)
            if (auto const c = a * b)
                both.push_back(*c);
    return both;
}

template<std::size_t dim>
bool contains(Boxes<dim> const& boxes, Point<dim> const& point)
{
    return std::ranges::any_of(boxes, [&](auto const& box) { return core::isIn(point, box); });
}

template<std::size_t dim>
void forEachPoint(Box<dim> const& box, auto&& fn)
{
    auto point = box.lower;
    while (true)
    {
        fn(point);
        std::size_t d = dim;
        while (d-- > 0)
        {
            if (++point[d] <= box.upper[d])
                break;
            point[d] = box.lower[d];
            if (d == 0)
                return;
        }
    }
}

template<std::size_t dim>
Box<dim> grown(Box<dim> box, int const cells)
{
    for (std::size_t d = 0; d < dim; ++d)
    {
        box.lower[d] -= cells;
        box.upper[d] += cells;
    }
    return box;
}

template<std::size_t dim>
Box<dim> coarsened(Box<dim> box) // cells
{
    for (std::size_t d = 0; d < dim; ++d)
    {
        box.lower[d] >>= 1;
        box.upper[d] >>= 1;
    }
    return box;
}

template<std::size_t dim>
Box<dim> refined(Box<dim> box) // cells
{
    for (std::size_t d = 0; d < dim; ++d)
    {
        box.lower[d] = 2 * box.lower[d];
        box.upper[d] = 2 * box.upper[d] + 1;
    }
    return box;
}


enum class Quantity { electric, magnetic, node };

inline std::size_t nbrComponents(Quantity const quantity)
{
    return quantity == Quantity::node ? 1 : 3;
}


/** Where the samples of a component are: primal or dual in each direction, on the Yee grid. Sample
 * i is at i (primal) or i + 1/2 (dual) in cells of its level. In less than 3 dimensions the E
 * components out of the grid are on the nodes, and those of B in the middle of the cells. */
template<std::size_t dim>
struct Centering
{
    Centering(Quantity const quantity, std::size_t const component)
    {
        for (std::size_t d = 0; d < dim; ++d)
            primal[d] = quantity == Quantity::node
                        or (d == component) == (quantity == Quantity::magnetic);
    }

    // samples touching the cells
    Box<dim> samplesOf(Box<dim> cells) const
    {
        for (std::size_t d = 0; d < dim; ++d)
            cells.upper[d] += primal[d];
        return cells;
    }

    // cells touching the samples
    Box<dim> cellsOf(Box<dim> samples) const
    {
        for (std::size_t d = 0; d < dim; ++d)
            samples.lower[d] -= primal[d];
        return samples;
    }

    std::array<bool, dim> primal;
};


/**
 * @brief PatchFinder lists the boxes near a window without a loop over all of them: they are
 * sorted in bins as large as the largest box, by their lower corner. For boxes that do not overlap,
 * as those of the patches of a level.
 */
template<std::size_t dim>
class PatchFinder
{
public:
    struct Near
    {
        std::size_t patch, shift; // indexes

        auto operator<=>(Near const&) const = default;
    };

    PatchFinder() = default;

    explicit PatchFinder(Boxes<dim> boxes)
        : boxes_{std::move(boxes)}
    {
        if (boxes_.empty())
            return;

        around_ = boxes_[0];
        for (auto const& box : boxes_)
            for (std::size_t d = 0; d < dim; ++d)
            {
                around_.lower[d] = std::min(around_.lower[d], box.lower[d]);
                around_.upper[d] = std::max(around_.upper[d], box.upper[d]);
                binSize_[d]      = std::max(binSize_[d], box.upper[d] - box.lower[d] + 1);
            }

        bins_ = {around_.lower, around_.lower};
        for (std::size_t d = 0; d < dim; ++d)
        {
            bins_.lower[d] = 0;
            bins_.upper[d] = (around_.upper[d] - around_.lower[d]) / binSize_[d];
        }

        std::vector<std::size_t> binOf;
        first_.assign(bins_.size() + 1, 0);
        for (auto const& box : boxes_)
            ++first_[binOf.emplace_back(index_(bin_(box.lower))) + 1];
        for (std::size_t b = 1; b < first_.size(); ++b)
            first_[b] += first_[b - 1];
        inBins_.resize(boxes_.size());
        auto next = first_;
        for (std::size_t p = 0; p < boxes_.size(); ++p)
            inBins_[next[binOf[p]]++] = p;
    }

    /** the boxes that meet the window once shifted, by box then by shift */
    std::vector<Near> near(Box<dim> const& window, std::vector<Point<dim>> const& shifts) const
    {
        std::vector<Near> found;
        if (boxes_.empty())
            return found;
        for (std::size_t s = 0; s < shifts.size(); ++s)
        {
            auto back = window;
            for (std::size_t d = 0; d < dim; ++d)
            {
                back.lower[d] -= shifts[s][d];
                back.upper[d] -= shifts[s][d];
            }
            auto const inside = back * around_;
            if (!inside)
                continue;
            // a box starts in the bin of any of its cells, or in the one before
            Box<dim> bins{bin_(inside->lower), bin_(inside->upper)};
            for (std::size_t d = 0; d < dim; ++d)
                bins.lower[d] = std::max(bins.lower[d] - 1, 0);
            forEachPoint(bins, [&](auto const& bin) {
                auto const b = index_(bin);
                for (auto i = first_[b]; i < first_[b + 1]; ++i)
                    if (boxes_[inBins_[i]] * back)
                        found.push_back({inBins_[i], s});
            });
        }
        std::ranges::sort(found);
        return found;
    }

private:
    Point<dim> bin_(Point<dim> cell) const
    {
        for (std::size_t d = 0; d < dim; ++d)
            cell[d] = (cell[d] - around_.lower[d]) / binSize_[d];
        return cell;
    }

    std::size_t index_(Point<dim> const& bin) const
    {
        std::size_t i = 0;
        for (std::size_t d = 0; d < dim; ++d)
            i = i * (bins_.upper[d] + 1) + bin[d];
        return i;
    }

    Boxes<dim> boxes_;
    Box<dim> around_, bins_;
    Point<dim> binSize_;                      // in cells
    std::vector<std::size_t> first_, inBins_; // those of bin b: inBins_[first_[b], first_[b + 1])
};


/** While SAMRAI regrids, a new level exists before the one below is replaced: it may be closer to
 * the border of that one than the nesting, or go beyond. Its patches are then notYet nested */
enum class Nesting { checked, notYet };


/**
 * @brief CompositeLevels knows the patch boxes of all the levels, on all ranks, sorted by position
 * so that nothing below depends on how patches are spread over ranks. Level 0 covers a periodic
 * domain. Patches of a level do not overlap.
 */
template<std::size_t dim>
class CompositeLevels
{
public:
    struct Patch
    {
        Box<dim> box;
        int rank;
    };

    struct Level
    {
        std::vector<Patch> patches;
        Point<dim> period;              // in cells
        std::vector<Point<dim>> shifts; // 0 and the periodic images around
        std::vector<std::size_t> local; // the patches of this rank
        PatchFinder<dim> finder;        // of the boxes of the patches
    };


    CompositeLevels(std::vector<std::vector<Patch>> levels, Point<dim> period, int const rank,
                    Nesting const nesting = Nesting::checked)
        : rank_{rank}
    {
        for (auto& patches : levels)
        {
            std::ranges::sort(patches, [](auto const& a, auto const& b) {
                return core::lexicographicLess(a.box, b.box);
            });
            Level level{std::move(patches), period, {}, {}, {}};
            forEachPoint(Box<dim>{core::ConstArray<int, dim>(-1), core::ConstArray<int, dim>(1)},
                         [&](auto const& s) {
                             auto& shift = level.shifts.emplace_back(s);
                             for (std::size_t d = 0; d < dim; ++d)
                                 shift[d] *= period[d];
                         });
            Boxes<dim> boxes;
            for (std::size_t p = 0; p < level.patches.size(); ++p)
            {
                boxes.push_back(level.patches[p].box);
                if (level.patches[p].rank == rank)
                    level.local.push_back(p);
            }
            level.finder = PatchFinder<dim>{std::move(boxes)};
            levels_.push_back(std::move(level));
            for (std::size_t d = 0; d < dim; ++d)
                period[d] *= 2;
        }
        checkNesting_(nesting);
    }

    std::size_t size() const { return levels_.size(); }
    Level const& operator[](std::size_t const l) const { return levels_[l]; }
    int rank() const { return rank_; }


    // cells of the window that are not in level l
    Boxes<dim> outside(std::size_t const l, Box<dim> const& window) const
    {
        if (l == 0)
            return {};
        Boxes<dim> cells{window};
        for (auto const& [patch, shift] : near(l, window))
            cells = without(cells,
                            core::shift(levels_[l].patches[patch].box, levels_[l].shifts[shift]));
        return cells;
    }

    // cells of the window, on level l, that level l + 1 does not refine
    Boxes<dim> notRefined(std::size_t const l, Box<dim> const& window) const
    {
        if (l + 1 >= size())
            return {window};
        Boxes<dim> cells{window};
        for (auto const& [patch, shift] : near(l + 1, refined(window)))
            cells = without(cells, core::shift(coarsened(levels_[l + 1].patches[patch].box),
                                               levels_[l].shifts[shift]));
        return cells;
    }

    /** the patches of level l, or periodic images of them, that meet a window: indexes in `patches`
     * and in `shifts`. The shifts have the same order on all the levels */
    auto near(std::size_t const l, Box<dim> const& window) const
    {
        return levels_[l].finder.near(window, levels_[l].shifts);
    }


    // samples of `samples` that touch only cells of level l: for l > 0, all but those on its border
    // and beyond
    Boxes<dim> inside(std::size_t const l, Centering<dim> const& centering,
                      Box<dim> const& samples) const
    {
        return awayFrom_(outside(l, centering.cellsOf(samples)), centering, samples);
    }

    // samples of level l that touch only refined cells
    Boxes<dim> covered(std::size_t const l, Centering<dim> const& centering,
                       Box<dim> const& samples) const
    {
        return awayFrom_(notRefined(l, centering.cellsOf(samples)), centering, samples);
    }


    /** the samples of patch p that no patch before it has, boxes being `cells(patch)`: each sample
     * of a level is owned by one patch, once if the patch meets itself across the domain */
    Boxes<dim> owned(std::size_t const l, std::size_t const p, Centering<dim> const& centering,
                     std::vector<Point<dim>> const& shifts, auto&& cells) const
    {
        auto const& patches = levels_[l].patches;
        Boxes<dim> mine{centering.samplesOf(cells(patches[p].box))};
        for (auto const& [q, s] : near(l, grown(patches[p].box, 2))) // 1 coarse cell if coarsened
        {
            if (q > p)
                break;
            auto const& shift = shifts[s];
            auto const first  = std::ranges::find_if(shift, [](auto x) { return x != 0; });
            if (q == p and (first == shift.end() or *first < 0))
                continue;
            mine = without(mine, core::shift(centering.samplesOf(cells(patches[q].box)), shift));
        }
        return mine;
    }

private:
    static Boxes<dim> awayFrom_(Boxes<dim> const& cells, Centering<dim> const& centering,
                                Box<dim> const& samples)
    {
        Boxes<dim> left{samples};
        for (auto const& box : cells)
            left = without(left, centering.samplesOf(box));
        return left;
    }

    void checkNesting_(Nesting const nesting) const
    {
        for (std::size_t l = 1; l < size(); ++l)
            for (auto const& patch : levels_[l].patches)
            {
                auto const coarse = coarsened(patch.box);
                if (!(refined(coarse) == patch.box))
                    throw std::runtime_error(
                        "CompositeLevels: a patch does not start and end on coarse cells");
                // the coarse samples read around a patch, and 1 cell so that none is on a border
                if (nesting == Nesting::checked
                    and !outside(l - 1, grown(coarse, nestingWidth)).empty())
                    throw std::runtime_error("CompositeLevels: a refined patch is closer than "
                                             + std::to_string(nestingWidth)
                                             + " coarse cells to the border of the coarse level");
            }
    }

    int rank_;
    std::vector<Level> levels_;

public:
    static constexpr int nestingWidth = 4;
};

} // namespace PHARE::amr::fk

#endif
