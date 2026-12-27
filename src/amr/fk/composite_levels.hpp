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
    };


    CompositeLevels(std::vector<std::vector<Patch>> levels, Point<dim> period, int const rank)
        : rank_{rank}
    {
        for (auto& patches : levels)
        {
            std::ranges::sort(patches, [](auto const& a, auto const& b) {
                return core::lexicographicLess(a.box, b.box);
            });
            Level level{std::move(patches), period, {}, {}};
            forEachPoint(Box<dim>{core::ConstArray<int, dim>(-1), core::ConstArray<int, dim>(1)},
                         [&](auto const& s) {
                             auto& shift = level.shifts.emplace_back(s);
                             for (std::size_t d = 0; d < dim; ++d)
                                 shift[d] *= period[d];
                         });
            for (std::size_t p = 0; p < level.patches.size(); ++p)
                if (level.patches[p].rank == rank)
                    level.local.push_back(p);
            levels_.push_back(std::move(level));
            for (std::size_t d = 0; d < dim; ++d)
                period[d] *= 2;
        }
        checkNesting_();
    }

    std::size_t size() const { return levels_.size(); }
    Level const& operator[](std::size_t const l) const { return levels_[l]; }
    int rank() const { return rank_; }


    // cells of the window that are not in level l
    Boxes<dim> outside(std::size_t const l, Box<dim> const& window) const
    {
        return l == 0 ? Boxes<dim>{} : without_(l, window, [](auto const& box) { return box; });
    }

    // cells of the window, on level l, that level l + 1 does not refine
    Boxes<dim> notRefined(std::size_t const l, Box<dim> const& window) const
    {
        if (l + 1 >= size())
            return {window};
        Boxes<dim> cells{window};
        for (auto const& patch : levels_[l + 1].patches)
            for (auto const& shift : levels_[l].shifts)
                cells = without(cells, core::shift(coarsened(patch.box), shift));
        return cells;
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
        for (std::size_t q = 0; q <= p; ++q)
            for (auto const& shift : shifts)
            {
                auto const first = std::ranges::find_if(shift, [](auto s) { return s != 0; });
                if (q == p and (first == shift.end() or *first < 0))
                    continue;
                mine
                    = without(mine, core::shift(centering.samplesOf(cells(patches[q].box)), shift));
            }
        return mine;
    }

private:
    Boxes<dim> without_(std::size_t const l, Box<dim> const& window, auto&& cells) const
    {
        Boxes<dim> left{window};
        for (auto const& patch : levels_[l].patches)
            for (auto const& shift : levels_[l].shifts)
                left = without(left, core::shift(cells(patch.box), shift));
        return left;
    }

    static Boxes<dim> awayFrom_(Boxes<dim> const& cells, Centering<dim> const& centering,
                                Box<dim> const& samples)
    {
        Boxes<dim> left{samples};
        for (auto const& box : cells)
            left = without(left, centering.samplesOf(box));
        return left;
    }

    void checkNesting_() const
    {
        for (std::size_t l = 1; l < size(); ++l)
            for (auto const& patch : levels_[l].patches)
            {
                auto const coarse = coarsened(patch.box);
                if (!(refined(coarse) == patch.box))
                    throw std::runtime_error(
                        "CompositeLevels: a patch does not start and end on coarse cells");
                // the coarse samples read around a patch, and 1 cell so that none is on a border
                if (!outside(l - 1, grown(coarse, nestingWidth)).empty())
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
