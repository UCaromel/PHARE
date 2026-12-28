// The fields and particles of several levels seen as one grid (src/amr/fk): fills from the
// unknowns, their transposes, volumes, transfer of particles, implicit step of the fields. No
// SAMRAI hierarchy: the patches are given by hand, spread over the ranks. The same tests run on
// every layout below.
//
// test-fk-composite --dump=<dir> writes the 2D fills and steps for a comparison with other codes.

#include "phare_core.hpp"
#include "phare_mpi.hpp"
#include "simulator/simulator_def.hpp"

#include "core/data/particles/particle_array.hpp"
#include "core/numerics/ecsim/ecsim_filter.hpp"
#include "core/numerics/ecsim/ecsim_interpolator.hpp"
#include "core/numerics/ecsim/mass_matrix.hpp"
#include "core/numerics/interpolator/interpolator.hpp"
#include "core/numerics/krylov/gmres.hpp"
#include "core/numerics/pusher/half_step_leapfrog.hpp"
#include "mpi/mpi_utils.hpp"

#include "amr/fk/composite_fill.hpp"
#include "amr/fk/composite_gauss.hpp"
#include "amr/fk/composite_levels.hpp"
#include "amr/fk/composite_moments.hpp"
#include "amr/fk/composite_operator.hpp"
#include "amr/fk/composite_step.hpp"
#include "amr/fk/composite_volumes.hpp"
#include "amr/fk/filter_bridge.hpp"
#include "amr/fk/new_level_fill.hpp"
#include "amr/fk/particle_regrid.hpp"
#include "amr/fk/particle_transfer.hpp"

#include "tests/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <vector>


using namespace PHARE;
using namespace PHARE::amr::fk;

static constexpr double nan_ = std::numeric_limits<double>::quiet_NaN();
static constexpr double H    = 0.25; // coarse cell
static std::string dumpDirectory;


double sumOverRanks(double value)
{
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return value;
}
double maxOverRanks(double value)
{
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return value;
}


template<std::size_t dim>
struct Layout
{
    std::string name;
    int cells; // of the domain, in each direction
    std::vector<Boxes<dim>> levels;
};

template<std::size_t dim>
Boxes<dim> tiles(Box<dim> const& box, int const size)
{
    Box<dim> counts;
    for (std::size_t d = 0; d < dim; ++d)
    {
        counts.lower[d] = 0;
        counts.upper[d] = (box.upper[d] - box.lower[d] + 1) / size - 1;
    }
    Boxes<dim> all;
    forEachPoint(counts, [&](auto const& i) {
        Box<dim> tile;
        for (std::size_t d = 0; d < dim; ++d)
        {
            tile.lower[d] = box.lower[d] + i[d] * size;
            tile.upper[d] = tile.lower[d] + size - 1;
        }
        all.push_back(tile);
    });
    return all;
}

// from the coarse cells refined, first and past the end in each direction
template<std::size_t dim>
Boxes<dim> fineOf(std::vector<std::array<std::array<int, 2>, dim>> const& boxes)
{
    Boxes<dim> fine;
    for (auto const& box : boxes)
    {
        Box<dim> coarse;
        for (std::size_t d = 0; d < dim; ++d)
        {
            coarse.lower[d] = box[d][0];
            coarse.upper[d] = box[d][1] - 1;
        }
        fine.push_back(refined(coarse));
    }
    return fine;
}

template<std::size_t dim>
Box<dim> cube(int const lower, int const upper)
{
    return {core::ConstArray<int, dim>(lower), core::ConstArray<int, dim>(upper)};
}


template<std::size_t dim>
std::vector<Layout<dim>> layouts()
{
    if constexpr (dim == 1)
    {
        auto const coarse = tiles(cube<1>(0, 31), 8);
        return {{"one level", 32, {coarse}},
                {"one box", 32, {coarse, fineOf<1>({{{{10, 22}}}})}},
                {"patches touching", 32, {coarse, fineOf<1>({{{{10, 16}}}, {{{16, 22}}}})}},
                {"two boxes, 1 cell between", 32, {coarse, fineOf<1>({{{{6, 11}}}, {{{12, 20}}}})}},
                {"one refined cell", 32, {coarse, fineOf<1>({{{{12, 13}}}})}},
                {"across the domain", 32, {coarse, fineOf<1>({{{{27, 32}}}, {{{0, 5}}}})}},
                {"three levels",
                 32,
                 {coarse, fineOf<1>({{{{6, 16}}}, {{{16, 26}}}}),
                  fineOf<1>({{{{16, 30}}}, {{{30, 34}}}})}},
                // 4 cells of the middle level on each side of the finest one, the fewest allowed
                {"three levels, thin middle",
                 32,
                 {coarse, tiles(refined(cube<1>(8, 23)), 8), tiles(refined(cube<1>(20, 43)), 16)}}};
    }
    else if constexpr (dim == 2)
    {
        auto const coarse = tiles(cube<2>(0, 31), 8);
        return {
            {"one level", 32, {coarse}},
            {"one box", 32, {coarse, fineOf<2>({{{{10, 22}, {10, 22}}}})}},
            {"L", 32, {coarse, fineOf<2>({{{{8, 14}, {8, 22}}}, {{{14, 24}, {8, 14}}}})}},
            {"boxes touching at a corner",
             32,
             {coarse, fineOf<2>({{{{6, 14}, {6, 14}}}, {{{14, 24}, {14, 24}}}})}},
            {"patches touching", 32, {coarse, tiles(refined(cube<2>(10, 21)), 8)}},
            {"thin boxes",
             32,
             {coarse,
              fineOf<2>({{{{6, 26}, {8, 10}}}, {{{6, 26}, {11, 14}}}, {{{20, 21}, {14, 26}}}})}},
            {"across the domain",
             32,
             {coarse, fineOf<2>({{{{26, 32}, {26, 32}}},
                                 {{{0, 6}, {26, 32}}},
                                 {{{26, 32}, {0, 4}}},
                                 {{{0, 6}, {0, 4}}}})}},
            {"three levels",
             32,
             {coarse, tiles(refined(cube<2>(5, 24)), 10),
              fineOf<2>({{{{14, 24}, {14, 40}}}, {{{24, 40}, {14, 26}}}})}},
            // 4 cells of the middle level around the finest one, the fewest allowed
            {"three levels, thin middle",
             32,
             {coarse, tiles(refined(cube<2>(8, 23)), 8), tiles(refined(cube<2>(20, 43)), 16)}},
            {"three levels, finest in a corner",
             32,
             {coarse, tiles(refined(cube<2>(8, 23)), 16), tiles(refined(cube<2>(20, 31)), 12)}},
            // thin on both sides of the L, and at its inner corner
            {"three levels, thin L",
             32,
             {coarse, fineOf<2>({{{{6, 16}, {6, 26}}}, {{{16, 26}, {6, 16}}}}),
              fineOf<2>({{{{16, 28}, {16, 48}}}, {{{28, 48}, {16, 28}}}})}}};
    }
    else
    {
        auto const coarse = tiles(cube<3>(0, 15), 8);
        return {{"one box", 16, {coarse, fineOf<3>({{{{5, 11}, {5, 11}, {5, 11}}}})}},
                {"L",
                 16,
                 {coarse, fineOf<3>({{{{4, 8}, {4, 8}, {4, 12}}},
                                     {{{8, 12}, {4, 8}, {4, 8}}},
                                     {{{4, 8}, {8, 12}, {4, 8}}}})}},
                {"three levels, thin middle",
                 16,
                 {coarse, tiles(refined(cube<3>(4, 11)), 8), {refined(cube<3>(12, 19))}}}};
    }
}


template<std::size_t dim>
class Composite
{
public:
    static constexpr SimOpts opts{.dimension = dim, .interp_order = 1, .fully_kinetic = true};
    using GridLayout_t = core::PHARE_Types<opts>::Hybrid::GridLayout_t;
    using Filter       = core::EcsimFilter<GridLayout_t>;
    using VecField     = core::UsableVecField<dim>;

    // the arrays of the patches of a vector field (electric or magnetic)
    struct Fields
    {
        std::vector<std::vector<VecField>> fields;
        std::vector<LevelViews<dim>> views;
    };


    explicit Composite(Layout<dim> const& layout, Nesting const nesting = Nesting::checked)
        : levels{patchesOf_(layout), core::ConstArray<int, dim>(layout.cells), mpi::rank(), nesting}
        , nbrCells{layout.cells}
    {
    }

    double cell(std::size_t const l) const { return H / (1 << l); }
    double volume(std::size_t const l) const { return std::pow(cell(l), dim); }

    // of a local patch
    Box<dim> box(std::size_t const l, std::size_t const i) const
    {
        return levels[l].patches[levels[l].local[i]].box;
    }

    GridLayout_t gridLayout(std::size_t const l, std::size_t const i) const
    {
        auto const b = box(l, i);
        std::array<std::uint32_t, dim> cells;
        core::Point<double, dim> origin;
        for (std::size_t d = 0; d < dim; ++d)
        {
            cells[d]  = b.upper[d] - b.lower[d] + 1;
            origin[d] = b.lower[d] * cell(l);
        }
        return {core::ConstArray<double, dim>(cell(l)), cells, origin, b};
    }

    Fields make(Quantity const quantity, double const value) const
    {
        Fields made;
        for (std::size_t l = 0; l < levels.size(); ++l)
        {
            auto& fields = made.fields.emplace_back();
            auto& views  = made.views.emplace_back();
            fields.reserve(levels[l].local.size());
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
            {
                auto& field = fields.emplace_back("f", gridLayout(l, i),
                                                  quantity == Quantity::magnetic
                                                      ? core::HybridQuantity::Vector::B
                                                      : core::HybridQuantity::Vector::E);
                auto& view  = views.emplace_back();
                for (std::size_t c = 0; c < 3; ++c)
                {
                    auto const samples
                        = Centering<dim>{quantity, c}.samplesOf(grown(box(l, i), widths.ghosts));
                    // the arrays of PHARE are the ones CompositeFill describes
                    for (std::size_t d = 0; d < dim; ++d)
                        EXPECT_EQ(field[c].shape()[d],
                                  static_cast<std::uint32_t>(samples.shape()[d]));
                    view.push_back({field[c].data(), samples});
                    std::fill_n(field[c].data(), field[c].size(), value);
                }
            }
        }
        return made;
    }

    // node fields are the third component of an electric one, in 1D and 2D; here, arrays of nodes
    struct Nodes
    {
        std::vector<std::vector<std::vector<double>>> values;
        std::vector<LevelViews<dim>> views;
    };
    Nodes makeNodes(double const value) const
    {
        Nodes made;
        for (std::size_t l = 0; l < levels.size(); ++l)
        {
            auto& values = made.values.emplace_back();
            auto& views  = made.views.emplace_back();
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
            {
                auto const samples
                    = Centering<dim>{Quantity::node, 0}.samplesOf(grown(box(l, i), widths.ghosts));
                auto& v = values.emplace_back(samples.size(), value);
                views.push_back({{v.data(), samples}});
            }
        }
        return made;
    }


    // the samples particles of patch p may read through the filter: up to `reach` from its cells
    // that are not refined
    Boxes<dim> readBy(Quantity const quantity, std::size_t const l, std::size_t const p,
                      std::size_t const c, int const reach) const
    {
        Centering<dim> const centering{quantity, c};
        auto const& cells = levels[l].patches[p].box;
        Boxes<dim> const all{centering.samplesOf(grown(cells, reach))};
        auto notRead = all;
        for (auto const& free : levels.notRefined(l, cells))
            notRead = without(notRead, centering.samplesOf(grown(free, reach)));
        return without(all, notRead);
    }

    // fn(level, local patch, component, sample)
    void forEachRead(Quantity const quantity, int const reach, auto&& fn) const
    {
        for (std::size_t l = 0; l < levels.size(); ++l)
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                for (std::size_t c = 0; c < nbrComponents(quantity); ++c)
                    for (auto const& samples : readBy(quantity, l, levels[l].local[i], c, reach))
                        forEachPoint(samples, [&](auto const& s) { fn(l, i, c, s); });
    }

    Boxes<dim> unknowns(Quantity const quantity, std::size_t const l, std::size_t const c,
                        Box<dim> const& samples) const
    {
        Centering<dim> const centering{quantity, c};
        if (quantity != Quantity::magnetic)
            return without(levels.inside(l, centering, samples),
                           levels.covered(l, centering, samples));
        // B: no refined cell around
        auto const cells = centering.cellsOf(samples);
        Boxes<dim> left{samples};
        for (auto const& refinedCells : without(Boxes<dim>{cells}, levels.notRefined(l, cells)))
            left = without(left, centering.samplesOf(refinedCells));
        return left;
    }

    // on the samples of the patches, without ghosts
    void forEachUnknown(Quantity const quantity, auto&& fn) const
    {
        for (std::size_t l = 0; l < levels.size(); ++l)
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                for (std::size_t c = 0; c < nbrComponents(quantity); ++c)
                    for (auto const& samples :
                         unknowns(quantity, l, c, Centering<dim>{quantity, c}.samplesOf(box(l, i))))
                        forEachPoint(samples, [&](auto const& s) { fn(l, i, c, s); });
    }

    // patches of the level holding a sample, without ghosts
    int nbrHolders(Quantity const quantity, std::size_t const l, std::size_t const c,
                   Point<dim> const& s) const
    {
        int n = 0;
        for (auto const& patch : levels[l].patches)
            for (auto const& shift : levels[l].shifts)
                n += core::isIn(
                    s, core::shift(Centering<dim>{quantity, c}.samplesOf(patch.box), shift));
        return n;
    }

    // a number that looks random, the same for all the copies of a sample
    double noise(std::size_t const l, std::size_t const c, Point<dim> const& s) const
    {
        long long k = 15485863LL * (l + 1) + 1299709LL * (c + 1);
        for (std::size_t d = 0; d < dim; ++d)
        {
            long long const n = nbrCells << l;
            long long const i = (s[d] % n + n) % n;
            k += (104729 + 7919 * static_cast<long long>(d)) * i * (i + 31 + 7 * d);
            k = k * 48271 % 2147483647;
        }
        return k / 2147483647. - 0.5;
    }

    // in coarse cells
    static double position(Centering<dim> const& centering, std::size_t const l,
                           Point<dim> const& s, std::size_t const d)
    {
        return (s[d] + (centering.primal[d] ? 0. : 0.5)) / (1 << l);
    }

    // without the periodic seam of a linear function: copies across the domain are left out
    bool inDomain(Centering<dim> const& centering, std::size_t const l, Point<dim> const& s) const
    {
        for (std::size_t d = 0; d < dim; ++d)
        {
            auto const x = position(centering, l, s, d);
            if (x < 5 or x > nbrCells - 5)
                return false;
        }
        return true;
    }

    // F f, on the samples particles read directly
    Fields filtered(Quantity const quantity, Fields& f, Filter const& filter) const
    {
        auto out = make(quantity, nan_);
        for (std::size_t l = 0; l < levels.size(); ++l)
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                filter.apply(gridLayout(l, i), f.fields[l][i].super(), out.fields[l][i].super());
        return out;
    }

    // the same through a FilterBridge
    Fields bridged(Quantity const quantity, Fields& f, Filter const& filter, int const width) const
    {
        auto out = make(quantity, 0.);
        FilterBridge<dim>{levels, quantity, filter.weights(), width,
                          core::ConstArray<double, dim>(H)}
            .apply(f.views, out.views, [&](std::size_t const l) {
                for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                    filter.apply(gridLayout(l, i), f.fields[l][i].super(),
                                 out.fields[l][i].super());
            });
        return out;
    }


    CompositeLevels<dim> levels;
    int nbrCells;
    FillWidths widths{};

private:
    static auto patchesOf_(Layout<dim> const& layout)
    {
        std::vector<std::vector<typename CompositeLevels<dim>::Patch>> levels;
        int next = 0;
        for (auto const& boxes : layout.levels)
        {
            auto& level = levels.emplace_back();
            for (auto const& b : boxes)
                level.push_back({b, next++ % mpi::size()});
        }
        return levels;
    }
};


template<typename Dim>
class FKComposite : public ::testing::Test
{
protected:
    static constexpr std::size_t dim = Dim::value;
    using Composite_t                = Composite<dim>;

    void onEachLayout(auto&& test)
    {
        for (auto const& layout : layouts<dim>())
        {
            SCOPED_TRACE(layout.name);
            Composite_t composite{layout};
            test(composite, layout.name);
        }
    }

    static auto noisy(Composite_t const& composite, Quantity const quantity)
    {
        auto f = composite.make(quantity, nan_);
        composite.forEachUnknown(quantity, [&](auto l, auto i, auto c, auto const& s) {
            f.views[l][i][c](s) = composite.noise(l, c, s);
        });
        return f;
    }
};

using Dims = ::testing::Types<std::integral_constant<std::size_t, 1>,
                              std::integral_constant<std::size_t, 2>,
                              std::integral_constant<std::size_t, 3>>;
TYPED_TEST_SUITE(FKComposite, Dims);



// NaN everywhere but on the unknowns: every sample a particle reads must get a number, and all the
// copies of a sample the same bits
TYPED_TEST(FKComposite, fillsAllTheSamplesTheParticlesRead)
{
    this->onEachLayout([&](auto& composite, auto const&) {
        for (auto const quantity : {Quantity::electric, Quantity::magnetic})
        {
            auto f = this->noisy(composite, quantity);
            CompositeFill<TestFixture::dim> fill{composite.levels, quantity};
            fill.fill(f.views);

            double missing = 0, read = 0;
            composite.forEachRead(quantity, 4, [&](auto l, auto i, auto c, auto const& s) {
                ++read;
                missing += !std::isfinite(f.views[l][i][c](s));
            });
            EXPECT_EQ(sumOverRanks(missing), 0);
            EXPECT_GT(sumOverRanks(read), 0);

            // all the samples of a rank holding a position, periodic images included
            using Key
                = std::pair<std::pair<std::size_t, std::size_t>, std::array<int, TestFixture::dim>>;
            std::map<Key, double> seen;
            std::size_t different = 0, shared = 0;
            composite.forEachRead(quantity, 4, [&](auto l, auto i, auto c, auto const& s) {
                Key key{{l, c}, {}};
                for (std::size_t d = 0; d < TestFixture::dim; ++d)
                {
                    int const n   = composite.nbrCells << l;
                    key.second[d] = (s[d] % n + n) % n;
                }
                auto const value       = f.views[l][i][c](s);
                auto const [it, isNew] = seen.emplace(key, value);
                shared += !isNew;
                different += it->second != value;
            });
            EXPECT_EQ(different, 0u);
            if (mpi::size() == 1)
            {
                EXPECT_GT(shared, 0u);
            }
        }
    });
}


TYPED_TEST(FKComposite, givesBackConstantsAndLinearFields)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const& name) {
        auto const linear = [&](auto const& centering, auto l, auto const& s) {
            double value = 0.3;
            for (std::size_t d = 0; d < dim; ++d)
                value += (1. - 1.7 * d) * composite.position(centering, l, s, d);
            return value;
        };

        for (auto const quantity : {Quantity::electric, Quantity::magnetic})
        {
            CompositeFill<dim> fill{composite.levels, quantity};
            auto f = composite.make(quantity, nan_);
            composite.forEachUnknown(
                quantity, [&](auto l, auto i, auto c, auto const& s) { f.views[l][i][c](s) = 1.; });
            fill.fill(f.views);
            double error = 0;
            composite.forEachRead(quantity, 4, [&](auto l, auto i, auto c, auto const& s) {
                error = std::max(error, std::abs(f.views[l][i][c](s) - 1.));
            });
            EXPECT_EQ(maxOverRanks(error), 0.);

            auto g = composite.make(quantity, nan_);
            composite.forEachUnknown(quantity, [&](auto l, auto i, auto c, auto const& s) {
                g.views[l][i][c](s) = linear(Centering<dim>{quantity, c}, l, s);
            });
            fill.fill(g.views);
            auto const F = composite.filtered(quantity, g,
                                              typename Composite<dim>::Filter{"two_pass", 0.05});
            std::array<double, 2> seen{}; // coarse level, finer ones
            double bare = 0;
            composite.forEachRead(quantity, 4, [&](auto l, auto i, auto c, auto const& s) {
                Centering<dim> const centering{quantity, c};
                if (composite.inDomain(centering, l, s))
                    bare = std::max(bare, std::abs(g.views[l][i][c](s) - linear(centering, l, s)));
            });
            composite.forEachRead(quantity, 0, [&](auto l, auto i, auto c, auto const& s) {
                Centering<dim> const centering{quantity, c};
                if (composite.inDomain(centering, l, s))
                    seen[l > 0] = std::max(seen[l > 0],
                                           std::abs(F.views[l][i][c](s) - linear(centering, l, s)));
            });
            bare = maxOverRanks(bare);
            for (auto& e : seen)
                e = maxOverRanks(e);
            if (quantity == Quantity::magnetic)
            {
                EXPECT_LT(bare, 1e-13);
            }
            else if (mpi::rank() == 0)
                std::cout << dim << "D " << name << ": linear E, error in coarse cells: filled "
                          << bare << ", read through F: outside " << seen[0] << " inside "
                          << seen[1] << "\n";
        }

        // nodes: linear is exact, and so is a constant E = its gradient
        CompositeFill<dim> fill{composite.levels, Quantity::node};
        auto phi = composite.makeNodes(nan_);
        Centering<dim> const node{Quantity::node, 0};
        composite.forEachUnknown(Quantity::node, [&](auto l, auto i, auto c, auto const& s) {
            phi.views[l][i][c](s) = linear(node, l, s);
        });
        fill.fill(phi.views);
        double error = 0;
        composite.forEachRead(Quantity::node, 4, [&](auto l, auto i, auto c, auto const& s) {
            if (composite.inDomain(node, l, s))
                error = std::max(error, std::abs(phi.views[l][i][c](s) - linear(node, l, s)));
        });
        EXPECT_LT(maxOverRanks(error), 1e-13);
    });
}


// max |F Q grad phi - grad F Q phi|, over the samples particles read directly. `spoil` changes the
// filled E before F
template<std::size_t dim>
double gradientMismatch(Composite<dim>& composite, auto&& spoil)
{
    auto phi = composite.makeNodes(nan_);
    composite.forEachUnknown(Quantity::node, [&](auto l, auto i, auto c, auto const& s) {
        phi.views[l][i][c](s) = composite.noise(l, c, s);
    });
    CompositeFill<dim> nodeFill{composite.levels, Quantity::node};
    nodeFill.fill(phi.views);

    auto const next = [](auto s, auto const d) {
        ++s[d];
        return s;
    };
    auto E = composite.make(Quantity::electric, nan_);
    composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c, auto const& s) {
        auto const& p       = phi.views[l][i][0];
        E.views[l][i][c](s) = c < dim ? (p(next(s, c)) - p(s)) / composite.cell(l) : p(s);
    });
    CompositeFill<dim> fill{composite.levels, Quantity::electric};
    fill.fill(E.views);
    spoil(E);

    // phi in a node component of an electric field, to go through the same filter
    typename Composite<dim>::Filter const filter{"two_pass", 0.05};
    auto const FE = composite.filtered(Quantity::electric, E, filter);

    double mismatch = 0;
    composite.forEachRead(Quantity::electric, 0, [&](auto l, auto i, auto c, auto const& s) {
        std::array<double, 4> const w{0.95 / 2 + 0.05, 0.95 * 9 / 32, 0., -0.95 / 32};
        auto const Fphi = [&](auto const& at) {
            double sum = 0;
            forEachPoint(cube<dim>(-3, 3), [&](auto const& m) {
                double weight = 1.;
                for (std::size_t d = 0; d < dim; ++d)
                    weight *= w[std::abs(m[d])];
                if (weight != 0.)
                    sum += weight * phi.views[l][i][0](at + m);
            });
            return sum;
        };
        double const expected
            = c < dim ? (Fphi(next(s, c)) - Fphi(s)) / composite.cell(l) : Fphi(s);
        mismatch = std::max(mismatch, std::abs(FE.views[l][i][c](s) - expected) * H);
    });
    return maxOverRanks(mismatch);
}

TYPED_TEST(FKComposite, filledGradientIsTheGradientOfTheFill)
{
    this->onEachLayout([&](auto& composite, auto const& name) {
        auto const mismatch = gradientMismatch(composite, [](auto&) {});
        EXPECT_LT(mismatch, 1e-14);
        if (mpi::rank() == 0)
            std::cout << TestFixture::dim << "D " << name << ": F Q grad - grad F Q " << mismatch
                      << "\n";
    });
}

// the test above must see a wrong fill, that constants and transposes do not: here, E beyond the
// border comes from one sample further along itself
TYPED_TEST(FKComposite, wrongFillIsSeen)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const&) {
        if (composite.levels.size() == 1)
            return;
        auto const mismatch = gradientMismatch(composite, [&](auto& E) {
            for (std::size_t l = 1; l < composite.levels.size(); ++l)
                for (std::size_t i = 0; i < E.views[l].size(); ++i)
                    for (std::size_t c = 0; c < dim; ++c)
                    {
                        Centering<dim> const centering{Quantity::electric, c};
                        auto all = E.views[l][i][c].box;
                        --all.upper[c];
                        for (auto const& beyond :
                             without(Boxes<dim>{all}, composite.levels.inside(l, centering, all)))
                            forEachPoint(beyond, [&](auto s) {
                                auto& value = E.views[l][i][c](s);
                                ++s[c];
                                value = E.views[l][i][c](s);
                            });
                    }
        });
        EXPECT_GT(mismatch, 1e-3);
    });
}


// x . (F Q y) = (transpose(Q) transpose(F) x) . y, x unrelated from one patch to another
TYPED_TEST(FKComposite, transposeIsTheTranspose)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const&) {
        for (std::string const name : {"none", "two_pass"})
        {
            typename Composite<dim>::Filter const filter{name, 0.05};
            CompositeFill<dim> fill{composite.levels, Quantity::electric};
            auto y        = this->noisy(composite, Quantity::electric);
            auto const y0 = this->noisy(composite, Quantity::electric);
            fill.fill(y.views);
            auto Fy    = filter.active() ? composite.filtered(Quantity::electric, y, filter)
                                         : composite.make(Quantity::electric, nan_);
            auto& seen = filter.active() ? Fy : y;

            std::mt19937_64 gen(11 + mpi::rank());
            std::normal_distribution<double> normal;
            auto x      = composite.make(Quantity::electric, 0.);
            double left = 0, scale = 0;
            // what particles deposit on: 1 sample from their cells at most
            for (std::size_t l = 0; l < composite.levels.size(); ++l)
                for (std::size_t i = 0; i < composite.levels[l].local.size(); ++i)
                    for (auto const& cells : composite.levels.notRefined(l, composite.box(l, i)))
                        for (std::size_t c = 0; c < 3; ++c)
                        {
                            Centering<dim> const centering{Quantity::electric, c};
                            auto reach = centering.samplesOf(cells);
                            for (std::size_t d = 0; d < dim; ++d)
                                if (!centering.primal[d])
                                {
                                    --reach.lower[d];
                                    ++reach.upper[d];
                                }
                            forEachPoint(reach, [&](auto const& s) {
                                double const value = normal(gen);
                                x.views[l][i][c](s) += value;
                                left += value * seen.views[l][i][c](s);
                                scale += std::abs(value * seen.views[l][i][c](s));
                            });
                        }
            if (filter.active())
                for (std::size_t l = 0; l < composite.levels.size(); ++l)
                    for (std::size_t i = 0; i < composite.levels[l].local.size(); ++i)
                        filter.transpose(composite.gridLayout(l, i), x.fields[l][i].super());
            fill.transpose(x.views);

            double right = 0;
            composite.forEachUnknown(
                Quantity::electric, [&](auto l, auto i, auto c, auto const& s) {
                    right += x.views[l][i][c](s) * y0.views[l][i][c](s)
                             / composite.nbrHolders(Quantity::electric, l, c, s);
                });
            scale = sumOverRanks(scale);
            EXPECT_GT(scale, 0.);
            EXPECT_LT(std::abs(sumOverRanks(left) - sumOverRanks(right)) / scale, 1e-14) << name;

            // copies of an unknown: same bits
            std::map<std::pair<std::pair<std::size_t, std::size_t>, std::array<int, dim>>, double>
                values;
            std::size_t different = 0;
            composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c,
                                                             auto const& s) {
                std::array<int, dim> node;
                for (std::size_t d = 0; d < dim; ++d)
                    node[d] = s[d] % (composite.nbrCells << l);
                auto const value = x.views[l][i][c](s);
                different += values.emplace(std::pair{std::pair{l, c}, node}, value).first->second
                             != value;
            });
            EXPECT_EQ(different, 0u);
        }

        // nodes, for the charge
        CompositeFill<dim> fill{composite.levels, Quantity::node};
        auto y = composite.makeNodes(nan_), x = composite.makeNodes(0.);
        composite.forEachUnknown(Quantity::node, [&](auto l, auto i, auto c, auto const& s) {
            y.views[l][i][c](s) = composite.noise(l, c, s);
        });
        fill.fill(y.views);
        std::mt19937_64 gen(5 + mpi::rank());
        std::normal_distribution<double> normal;
        double left = 0, right = 0, scale = 0;
        composite.forEachRead(Quantity::node, 4, [&](auto l, auto i, auto c, auto const& s) {
            auto const value    = normal(gen);
            x.views[l][i][c](s) = value;
            left += value * y.views[l][i][c](s);
            scale += std::abs(value * y.views[l][i][c](s));
        });
        fill.transpose(x.views);
        composite.forEachUnknown(Quantity::node, [&](auto l, auto i, auto c, auto const& s) {
            right += x.views[l][i][c](s) * composite.noise(l, c, s)
                     / composite.nbrHolders(Quantity::node, l, c, s);
        });
        EXPECT_LT(std::abs(sumOverRanks(left) - sumOverRanks(right)) / sumOverRanks(scale), 1e-14);
    });
}


// ---- filtered fields joined at the borders (FilterBridge) ----

static std::array<double, 4> const filterWeights{0.95 / 2 + 0.05, 0.95 * 9 / 32, 0., -0.95 / 32};

template<std::size_t dim>
void forEachFilterNode(auto&& fn)
{
    forEachPoint(cube<dim>(-3, 3), [&](auto const& m) {
        double weight = 1.;
        for (std::size_t d = 0; d < dim; ++d)
            weight *= filterWeights[std::abs(m[d])];
        if (weight != 0.)
            fn(m, weight);
    });
}

// F on arrays of nodes, and its transpose
template<std::size_t dim>
void filterNodes(Composite<dim> const& composite, std::size_t const l, LevelViews<dim> const& in,
                 LevelViews<dim> const& out)
{
    for (std::size_t i = 0; i < in.size(); ++i)
        forEachPoint(grown(Centering<dim>{Quantity::node, 0}.samplesOf(composite.box(l, i)), 1),
                     [&](auto const& s) {
                         double sum = 0.;
                         forEachFilterNode<dim>(
                             [&](auto const& m, double const w) { sum += w * in[i][0](s + m); });
                         out[i][0](s) = sum;
                     });
}

template<std::size_t dim>
void filterNodesTransposed(Composite<dim> const& composite, std::size_t const l,
                           LevelViews<dim> const& f)
{
    for (std::size_t i = 0; i < f.size(); ++i)
    {
        auto const& view = f[i][0];
        std::vector<double> values(view.box.size(), 0.);
        View<dim> const out{values.data(), view.box};
        forEachPoint(grown(Centering<dim>{Quantity::node, 0}.samplesOf(composite.box(l, i)), 1),
                     [&](auto const& s) {
                         forEachFilterNode<dim>(
                             [&](auto const& m, double const w) { out(s + m) += w * view(s); });
                     });
        std::ranges::copy(values, view.data);
    }
}


// a noisy node field phi, E = grad phi, and both as the particles read them
template<std::size_t dim>
struct ReadNoise
{
    using Filter = Composite<dim>::Filter;

    // width 0: F alone
    ReadNoise(Composite<dim>& composite, int const width)
        : phi{composite.makeNodes(nan_)}
        , readPhi{composite.makeNodes(0.)}
        , E{composite.make(Quantity::electric, nan_)}
        , readE{composite.make(Quantity::electric, 0.)}
    {
        FillWidths widths;
        if (width > 0)
            widths.strip = FilterBridge<dim>::strip(width);
        composite.forEachUnknown(Quantity::node, [&](auto l, auto i, auto c, auto const& s) {
            phi.views[l][i][c](s) = composite.noise(l, c, s);
        });
        CompositeFill<dim>{composite.levels, Quantity::node, widths}.fill(phi.views);
        composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c, auto const& s) {
            auto const& p = phi.views[l][i][0];
            auto next     = s;
            if (c < dim)
                ++next[c];
            E.views[l][i][c](s) = c < dim ? (p(next) - p(s)) / composite.cell(l) : p(s);
        });
        CompositeFill<dim>{composite.levels, Quantity::electric, widths}.fill(E.views);

        Filter const filter{"two_pass", 0.05};
        auto const onLevel = [&](std::size_t const l) {
            filterNodes(composite, l, phi.views[l], readPhi.views[l]);
        };
        if (width > 0)
        {
            readE = composite.bridged(Quantity::electric, E, filter, width);
            FilterBridge<dim>{composite.levels, Quantity::node, filter.weights(), width,
                              core::ConstArray<double, dim>(H)}
                .apply(phi.views, readPhi.views, onLevel);
        }
        else
        {
            readE = composite.filtered(Quantity::electric, E, filter);
            for (std::size_t l = 0; l < composite.levels.size(); ++l)
                onLevel(l);
        }
    }

    Composite<dim>::Nodes phi, readPhi;
    Composite<dim>::Fields E, readE;
};


// T grad = grad N: what the current puts in div E is what the charge says. One sample beyond the
// cells of the particles is read too
TYPED_TEST(FKComposite, bridgedGradientIsTheGradientOfTheBridge)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const&) {
        for (int const width : {1, 2, 3})
        {
            ReadNoise<dim> const read{composite, width};
            double worst = 0;
            composite.forEachRead(
                Quantity::electric, 1, [&](auto l, auto i, auto c, auto const& s) {
                    auto const& p = read.readPhi.views[l][i][0];
                    auto next     = s;
                    if (c < dim)
                        ++next[c];
                    double const expected = c < dim ? (p(next) - p(s)) / composite.cell(l) : p(s);
                    // a NaN must not pass
                    auto const error = std::abs(read.readE.views[l][i][c](s) - expected) * H;
                    worst = error <= worst ? worst : std::isfinite(error) ? error : 1e300;
                });
            EXPECT_LT(maxOverRanks(worst), 3e-14) << "width " << width;
        }
    });
}


// The charge of a particle is the same from both sides of a border, for any field: it reads the
// same phi on level l - 1 as on level l, everywhere it can change level, that is from half a cell
// of level l outside to half a cell of level l - 1 inside. Without the bridge it does not
TYPED_TEST(FKComposite, aParticleOnABorderHasOneCharge)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const& name) {
        auto const& levels = composite.levels;
        // {level of the border, position in cells of this level}
        std::vector<std::pair<std::size_t, std::array<double, dim>>> places;
        std::mt19937_64 gen(3); // the same on all ranks
        std::uniform_real_distribution<double> uniform;
        for (std::size_t l = 1; l < levels.size(); ++l)
            for (auto const& patch : levels[l].patches)
                for (int n = 0; n < 200; ++n)
                {
                    std::array<double, dim> x;
                    for (std::size_t d = 0; d < dim; ++d)
                        x[d] = patch.box.lower[d] - 0.5
                               + uniform(gen) * (patch.box.upper[d] - patch.box.lower[d] + 2);
                    double inside = 1e9;
                    for (auto const& cells : levels.outside(l, grown(patch.box, 3)))
                    {
                        double gap = 0;
                        for (std::size_t d = 0; d < dim; ++d)
                            gap = std::max({gap, cells.lower[d] - x[d], x[d] - cells.upper[d] - 1});
                        inside = std::min(inside, gap);
                    }
                    if (inside <= 1.)
                        places.push_back({l, x});
                }
        if (levels.size() == 1)
            return;
        ASSERT_GT(places.size(), 10u);

        // phi interpolated from the nodes of level l, on the first patch that holds the place, or
        // is half a cell from it
        auto const readOn = [&](auto const& views, std::size_t const l, std::array<double, dim> x) {
            for (std::size_t p = 0; p < levels[l].patches.size(); ++p)
                for (auto const& shift : levels[l].shifts)
                {
                    auto const& box = levels[l].patches[p].box;
                    bool holds      = true;
                    Point<dim> node;
                    std::array<double, dim> away;
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        double const at = x[d] - shift[d];
                        holds   = holds and at >= box.lower[d] - 0.5 and at <= box.upper[d] + 1.5;
                        node[d] = static_cast<int>(std::floor(at));
                        away[d] = at - node[d];
                    }
                    if (!holds)
                        continue;
                    if (levels[l].patches[p].rank != levels.rank())
                        return 0.;
                    auto const i = std::ranges::find(levels[l].local, p) - levels[l].local.begin();
                    double sum   = 0;
                    forEachPoint(cube<dim>(0, 1), [&](auto const& corner) {
                        double w = 1.;
                        for (std::size_t d = 0; d < dim; ++d)
                            w *= corner[d] ? away[d] : 1. - away[d];
                        if (w != 0.)
                            sum += w * views[l][i][0](node + corner);
                    });
                    return sum;
                }
            return nan_;
        };

        for (int const width : {0, 1, 2, 3})
        {
            ReadNoise<dim> const read{composite, width};
            std::vector<double> jumps(levels.size(), 0.);
            for (auto const& [l, x] : places)
            {
                auto coarse = x;
                for (auto& v : coarse)
                    v /= 2;
                auto const jump
                    = std::abs(sumOverRanks(readOn(read.readPhi.views, l, x))
                               - sumOverRanks(readOn(read.readPhi.views, l - 1, coarse)));
                ASSERT_TRUE(std::isfinite(jump));
                jumps[l] = std::max(jumps[l], jump);
            }
            for (std::size_t l = 1; l < levels.size(); ++l)
                if (width > 0)
                {
                    EXPECT_LT(jumps[l], 1e-14) << "level " << l << " width " << width;
                }
                else
                {
                    EXPECT_GT(jumps[l], 0.05) << "level " << l;
                }
            if (mpi::rank() == 0 and width == 0)
                std::cout << "JUMP " << dim << "D " << name << " without bridge: " << jumps[1]
                          << "\n";
        }
    });
}


// a line of charges along the middle of a face of "one box", given by the coarse level minus by the
// fine one, through the filter: sum over the unknown nodes of the absolute values, per unit charge.
// 0.83 without the bridge, as in the sandbox (shift_filter/static.py)
TEST(FKCompositeBridge, chargeJumpOnAFace)
{
    auto const all    = layouts<2>();
    auto const layout = std::ranges::find(all, "one box", &Layout<2>::name);
    ASSERT_NE(layout, all.end());
    Composite<2> composite{*layout};
    auto const& levels   = composite.levels;
    int const nbrCharges = 64;
    for (int const width : {0, 2})
    {
        auto charge = composite.makeNodes(0.);
        for (int n = 0; n < nbrCharges; ++n)
        {
            double const x = 12 + (n + 0.5) / 8, y = 10; // in coarse cells
            for (std::size_t l = 0; l < 2; ++l)
            {
                Point<2> const cell{static_cast<int>(x * (1 << l)), static_cast<int>(y) << l};
                Point<2> const next{cell[0] + 1, cell[1]};
                double const away    = x * (1 << l) - cell[0];
                double const density = (l == 0 ? 1. : -1.) / cellVolume<2>(l) / nbrCharges;
                for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                    if (core::isIn(cell, composite.box(l, i)))
                    {
                        charge.views[l][i][0](cell) += density * (1. - away);
                        charge.views[l][i][0](next) += density * away;
                    }
            }
        }

        auto const onLevel
            = [&](std::size_t const l) { filterNodesTransposed(composite, l, charge.views[l]); };
        FillWidths widths;
        if (width > 0)
        {
            widths.strip = FilterBridge<2>::strip(width);
            FilterBridge<2>{levels, Quantity::node, filterWeights, width,
                            core::ConstArray<double, 2>(H)}
                .transpose(charge.views, onLevel);
        }
        else
            for (std::size_t l = 0; l < 2; ++l)
                onLevel(l);
        timesCellVolumes(charge.views, 1.);
        CompositeFill<2>{levels, Quantity::node, widths}.transpose(charge.views);

        double jump = 0;
        composite.forEachUnknown(Quantity::node, [&](auto l, auto i, auto c, auto const& s) {
            jump += std::abs(charge.views[l][i][c](s))
                    / composite.nbrHolders(Quantity::node, l, c, s);
        });
        EXPECT_NEAR(sumOverRanks(jump), width > 0 ? 0. : 0.83, width > 0 ? 1e-14 : 0.005);
    }
}


TYPED_TEST(FKComposite, bridgeGivesBackConstantsAndLinearNodes)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const& name) {
        int const width = 2;
        FillWidths widths;
        widths.strip = FilterBridge<dim>::strip(width);
        typename Composite<dim>::Filter const filter{"two_pass", 0.05};
        auto const linear = [&](auto const& centering, auto l, auto const& s) {
            double value = 0.3;
            for (std::size_t d = 0; d < dim; ++d)
                value += (1. - 1.7 * d) * composite.position(centering, l, s, d);
            return value;
        };
        for (auto const quantity : {Quantity::electric, Quantity::magnetic})
            for (bool const isLinear : {false, true})
            {
                auto f = composite.make(quantity, nan_);
                composite.forEachUnknown(quantity, [&](auto l, auto i, auto c, auto const& s) {
                    f.views[l][i][c](s) = isLinear ? linear(Centering<dim>{quantity, c}, l, s) : 1.;
                });
                CompositeFill<dim>{composite.levels, quantity, widths}.fill(f.views);
                auto const read = composite.bridged(quantity, f, filter, width);
                double worst    = 0;
                composite.forEachRead(quantity, 0, [&](auto l, auto i, auto c, auto const& s) {
                    Centering<dim> const centering{quantity, c};
                    if (isLinear and !composite.inDomain(centering, l, s))
                        return;
                    auto const error = std::abs(read.views[l][i][c](s)
                                                - (isLinear ? linear(centering, l, s) : 1.));
                    worst = error <= worst ? worst : std::isfinite(error) ? error : 1e300;
                });
                worst = maxOverRanks(worst);
                if (!isLinear or quantity == Quantity::magnetic)
                {
                    EXPECT_LT(worst, 1e-13);
                }
                else if (mpi::rank() == 0)
                    std::cout << dim << "D " << name << ": linear E through the bridge, error "
                              << worst << " coarse cells\n";
            }

        auto phi = composite.makeNodes(nan_), read = composite.makeNodes(0.);
        Centering<dim> const node{Quantity::node, 0};
        composite.forEachUnknown(Quantity::node, [&](auto l, auto i, auto c, auto const& s) {
            phi.views[l][i][c](s) = linear(node, l, s);
        });
        CompositeFill<dim>{composite.levels, Quantity::node, widths}.fill(phi.views);
        FilterBridge<dim>{composite.levels, Quantity::node, filterWeights, width,
                          core::ConstArray<double, dim>(H)}
            .apply(phi.views, read.views, [&](std::size_t const l) {
                filterNodes(composite, l, phi.views[l], read.views[l]);
            });
        double worst = 0;
        composite.forEachRead(Quantity::node, 0, [&](auto l, auto i, auto c, auto const& s) {
            if (composite.inDomain(node, l, s))
                worst = std::max(worst, std::abs(read.views[l][i][c](s) - linear(node, l, s)));
        });
        EXPECT_LT(maxOverRanks(worst), 1e-13);
    });
}


// densities x that the particles of each patch give, x unrelated from one patch to another:
// x . (T Q y) over the cells = (transpose(Q) transpose(T) x) . y. Must fail: F alone on the way
// back
TYPED_TEST(FKComposite, bridgeTransposeIsTheTranspose)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const&) {
        int const width = 2;
        FillWidths widths;
        widths.strip       = FilterBridge<dim>::strip(width);
        auto const& levels = composite.levels;
        typename Composite<dim>::Filter const filter{"two_pass", 0.05};

        // {mismatch, copies of an unknown that differ}
        auto const mismatch = [&](Quantity const quantity, bool const isBridgedBack) {
            CompositeFill<dim> fill{levels, quantity, widths};
            FilterBridge<dim> bridge{levels, quantity, filter.weights(), width,
                                     core::ConstArray<double, dim>(H)};
            bool const isE = quantity == Quantity::electric;
            auto yE        = composite.make(Quantity::electric, nan_),
                 xE        = composite.make(Quantity::electric, 0.);
            auto readE     = composite.make(Quantity::electric, 0.);
            auto yN = composite.makeNodes(nan_), xN = composite.makeNodes(0.);
            auto readN       = composite.makeNodes(0.);
            auto const& y    = isE ? yE.views : yN.views;
            auto const& x    = isE ? xE.views : xN.views;
            auto const& read = isE ? readE.views : readN.views;

            composite.forEachUnknown(quantity, [&](auto l, auto i, auto c, auto const& s) {
                y[l][i][c](s) = composite.noise(l, c, s);
            });
            fill.fill(y);
            bridge.apply(y, read, [&](std::size_t const l) {
                if (!isE)
                    return filterNodes(composite, l, y[l], read[l]);
                for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                    filter.apply(composite.gridLayout(l, i), yE.fields[l][i].super(),
                                 readE.fields[l][i].super());
            });

            std::mt19937_64 gen(11 + mpi::rank());
            std::normal_distribution<double> normal;
            double left = 0, right = 0, scale = 0;
            composite.forEachRead(quantity, 1, [&](auto l, auto i, auto c, auto const& s) {
                double const value = normal(gen);
                x[l][i][c](s)      = value;
                double const part  = cellVolume<dim>(l) * value * read[l][i][c](s);
                left += part;
                scale += std::abs(part);
            });
            auto const onLevel = [&](std::size_t const l) {
                if (!isE)
                    return filterNodesTransposed(composite, l, x[l]);
                for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                    filter.transpose(composite.gridLayout(l, i), xE.fields[l][i].super());
            };
            if (isBridgedBack)
                bridge.transpose(x, onLevel);
            else
                for (std::size_t l = 0; l < levels.size(); ++l)
                    onLevel(l);
            timesCellVolumes(x, 1.);
            fill.transpose(x);

            std::map<std::pair<std::pair<std::size_t, std::size_t>, std::array<int, dim>>, double>
                values;
            std::size_t different = 0;
            composite.forEachUnknown(quantity, [&](auto l, auto i, auto c, auto const& s) {
                auto const value = x[l][i][c](s);
                right += value * composite.noise(l, c, s) / composite.nbrHolders(quantity, l, c, s);
                std::array<int, dim> at;
                for (std::size_t d = 0; d < dim; ++d)
                    at[d] = s[d] % (composite.nbrCells << l);
                different
                    += values.emplace(std::pair{std::pair{l, c}, at}, value).first->second != value;
            });
            EXPECT_EQ(different, 0u);
            return std::abs(sumOverRanks(left) - sumOverRanks(right)) / sumOverRanks(scale);
        };

        for (auto const quantity : {Quantity::electric, Quantity::node})
        {
            EXPECT_LT(mismatch(quantity, true), 1e-14);
            if (levels.size() > 1)
            {
                EXPECT_GT(mismatch(quantity, false), 1e-7);
            }
        }
    });
}


TYPED_TEST(FKComposite, volumesTileTheDomainAndAUniformBHasNoForce)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const&) {
        auto const& levels  = composite.levels;
        double const domain = std::pow(composite.nbrCells * H, dim);

        CompositeFill<dim> fill{levels, Quantity::electric};
        auto M = composite.make(Quantity::electric, 0.);
        for (std::size_t l = 0; l < levels.size(); ++l)
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                for (std::size_t c = 0; c < 3; ++c)
                    addCellVolumes(levels, l, levels[l].local[i],
                                   Centering<dim>{Quantity::electric, c}, composite.volume(l),
                                   M.views[l][i][c]);
        fill.transpose(M.views);
        std::array<double, 3> total{}, totalB{};
        double smallest = 1;
        composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c, auto const& s) {
            auto const volume = M.views[l][i][c](s);
            total[c] += volume / composite.nbrHolders(Quantity::electric, l, c, s);
            smallest = std::min(smallest, volume / composite.volume(l));
        });
        EXPECT_GT(smallest, 0.);

        // transpose of the curl on all the unknowns of B, times their volume, B = 1 1 1
        auto force      = composite.make(Quantity::electric, 0.);
        double magnetic = 0;
        for (std::size_t l = 0; l < levels.size(); ++l)
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                for (std::size_t c = 0; c < 3; ++c)
                {
                    Centering<dim> const centering{Quantity::magnetic, c};
                    auto const same = [](auto const& box) { return box; };
                    for (auto const& box :
                         levels.owned(l, levels[l].local[i], centering, levels[l].shifts, same))
                        forEachPoint(box, [&](auto const& s) {
                            auto const volume
                                = magneticVolume(levels, l, c, s, composite.volume(l));
                            EXPECT_EQ(
                                volume > 0,
                                !composite.unknowns(Quantity::magnetic, l, c, {s, s}).empty());
                            totalB[c] += volume;
                            magnetic = std::max(magnetic, volume / composite.volume(l));
                            if (volume == 0.)
                                return;
                            // (curl E)_c = d_a E_b - d_b E_a, no derivative out of the grid
                            for (auto const sign : {1, -1})
                            {
                                auto const a = (c + (sign > 0 ? 1 : 2)) % 3;
                                auto const b = (c + (sign > 0 ? 2 : 1)) % 3;
                                if (a >= dim)
                                    continue;
                                auto up = s;
                                ++up[a];
                                auto const w = sign * volume / composite.cell(l);
                                force.views[l][i][b](up) += w;
                                force.views[l][i][b](s) -= w;
                            }
                        });
                }
        for (std::size_t c = 0; c < 3; ++c)
        {
            EXPECT_NEAR(sumOverRanks(total[c]) / domain, 1., 1e-13);
            EXPECT_NEAR(sumOverRanks(totalB[c]) / domain, 1., 1e-13);
        }
        if (levels.size() > 1)
        {
            EXPECT_EQ(maxOverRanks(magnetic), 1.5);
        }

        fill.transpose(force.views);
        double largest = 0;
        composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c, auto const& s) {
            largest
                = std::max(largest, std::abs(force.views[l][i][c](s)) * H / composite.volume(l));
        });
        EXPECT_LT(maxOverRanks(largest), 1e-13);
    });
}


// after the fill, whatever the fine values: the coarse B on refined cells, border included, is the
// mean of the fine one, and rebuilding the fine B on the border keeps that mean
TYPED_TEST(FKComposite, coarseBIsTheMeanOfTheFineB)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const&) {
        auto B = this->noisy(composite, Quantity::magnetic);
        CompositeFill<dim> fill{composite.levels, Quantity::magnetic};
        fill.fill(B.views);

        double difference = 0, compared = 0, frozen = 0;
        for (std::size_t l = 1; l < composite.levels.size(); ++l)
            for (std::size_t i = 0; i < composite.levels[l].local.size(); ++i)
                for (std::size_t j = 0; j < composite.levels[l - 1].local.size(); ++j)
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        Centering<dim> const centering{Quantity::magnetic, c};
                        auto const common = centering.samplesOf(coarsened(composite.box(l, i)))
                                            * centering.samplesOf(composite.box(l - 1, j));
                        if (!common)
                            continue;
                        forEachPoint(*common, [&](auto const& s) {
                            auto const& coarse = B.views[l - 1][j][c];
                            if (std::isnan(coarse(s)))
                                return; // deeper than anything reads
                            Box<dim> fine;
                            for (std::size_t d = 0; d < dim; ++d)
                            {
                                fine.lower[d] = 2 * s[d];
                                fine.upper[d] = 2 * s[d] + !centering.primal[d];
                            }
                            double sum = 0;
                            forEachPoint(fine, [&](auto const& f) {
                                auto const value = B.views[l][i][c](f);
                                sum += value;
                                frozen
                                    = std::max(frozen, std::abs(value - composite.noise(l, c, f)));
                            });
                            difference
                                = std::max(difference, std::abs(sum / fine.size() - coarse(s)));
                            ++compared;
                        });
                    }
        if (composite.levels.size() > 1 and mpi::size() == 1)
        {
            EXPECT_GT(compared, 0);
        }
        EXPECT_LT(maxOverRanks(difference), 1e-14);
        if (composite.levels.size() > 1 and dim > 1 and mpi::size() == 1)
        {
            EXPECT_GT(frozen, 0.1); // the border was rebuilt
        }
    });
}


TYPED_TEST(FKComposite, particlesChangeLevelAndComeBackIdentical)
{
    static constexpr auto dim = TestFixture::dim;
    using Particles           = core::ParticleArray<dim>;
    using Particle            = core::Particle<dim>;

    this->onEachLayout([&](auto& composite, auto const&) {
        auto const& levels = composite.levels;
        std::vector<std::vector<Particles>> arrays(levels.size());
        std::vector<std::vector<Particles*>> pointers(levels.size());
        for (std::size_t l = 0; l < levels.size(); ++l)
        {
            arrays[l].reserve(levels[l].local.size());
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                pointers[l].push_back(&arrays[l].emplace_back(grown(composite.box(l, i), 10)));
        }

        // up to one cell out of every patch of every level, and into refined cells. v is the
        // position, in coarse cells, for the checks
        std::mt19937_64 gen(3 + mpi::rank());
        std::uniform_real_distribution<double> uniform;
        std::array<double, 2> before{}, after{}; // number, charge
        for (std::size_t l = 0; l < levels.size(); ++l)
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                forEachPoint(grown(composite.box(l, i), 1), [&](auto const& cell) {
                    // a move of one cell at most, from a cell that is not refined
                    if (levels.notRefined(l, grown(Box<dim>{cell, cell}, 1)).empty())
                        return;
                    Particle p;
                    p.weight = 0.1 + uniform(gen);
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        p.iCell[d] = cell[d];
                        p.delta[d] = uniform(gen);
                        p.v[d]     = (cell[d] + p.delta[d]) / (1 << l);
                    }
                    arrays[l][i].push_back(p);
                    before[0] += 1;
                    before[1] += p.weight * composite.volume(l);
                });

        ParticleTransfer<dim> transfer{levels};
        transfer(pointers);

        double wrong = 0, away = 0;
        for (std::size_t l = 0; l < levels.size(); ++l)
            for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                for (auto const& p : arrays[l][i])
                {
                    after[0] += 1;
                    after[1] += p.weight * composite.volume(l);
                    Point<dim> const cell{p.iCell};
                    wrong += !core::isIn(cell, composite.box(l, i));
                    wrong += levels.notRefined(l, {cell, cell}).empty();
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        wrong += p.delta[d] < 0 or p.delta[d] >= 1;
                        auto const moved = (cell[d] + p.delta[d]) / (1 << l) - p.v[d];
                        // up to a period
                        auto const n = composite.nbrCells;
                        away         = std::max(away, std::abs(moved - n * std::round(moved / n)));
                    }
                }
        EXPECT_EQ(sumOverRanks(wrong), 0);
        EXPECT_LT(maxOverRanks(away), 1e-14);
        EXPECT_EQ(sumOverRanks(before[0]), sumOverRanks(after[0]));
        EXPECT_NEAR(sumOverRanks(before[1]) / sumOverRanks(after[1]), 1., 1e-13);

        // nothing to do any more
        auto const sizes = [&] {
            std::vector<std::size_t> all;
            for (auto const& level : arrays)
                for (auto const& array : level)
                    all.push_back(array.size());
            return all;
        };
        auto const settled = sizes();
        transfer(pointers);
        EXPECT_EQ(sizes(), settled);

        // a particle beyond the patches next to its own
        if (!arrays[0].empty())
        {
            Particle p;
            for (std::size_t d = 0; d < dim; ++d)
                p.iCell[d] = composite.box(0, 0).lower[d] - 9;
            arrays[0][0].push_back(p);
        }
        EXPECT_THROW(transfer(pointers), std::runtime_error);
    });
}

TYPED_TEST(FKComposite, coarseParticleIsIdenticalAfterAVisitToTheFinerLevel)
{
    static constexpr auto dim = TestFixture::dim;
    std::mt19937_64 gen(3);
    std::uniform_real_distribution<double> uniform;
    double roundOff = 0;
    for (int n = 0; n < 100000; ++n)
    {
        core::Particle<dim> p;
        p.weight = uniform(gen);
        for (std::size_t d = 0; d < dim; ++d)
        {
            p.iCell[d] = static_cast<int>(100 * uniform(gen)) - 50;
            p.delta[d] = uniform(gen) * std::pow(2., -(n % 50));
            if (n % 2)
                p.delta[d] = std::nextafter(1. - p.delta[d], 0.);
            p.v[d] = uniform(gen);
        }
        ASSERT_TRUE(toCoarser(toFiner(p)) == p);

        // the other way: the position is rounded
        auto const q = toFiner(toCoarser(p));
        ASSERT_EQ(q.iCell, p.iCell);
        ASSERT_EQ(q.weight, p.weight);
        for (std::size_t d = 0; d < dim; ++d)
        {
            ASSERT_LT(q.delta[d], 1.);
            roundOff = std::max(roundOff, std::abs(q.delta[d] - p.delta[d]));
        }
    }
    EXPECT_LE(roundOff, std::numeric_limits<double>::epsilon());
}


// pairs of layouts a regrid goes through: a box that moves, grows, splits, disappears, comes back
template<std::size_t dim>
std::vector<std::array<Layout<dim>, 2>> regrids()
{
    std::vector<std::array<Layout<dim>, 2>> pairs;
    auto const all = layouts<dim>();
    for (auto const& from : all)
        for (auto const& to : all)
            if (from.cells == to.cells and from.levels[0].size() == to.levels[0].size())
                pairs.push_back({from, to});
    return pairs;
}

template<std::size_t dim>
struct ParticlesOfLevels
{
    using Particles = core::ParticleArray<dim>;

    explicit ParticlesOfLevels(Composite<dim> const& composite)
        : arrays(composite.levels.size())
        , pointers(1)
    {
        for (std::size_t l = 0; l < arrays.size(); ++l)
        {
            auto const nbrPatches = composite.levels[l].local.size();
            auto& onLevel         = pointers[0].emplace_back();
            arrays[l].reserve(nbrPatches);
            for (std::size_t i = 0; i < nbrPatches; ++i)
                onLevel.push_back(&arrays[l].emplace_back(grown(composite.box(l, i), 10)));
        }
    }

    std::vector<std::vector<Particles>> arrays;
    std::vector<std::vector<std::vector<Particles*>>> pointers; // of one population
};


// particles down, other levels, particles up: all there, each on the finest level where it is, and
// the same bits for those that end on the level where they were
TYPED_TEST(FKComposite, particlesGoThroughARegrid)
{
    static constexpr auto dim = TestFixture::dim;
    using Particle            = core::Particle<dim>;
    double identical = 0, rounded = 0;
    for (auto const& [from, to] : regrids<dim>())
    {
        SCOPED_TRACE(from.name + " -> " + to.name);
        Composite<dim> const before{from}, after{to};
        ParticlesOfLevels<dim> old{before}, now{after};

        // v: a number of its own, the same in both tables below
        std::map<double, std::pair<std::size_t, Particle>> loaded;
        std::mt19937_64 gen(3 + mpi::rank());
        std::uniform_real_distribution<double> uniform;
        std::array<double, 2> count{};
        for (std::size_t l = 0; l < before.levels.size(); ++l)
            for (std::size_t i = 0; i < old.arrays[l].size(); ++i)
                for (auto const& cells : before.levels.notRefined(l, before.box(l, i)))
                    forEachPoint(cells, [&](auto const& cell) {
                        Particle p;
                        p.weight = std::pow(2., dim * l);
                        for (std::size_t d = 0; d < dim; ++d)
                        {
                            p.iCell[d] = cell[d];
                            p.delta[d] = uniform(gen);
                        }
                        p.v[0] = l;
                        p.v[1] = p.delta[0]; // to the last bit
                        p.v[2] = (cell[0] + p.delta[0]) / (1 << l);
                        old.arrays[l][i].push_back(p);
                        ++count[0];
                    });

        ParticleRegrid<dim> waiting;
        waiting.takeDown(before.levels, old.pointers);
        for (std::size_t l = 1; l < old.arrays.size(); ++l)
            for (auto const& array : old.arrays[l])
                EXPECT_EQ(array.size(), 0u);
        for (std::size_t i = 0; i < now.arrays[0].size(); ++i) // level 0 stays
            for (auto const& p : old.arrays[0][i])
                now.arrays[0][i].push_back(p);
        waiting.putBack(after.levels, now.pointers);
        ParticleTransfer<dim> transfer{after.levels};
        for (std::size_t l = 1; l < after.levels.size(); ++l)
            transfer(now.pointers[0]);

        double wrong = 0;
        for (std::size_t l = 0; l < after.levels.size(); ++l)
            for (std::size_t i = 0; i < now.arrays[l].size(); ++i)
                for (auto const& p : now.arrays[l][i])
                {
                    ++count[1];
                    Point<dim> const cell{p.iCell};
                    wrong += !core::isIn(cell, after.box(l, i));
                    wrong += after.levels.notRefined(l, {cell, cell}).empty();
                    wrong += p.weight != std::pow(2., dim * l);
                    wrong += std::abs((cell[0] + p.delta[0]) / (1 << l) - p.v[2]) > 1e-14;
                    if (p.v[0] == l)
                    {
                        wrong += p.delta[0] != p.v[1];
                        identical += l > 0;
                    }
                    else
                        ++rounded;
                }
        EXPECT_EQ(sumOverRanks(wrong), 0);
        EXPECT_EQ(sumOverRanks(count[0]), sumOverRanks(count[1]));

        // nothing waits any more
        waiting.putBack(after.levels, now.pointers);
        double again = 0;
        for (auto const& level : now.arrays)
            for (auto const& array : level)
                again += array.size();
        EXPECT_EQ(again, count[1]);
    }
    EXPECT_GT(sumOverRanks(identical), 0);
    EXPECT_GT(sumOverRanks(rounded), 0);
}


// E of a new level: the gradient of the fill of the nodes, the old values where the old level was,
// and the same bits on all the patches holding a sample
TYPED_TEST(FKComposite, newLevelGetsEOfTheOldOneThenOfTheCoarser)
{
    static constexpr auto dim = TestFixture::dim;
    auto constexpr E          = Quantity::electric;
    double kept = 0, refinedOnes = 0;
    for (auto const& [from, to] : regrids<dim>())
    {
        if (from.levels.size() != 2 or to.levels.size() != 2)
            continue;
        SCOPED_TRACE(from.name + " -> " + to.name);
        Composite<dim> const before{from}, after{to};

        // everywhere on both levels, copies equal: a gradient on the coarse one
        auto const node
            = [&](std::size_t const l, Point<dim> const& s) { return before.noise(l, 7, s); };
        auto const gradient = [&](std::size_t const l, std::size_t const c, Point<dim> const& s) {
            if (c >= dim)
                return node(l, s);
            auto next = s;
            ++next[c];
            return (node(l, next) - node(l, s)) / before.cell(l);
        };
        auto const set = [&](auto const& composite, std::size_t const l, auto& f, auto&& value) {
            for (std::size_t i = 0; i < composite.levels[l].local.size(); ++i)
                for (std::size_t c = 0; c < 3; ++c)
                    forEachPoint(Centering<dim>{E, c}.samplesOf(composite.box(l, i)),
                                 [&](auto const& s) { f.views[l][i][c](s) = value(c, s); });
        };
        auto old = before.make(E, nan_), now = after.make(E, nan_);
        set(after, 0, now, [&](auto c, auto const& s) { return gradient(0, c, s); });
        set(before, 1, old, [&](auto c, auto const& s) { return before.noise(1, c, s); });

        fillElectricFromCoarser(after.levels, 1, after.levels[1].patches, {now.views[0]},
                                now.views[1]);
        copyFromOldLevel(after.levels, before.levels, 1, E, old.views[1], now.views[1]);

        double worst = 0;
        // bilinear in the coarse nodes
        auto const fineNode = [&](Point<dim> const& s) {
            std::array<std::vector<std::pair<int, double>>, dim> stencils;
            for (std::size_t d = 0; d < dim; ++d)
                if (s[d] % 2 == 0)
                    stencils[d] = {{s[d] / 2, 1.}};
                else
                    stencils[d] = {{s[d] >> 1, 0.5}, {(s[d] >> 1) + 1, 0.5}};
            double sum = 0;
            forEachProduct<dim>(stencils,
                                [&](auto const& at, double const w) { sum += w * node(0, at); });
            return sum;
        };
        for (std::size_t i = 0; i < after.levels[1].local.size(); ++i)
            for (std::size_t c = 0; c < 3; ++c)
            {
                Centering<dim> const centering{E, c};
                forEachPoint(centering.samplesOf(after.box(1, i)), [&](auto const& s) {
                    auto const value = now.views[1][i][c](s);
                    if (before.nbrHolders(E, 1, c, s) > 0)
                    {
                        ++kept;
                        worst += value != before.noise(1, c, s);
                        return;
                    }
                    ++refinedOnes;
                    auto expected = fineNode(s);
                    if (c < dim)
                    {
                        auto next = s;
                        ++next[c];
                        expected = (fineNode(next) - expected) / after.cell(1);
                    }
                    worst = std::max(worst, std::abs(value - expected));
                });
            }
        EXPECT_LT(maxOverRanks(worst), 1e-13);
    }
    EXPECT_GT(sumOverRanks(kept), 0);
    EXPECT_GT(sumOverRanks(refinedOnes), 0);
}


// a new level 2 that ends on the border of the old level 1, or goes beyond: E there is the fill of
// level 1, itself filled from level 0 where it is missing, and still a gradient
TYPED_TEST(FKComposite, newLevelGetsEBeyondTheOldCoarserLevel)
{
    static constexpr auto dim = TestFixture::dim;
    auto constexpr E          = Quantity::electric;
    int constexpr cells       = 32;
    auto const coarse         = tiles(cube<dim>(0, cells - 1), 16);
    Box<dim> const middle     = refined(cube<dim>(8, 19));
    for (int const lower : {24, 16, 11, 6}) // in cells of level 1, that starts at 16
    {
        SCOPED_TRACE(lower);
        Layout<dim> const layout{
            "new level 2", cells, {coarse, tiles(middle, 12), {refined(cube<dim>(lower, 31))}}};
        if (lower < 20)
        {
            EXPECT_THROW((Composite<dim>{layout}), std::runtime_error);
        }
        Composite<dim> const composite{layout, Nesting::notYet};

        // phi on level 1: its own inside, the fill of level 0 on its border and beyond
        auto const fill = [&](Point<dim> const& s, auto&& phi) {
            double sum = 0;
            forEachCoarseOf<dim>({Quantity::node, 0}, s,
                                 [&](auto const& at, double const w) { sum += w * phi(at); });
            return sum;
        };
        auto const phi0 = [&](Point<dim> const& s) { return composite.noise(0, 7, s); };
        auto const phi1 = [&](Point<dim> const& s) {
            for (std::size_t d = 0; d < dim; ++d)
                if (s[d] <= middle.lower[d] or s[d] > middle.upper[d])
                    return fill(s, phi0);
            return composite.noise(1, 7, s);
        };
        auto const phi2 = [&](Point<dim> const& s) { return fill(s, phi1); };
        auto const gradient
            = [&](std::size_t const l, std::size_t const c, Point<dim> const& s, auto&& phi) {
                  if (c >= dim)
                      return phi(s);
                  auto next = s;
                  ++next[c];
                  return (phi(next) - phi(s)) / composite.cell(l);
              };

        auto f = composite.make(E, nan_);
        for (std::size_t const l : {0, 1})
            for (std::size_t i = 0; i < composite.levels[l].local.size(); ++i)
                for (std::size_t c = 0; c < 3; ++c)
                    forEachPoint(Centering<dim>{E, c}.samplesOf(composite.box(l, i)),
                                 [&](auto const& s) {
                                     f.views[l][i][c](s) = l == 0 ? gradient(0, c, s, phi0)
                                                                  : gradient(1, c, s, phi1);
                                 });
        fillElectricFromCoarser(composite.levels, 2, composite.levels[2].patches,
                                {f.views[0], f.views[1]}, f.views[2]);

        double worst = 0;
        for (std::size_t i = 0; i < composite.levels[2].local.size(); ++i)
            for (std::size_t c = 0; c < 3; ++c)
                forEachPoint(
                    Centering<dim>{E, c}.samplesOf(composite.box(2, i)), [&](auto const& s) {
                        auto const away = std::abs(f.views[2][i][c](s) - gradient(2, c, s, phi2));
                        worst           = away <= worst ? worst : away; // NaN too
                    });
        EXPECT_LT(maxOverRanks(worst), 1e-13);
    }
}


// on a border that ends inside: the slope of the coarse B between the fine faces of a coarse one,
// their mean unchanged. Elsewhere, the same bits
TYPED_TEST(FKComposite, oldBorderBGetsTheSlopeOfTheCoarseOne)
{
    static constexpr auto dim = TestFixture::dim;
    auto constexpr B          = Quantity::magnetic;
    double rebuilt            = 0;
    this->onEachLayout([&](auto const& composite, auto const&) {
        auto const& levels = composite.levels;
        // B_c linear in the directions along the faces
        auto const linear = [&](std::size_t const l, std::size_t const c, Point<dim> const& s) {
            double sum = 0.3;
            for (std::size_t d = 0; d < dim; ++d)
                if (d != c)
                    sum += (0.1 + 0.07 * d) * composite.position({B, c}, l, s, d);
            return sum;
        };
        for (std::size_t l = 1; l < levels.size(); ++l)
            for (bool const everywhere : {true, false})
            {
                auto f         = composite.make(B, nan_);
                auto const old = [&](std::size_t const c, Point<dim> const& s) {
                    double alternate = 0.2;
                    for (std::size_t d = 0; d < dim; ++d)
                        if (d != c and s[d] % 2 != 0)
                            alternate = -alternate;
                    auto coarse = s;
                    for (std::size_t d = 0; d < dim; ++d)
                        coarse[d] >>= 1;
                    return linear(l - 1, c, coarse) + (dim > 1 ? alternate : 0.);
                };
                for (std::size_t const k : {l - 1, l})
                    for (std::size_t i = 0; i < levels[k].local.size(); ++i)
                        for (std::size_t c = 0; c < 3; ++c)
                            forEachPoint(Centering<dim>{B, c}.samplesOf(composite.box(k, i)),
                                         [&](auto const& s) {
                                             f.views[k][i][c](s)
                                                 = k == l ? old(c, s) : linear(k, c, s);
                                         });

                // none of the borders ends inside if only the level itself is
                Boxes<dim> within;
                for (auto const& patch : levels[l].patches)
                    within.push_back(everywhere ? grown(patch.box, 2) : patch.box);
                auto const corrected
                    = rebuildOldBorderB(levels, l, within, f.views[l - 1], f.views[l]);

                double worst = 0;
                for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                    for (std::size_t c = 0; c < 3; ++c)
                        forEachPoint(
                            Centering<dim>{B, c}.samplesOf(composite.box(l, i)),
                            [&](auto const& s) {
                                Box<dim> const face{s, s};
                                Centering<dim> const centering{B, c};
                                auto const value = f.views[l][i][c](s);
                                bool const onBorder
                                    = c < dim and levels.inside(l, centering, face).empty();
                                bool const inDomain = composite.inDomain(centering, l, s);
                                if (dim == 1 or !everywhere or !onBorder)
                                    worst += value != old(c, s);
                                else if (inDomain)
                                {
                                    ++rebuilt;
                                    worst = std::max(worst, std::abs(value - linear(l, c, s)));
                                }
                            });
                EXPECT_LT(maxOverRanks(worst), 1e-14);
                for (auto const& cells : corrected)
                    EXPECT_TRUE(everywhere or cells.empty());
            }
    });
    EXPECT_EQ(sumOverRanks(rebuilt) > 0, dim > 1);
}


TEST(FKParticleTransfer, refusesMessagesLongerThanMpiCounts)
{
    std::size_t const largest = std::numeric_limits<int>::max();
    EXPECT_EQ(messageSize(largest), std::numeric_limits<int>::max());
    EXPECT_THROW(messageSize(largest + 1), std::runtime_error);
}


// the lists of neighbors against loops over all the patches: the same boxes in the same order
TYPED_TEST(FKComposite, neighborsAreThoseOfALoopOverAllPatches)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const&) {
        auto const& levels = composite.levels;
        auto const loop    = [&](std::size_t const l, Box<dim> const& window, bool const coarse) {
            Boxes<dim> left{window};
            auto const& shifts = levels[l - coarse].shifts;
            for (auto const& patch : levels[l].patches)
                for (auto const& shift : shifts)
                    left = without(left,
                                      core::shift(coarse ? coarsened(patch.box) : patch.box, shift));
            return left;
        };
        auto const ownedByLoop = [&](std::size_t const l, std::size_t const p,
                                     Centering<dim> const& centering, auto const& shifts,
                                     auto&& cells) {
            auto const& patches = levels[l].patches;
            Boxes<dim> mine{centering.samplesOf(cells(patches[p].box))};
            for (std::size_t q = 0; q <= p; ++q)
                for (auto const& shift : shifts)
                {
                    auto const first = std::ranges::find_if(shift, [](auto s) { return s != 0; });
                    if (q == p and (first == shift.end() or *first < 0))
                        continue;
                    mine = without(mine,
                                   core::shift(centering.samplesOf(cells(patches[q].box)), shift));
                }
            return mine;
        };

        std::size_t compared = 0;
        for (std::size_t l = 0; l < levels.size(); ++l)
            for (std::size_t p = 0; p < levels[l].patches.size(); ++p)
            {
                for (int const reach : {-1, 0, 1, 4, 9, 40})
                {
                    auto const window = grown(levels[l].patches[p].box, reach);
                    if (window.upper[0] < window.lower[0])
                        continue;
                    if (l > 0)
                    {
                        EXPECT_EQ(levels.outside(l, window), loop(l, window, false));
                    }
                    if (l + 1 < levels.size())
                    {
                        EXPECT_EQ(levels.notRefined(l, window), loop(l + 1, window, true));
                    }
                    ++compared;
                }
                for (auto const quantity : {Quantity::electric, Quantity::magnetic, Quantity::node})
                    for (std::size_t c = 0; c < nbrComponents(quantity); ++c)
                    {
                        Centering<dim> const centering{quantity, c};
                        auto const same = [](auto const& box) { return box; };
                        EXPECT_EQ(levels.owned(l, p, centering, levels[l].shifts, same),
                                  ownedByLoop(l, p, centering, levels[l].shifts, same));
                        if (l == 0)
                            continue;
                        auto const coarse = [](auto const& box) { return coarsened(box); };
                        EXPECT_EQ(levels.owned(l, p, centering, levels[l - 1].shifts, coarse),
                                  ownedByLoop(l, p, centering, levels[l - 1].shifts, coarse));
                    }
            }
        EXPECT_GT(compared, 0u);
    });
}


TEST(FKCompositeLevels, refusesWhatItCannotDo)
{
    using Levels = CompositeLevels<1>;
    using Patch  = Levels::Patch;
    std::vector<Patch> const coarse{{{{0}, {31}}, 0}};
    EXPECT_THROW((Levels{{coarse, {{{{21}, {40}}, 0}}}, {32}, 0}), std::runtime_error);
    std::vector<Patch> const fine{{{{20}, {43}}, 0}};
    EXPECT_NO_THROW((Levels{{coarse, fine, {{{{48}, {79}}, 0}}}, {32}, 0}));
    EXPECT_THROW((Levels{{coarse, fine, {{{{46}, {79}}, 0}}}, {32}, 0}), std::runtime_error);

    Levels const levels{{coarse, fine}, {32}, mpi::rank()};
    auto const bridge = [&](int const width, int const ghosts) {
        FilterBridge<1>{levels, Quantity::node, {1., 0., 0., 0.}, width, {H}, ghosts};
    };
    EXPECT_NO_THROW(bridge(2, 4));
    EXPECT_THROW(bridge(0, 4), std::runtime_error);
    EXPECT_THROW(bridge(2, 2), std::runtime_error);
    EXPECT_THROW(bridge(25, 4), std::runtime_error); // wider than the domain
}


// The shift of the electrons uses their position half a step back, x - (dt/2) v, on the patch
// owning x: up to half a cell out of it for a particle that crossed one cell of the level, and a
// whole one if it came from the coarser level, whose cells are twice as large. Layers of ghosts
// reached there: 1 by the charge, before the filter adds 3, and 1 or 2 by the displacement, read
// without filter.
TEST(FKShiftGhosts, fourAreEnough)
{
    using Composite_t = Composite<1>;
    Composite_t composite{{"", 32, {{{{0}, {31}}}}}};
    if (composite.levels[0].local.empty())
        return;
    auto const layout = composite.gridLayout(0, 0);
    core::EcsimInterpolator<1, 1> interpolator;

    auto const layersReached = [&](double const cellsCrossed) {
        std::array<int, 2> layers{}; // by the charge, by the displacement
        for (int const side : {-1, 1})
            for (double const inside : {0., 1e-9, 0.3})
            {
                // just inside the patch, moving inwards by cellsCrossed in the step
                double const x = side < 0 ? inside : 32 - inside - 1e-12;
                double const y = x + side * 0.5 * cellsCrossed;
                core::Particle<1> particle;
                particle.weight   = 1.;
                particle.iCell[0] = static_cast<int>(std::floor(y));
                particle.delta[0] = y - std::floor(y);
                interpolator.locate(particle, layout);

                auto charge = composite.make(Quantity::electric, 0.);
                auto& nodes = charge.fields[0][0][2]; // Ez, on the nodes in 1D
                interpolator.depositCharge(nodes, particle, 1.);
                forEachPoint(charge.views[0][0][2].box, [&](auto const& s) {
                    if (charge.views[0][0][2](s) != 0.)
                        layers[0] = std::max({layers[0], -s[0], s[0] - 32});
                });

                for (int ghosts = 4; ghosts >= 0; --ghosts)
                {
                    auto E = composite.make(Quantity::electric, nan_);
                    for (std::size_t c = 0; c < 3; ++c)
                        forEachPoint(Centering<1>{Quantity::electric, c}.samplesOf(
                                         grown(composite.box(0, 0), ghosts)),
                                     [&](auto const& s) { E.views[0][0][c](s) = 1.; });
                    auto const d = interpolator.template gatherE<Composite_t::GridLayout_t>(
                        E.fields[0][0].super());
                    if (!std::isfinite(d[0]))
                    {
                        layers[1] = std::max(layers[1], ghosts + 1);
                        break;
                    }
                }
            }
        return layers;
    };
    EXPECT_EQ(layersReached(1.), (std::array{1, 1}));
    EXPECT_EQ(layersReached(2.), (std::array{1, 2}));
    // and more than the filter leaves for a particle that crosses more, refused by the push
    EXPECT_GT(layersReached(3.)[0], 1);
    EXPECT_EQ(composite.widths.ghosts, 1 + Composite_t::Filter::maxReach);
}


// schedules, messages and values received for one fill of E and one transpose
TEST(FKCompositeCost, ofOneOperatorApplication)
{
    auto const coarse = tiles(cube<2>(0, 63), 16);
    auto const middle = tiles(refined(cube<2>(16, 47)), 16);
    auto const finest = tiles(refined(cube<2>(48, 79)), 16);
    for (std::vector<Boxes<2>> const& boxes :
         std::vector<std::vector<Boxes<2>>>{{coarse}, {coarse, middle}, {coarse, middle, finest}})
    {
        Composite<2> composite{{"", 64, boxes}};
        CompositeFill<2> fill{composite.levels, Quantity::electric};
        auto E = composite.make(Quantity::electric, 0.);
        fill.fill(E.views);
        fill.transpose(E.views);
        double patches = 0;
        for (auto const& level : boxes)
            patches += level.size();
        auto const messages = sumOverRanks(fill.count().messages);
        auto const values   = sumOverRanks(fill.count().values);
        EXPECT_EQ(fill.count().schedules, 2 * boxes.size() + 4 * (boxes.size() - 1));

        FilterBridge<2> bridge{composite.levels, Quantity::electric, filterWeights, 2,
                               core::ConstArray<double, 2>(H)};
        auto read = composite.make(Quantity::electric, 0.);
        bridge.apply(E.views, read.views, [](auto) {});
        bridge.transpose(read.views, [](auto) {});
        EXPECT_EQ(bridge.count().schedules, 2 * (boxes.size() - 1));
        auto const bridgeValues = sumOverRanks(bridge.count().values);
        if (mpi::rank() == 0)
            std::cout << "COST levels " << boxes.size() << " patches " << patches << " schedules "
                      << fill.count().schedules << " messages " << messages << " values " << values
                      << " per patch " << values / patches << ", bridge: schedules "
                      << bridge.count().schedules << " values per patch " << bridgeValues / patches
                      << "\n";
    }
}


// ---- the implicit step of the fields ----

// all the samples of the levels, on every rank: {level, component, sample} -> value. Periodic
// images are one sample. Fails if the patches do not agree to the last bit
template<std::size_t dim>
class Samples
{
public:
    using Key = std::pair<std::pair<std::size_t, std::size_t>, std::array<int, dim>>;

    Samples(Composite<dim> const& composite, Quantity const quantity,
            std::vector<LevelViews<dim>> const& views)
        : nbrCells_{composite.nbrCells}
    {
        std::vector<double> mine;
        forEachArray(composite.levels, quantity, [&](auto l, auto i, auto c) {
            forEachPoint(Centering<dim>{quantity, c}.samplesOf(composite.box(l, i)),
                         [&](auto const& s) {
                             mine.push_back(static_cast<double>(l));
                             mine.push_back(static_cast<double>(c));
                             for (std::size_t d = 0; d < dim; ++d)
                                 mine.push_back(s[d]);
                             mine.push_back(views[l][i][c](s));
                         });
        });
        int size = static_cast<int>(mine.size());
        std::vector<int> sizes(mpi::size()), offsets(mpi::size(), 0);
        MPI_Allgather(&size, 1, MPI_INT, sizes.data(), 1, MPI_INT, MPI_COMM_WORLD);
        for (std::size_t r = 1; r < sizes.size(); ++r)
            offsets[r] = offsets[r - 1] + sizes[r - 1];
        std::vector<double> all(offsets.back() + sizes.back());
        MPI_Allgatherv(mine.data(), size, MPI_DOUBLE, all.data(), sizes.data(), offsets.data(),
                       MPI_DOUBLE, MPI_COMM_WORLD);

        for (std::size_t n = 0; n < all.size(); n += dim + 3)
        {
            Point<dim> s;
            for (std::size_t d = 0; d < dim; ++d)
                s[d] = static_cast<int>(all[n + 2 + d]);
            auto const [it, isNew] = values.emplace(
                key(static_cast<std::size_t>(all[n]), static_cast<std::size_t>(all[n + 1]), s),
                all[n + 2 + dim]);
            shared += !isNew;
            different += it->second != all[n + 2 + dim];
        }
    }

    Key key(std::size_t const l, std::size_t const c, Point<dim> const& s) const
    {
        std::array<int, dim> node;
        for (std::size_t d = 0; d < dim; ++d)
        {
            int const n = nbrCells_ << l;
            node[d]     = (s[d] % n + n) % n;
        }
        return {{l, c}, node};
    }
    double operator()(std::size_t const l, std::size_t const c, Point<dim> const& s) const
    {
        return values.at(key(l, c, s));
    }

    double max() const
    {
        double m = 0;
        for (auto const& [_, value] : values)
            m = std::max(m, std::abs(value));
        return m;
    }

    std::map<Key, double> values;
    std::size_t shared = 0, different = 0;

private:
    int nbrCells_;
};


// the fields of a composite grid, and their step
template<std::size_t dim>
class Vacuum
{
public:
    using Step   = CompositeStep<dim>;
    using Fields = Composite<dim>::Fields;

    static constexpr double c2 = 4.;

    explicit Vacuum(Composite<dim> const& composite_, auto&& volumeOf)
        : composite{composite_}
        , E{make_(Quantity::electric)}
        , B{make_(Quantity::magnetic)}
        , halfE{make_(Quantity::electric)}
        , halfB{make_(Quantity::magnetic)}
        , workE{make_(Quantity::electric)}
        , workJ{make_(Quantity::electric)}
        , step{composite.levels,
               typename Step::Operator{composite.levels,
                                       core::ConstArray<double, dim>(H),
                                       {workE.views, workJ.views},
                                       volumeOf},
               {halfE.views, halfB.views},
               [](std::span<double> values) {
                   MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()),
                                 MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
               }}
    {
    }
    explicit Vacuum(Composite<dim> const& composite_)
        : Vacuum{composite_, magneticVolume<dim>}
    {
    }

    Step::Fields fields() const { return {E.views, B.views}; }

    // values only where the step reads them: a sample it needs and does not fill gives a NaN
    void setNoise(double const uniformB = 0.)
    {
        composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c, auto const& s) {
            E.views[l][i][c](s) = composite.noise(l, c, s);
        });
        setB(uniformB);
    }

    // on the faces that are advanced: all those of a level that no finer one covers
    void setB(double const value)
    {
        forEachArray(composite.levels, Quantity::magnetic, [&](auto l, auto i, auto c) {
            forEachPoint(Centering<dim>{Quantity::magnetic, c}.samplesOf(composite.box(l, i)),
                         [&](auto const& s) {
                             if (magneticVolume(composite.levels, l, c, s, 1.) > 0.)
                                 B.views[l][i][c](s) = value;
                         });
        });
    }

    // light crosses `cells` of the finest cells
    double dt(double const cells) const
    {
        return cells * composite.cell(composite.levels.size() - 1) / std::sqrt(c2);
    }

    auto advance(double const cells, double const tolerance = 1e-13, Plasma const& plasma = {})
    {
        return step(fields(), {dt(cells), c2, tolerance, tolerance}, plasma, gmres);
    }

    // times c^2
    double energy() const
    {
        auto const e = step.energies(fields());
        return sumOverRanks(e[0]) + c2 * sumOverRanks(e[1]);
    }


    Composite<dim> const& composite;
    Fields E, B, halfE, halfB, workE, workJ;
    core::Gmres gmres{200, 2000};
    Step step;

private:
    Fields make_(Quantity const quantity) const { return composite.make(quantity, nan_); }
};


// max of |coarse B - mean of the fine ones| over the faces of refined cells, border included, and
// of |div B| times the cell, over the cells of all levels
template<std::size_t dim>
std::array<double, 2> coarseMeanAndDivB(Composite<dim> const& composite, Samples<dim> const& B)
{
    std::array<double, 2> worst{0., 0.};
    auto const& levels = composite.levels;
    for (std::size_t l = 0; l < levels.size(); ++l)
        for (auto const& patch : levels[l].patches)
            forEachPoint(patch.box, [&](auto const& cell) {
                double div = 0;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    auto next = cell;
                    ++next[d];
                    div += B(l, d, next) - B(l, d, cell);
                }
                worst[1] = std::max(worst[1], std::abs(div));

                if (!levels.notRefined(l, Box<dim>{cell, cell}).empty())
                    return;
                for (std::size_t c = 0; c < 3; ++c)
                {
                    Centering<dim> const centering{Quantity::magnetic, c};
                    forEachPoint(centering.samplesOf(Box<dim>{cell, cell}), [&](auto const& face) {
                        Box<dim> fine;
                        for (std::size_t d = 0; d < dim; ++d)
                        {
                            fine.lower[d] = 2 * face[d];
                            fine.upper[d] = 2 * face[d] + !centering.primal[d];
                        }
                        double mean = 0;
                        forEachPoint(fine, [&](auto const& s) { mean += B(l + 1, c, s); });
                        mean /= static_cast<double>(fine.size());
                        worst[0] = std::max(worst[0], std::abs(B(l, c, face) - mean));
                    });
                }
            });
    return worst;
}


TYPED_TEST(FKComposite, vacuumStepConservesEnergy)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const& name) {
        for (double const cells : {0.5, 2., 4.})
        {
            Vacuum<dim> vacuum{composite};
            vacuum.setNoise();
            vacuum.step.complete(vacuum.fields());
            auto const energy0 = vacuum.energy();
            double drift = 0, mean = 0, divB = 0;
            std::size_t iterations = 0, different = 0;
            int const nbrSteps = dim == 3 ? 4 : 20;
            for (int n = 0; n < nbrSteps; ++n)
            {
                iterations += vacuum.advance(cells).second;
                drift = std::max(drift, std::abs(vacuum.energy() / energy0 - 1.));
                Samples<dim> const E{composite, Quantity::electric, vacuum.E.views},
                    B{composite, Quantity::magnetic, vacuum.B.views};
                auto const errors = coarseMeanAndDivB(composite, B);
                mean              = std::max(mean, errors[0] / B.max());
                divB              = std::max(divB, errors[1] / B.max());
                different += E.different + B.different;
                EXPECT_GT(E.shared, 0u);
                EXPECT_TRUE(std::isfinite(E.max()));
            }
            EXPECT_LT(drift, 1e-12);
            EXPECT_LT(mean, 1e-15);
            EXPECT_LT(divB, 1e-13);
            EXPECT_EQ(different, 0u);
            if (mpi::rank() == 0)
                std::cout << "STEP " << dim << "D " << name << ": c dt / h " << cells << " energy "
                          << drift << " mean " << mean << " divB " << divB << " iterations "
                          << double(iterations) / nbrSteps << "\n";
        }
    });
}


// A uniform B exerts no force, at the corners of the refined region included. With the area of a
// fine face for the normal B on the border, instead of 3/2, it does: this area is not seen by the
// energy, nor by any other test of the step
TYPED_TEST(FKComposite, uniformBStaysAloneOnlyWithTheRightVolumes)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const& name) {
        auto const largestE = [&](auto&& volumeOf) {
            Vacuum<dim> vacuum{composite, volumeOf};
            vacuum.setNoise(1.);
            composite.forEachUnknown(
                Quantity::electric,
                [&](auto l, auto i, auto c, auto const& s) { vacuum.E.views[l][i][c](s) = 0.; });
            vacuum.step.complete(vacuum.fields());
            auto const energy0 = vacuum.energy();
            for (int n = 0; n < 5; ++n)
                vacuum.advance(2.);
            EXPECT_LT(std::abs(vacuum.energy() / energy0 - 1.), 1e-12);
            return Samples<dim>{composite, Quantity::electric, vacuum.E.views}.max();
        };
        EXPECT_LT(largestE(magneticVolume<dim>), 1e-13);
        if (dim == 1 or composite.levels.size() == 1)
            return; // no corner
        auto const wrong = largestE(
            [](auto const& levels, auto l, auto c, auto const& s, double const cellVolume) {
                return magneticVolume(levels, l, c, s, cellVolume) > 0. ? cellVolume : 0.;
            });
        EXPECT_GT(wrong, 1e-2);
        if (mpi::rank() == 0)
            std::cout << dim << "D " << name << ": E from a uniform B = 1, wrong area " << wrong
                      << "\n";
    });
}


// Particles that do not move, each in a cell its level does not refine, but with a velocity: their
// Jhat and mass matrix go through the filter and the fills as those of a plasma. The work of the
// current is what the fields lose
TYPED_TEST(FKComposite, fieldsLoseTheWorkOfAFrozenPlasma)
{
    static constexpr auto dim = TestFixture::dim;
    using Composite_t         = Composite<dim>;
    this->onEachLayout([&](auto& composite, auto const& name) {
        double const beta = 0.3, charge = -1.;
        double energyWithZeros = 0;
        for (double const unread : {0., 1e3})
        {
            typename Composite_t::Filter const filter{"two_pass", 0.05};
            using MassMatrix_t = core::MassMatrix<typename Composite_t::GridLayout_t>;

            std::vector<std::vector<MassMatrix_t>> mass;
            std::vector<std::vector<std::vector<core::Particle<dim>>>> particles;
            for (std::size_t l = 0; l < composite.levels.size(); ++l)
            {
                mass.emplace_back();
                particles.emplace_back();
                for (std::size_t i = 0; i < composite.levels[l].local.size(); ++i)
                {
                    mass[l].emplace_back(composite.gridLayout(l, i));
                    auto& ofPatch = particles[l].emplace_back();
                    std::mt19937_64 gen(100 * l + composite.levels[l].local[i]);
                    std::uniform_real_distribution<double> uniform;
                    std::normal_distribution<double> normal;
                    for (auto const& cells : composite.levels.notRefined(l, composite.box(l, i)))
                        forEachPoint(cells, [&](auto const& cell) {
                            for (int n = 0; n < 3; ++n)
                            {
                                auto& particle  = ofPatch.emplace_back();
                                particle.weight = -1. / 3; // times the charge: positive matrix
                                for (std::size_t d = 0; d < dim; ++d)
                                {
                                    particle.iCell[d] = cell[d];
                                    particle.delta[d] = uniform(gen);
                                }
                                for (auto& v : particle.v)
                                    v = 0.3 * normal(gen);
                            }
                        });
                }
            }

            Vacuum<dim> vacuum{composite};
            vacuum.setNoise(0.5);
            vacuum.step.complete(vacuum.fields());
            // coarse samples too deep under a finer level for any particle are not filled, but a
            // mass matrix multiplies them by 0: they must be finite, whatever their value
            for (auto* fields : {&vacuum.workE, &vacuum.halfE, &vacuum.halfB})
                for (auto& level : fields->views)
                    for (auto& patch : level)
                        for (auto& view : patch)
                            std::fill_n(view.data, view.box.size(), unread);

            auto Jhat      = composite.make(Quantity::electric, 0.);
            auto forArrays = [&](auto&& fn) {
                for (std::size_t l = 0; l < composite.levels.size(); ++l)
                    for (std::size_t i = 0; i < composite.levels[l].local.size(); ++i)
                        fn(l, i, composite.gridLayout(l, i));
            };
            Plasma const plasma{
                [&] {
                    auto FB = composite.filtered(Quantity::magnetic, vacuum.halfB, filter);
                    forArrays([&](auto l, auto i, auto const& layout) {
                        auto& J = vacuum.workJ.fields[l][i].super();
                        for (std::size_t c = 0; c < 3; ++c)
                            std::fill_n(J[c].data(), J[c].size(), 0.);
                        mass[l][i].zero();
                        mass[l][i].accumulate(particles[l][i], layout, FB.fields[l][i].super(), J,
                                              charge, beta);
                        filter.transpose(layout, J);
                        for (std::size_t c = 0; c < 3; ++c)
                            std::copy_n(J[c].data(), J[c].size(), Jhat.views[l][i][c].data);
                    });
                },
                [&] {
                    auto FE = composite.filtered(Quantity::electric, vacuum.workE, filter);
                    forArrays([&](auto l, auto i, auto const& layout) {
                        auto& J = vacuum.workJ.fields[l][i].super();
                        mass[l][i].apply(FE.fields[l][i].super(), J);
                        filter.transpose(layout, J);
                    });
                }};

            double const cells = 2.;
            std::size_t first = 0, second = 0;
            double error = 0, lost = 0;
            for (int n = 0; n < 4; ++n)
            {
                auto const before     = vacuum.energy();
                auto const iterations = vacuum.advance(cells, 1e-13, plasma);
                first += iterations.first;
                second += iterations.second;

                // E' . (Jhat + response of E'), on what each patch holds
                for (std::size_t l = 0; l < composite.levels.size(); ++l)
                    for (std::size_t i = 0; i < composite.levels[l].local.size(); ++i)
                        for (std::size_t c = 0; c < 3; ++c)
                            std::copy_n(vacuum.halfE.views[l][i][c].data,
                                        vacuum.halfE.views[l][i][c].box.size(),
                                        vacuum.workE.views[l][i][c].data);
                plasma.response();
                double work = 0;
                forEachArray(composite.levels, Quantity::electric, [&](auto l, auto i, auto c) {
                    forEachPoint(vacuum.workJ.views[l][i][c].box, [&](auto const& s) {
                        auto const J = vacuum.workJ.views[l][i][c](s) + Jhat.views[l][i][c](s);
                        if (J != 0.) // elsewhere E may have no value
                            work += J * vacuum.halfE.views[l][i][c](s) / (1 << (dim * l));
                    });
                });
                work           = vacuum.c2 * vacuum.dt(cells) * sumOverRanks(work);
                auto const now = vacuum.energy();
                error          = std::max(error, std::abs(now - before + work) / before);
                lost += std::abs(work) / before;
            }
            EXPECT_LT(error, 1e-12);
            EXPECT_GT(lost, 1e-4);
            auto const energy = vacuum.energy();
            if (unread == 0.)
                energyWithZeros = energy;
            else if (mpi::size() == 1)
            {
                EXPECT_EQ(energy, energyWithZeros);
            }
            if (mpi::rank() == 0)
                std::cout << "PLASMA " << dim << "D " << name << ": energy balance " << error
                          << ", lost " << lost << ", iterations " << first / 4. << " "
                          << second / 4. << "\n";
        }
    });
}


// ---- particles over several levels ----

// one population on the patches of this rank
template<std::size_t dim>
struct Plasmas
{
    using Particles = core::ParticleArray<dim>;

    explicit Plasmas(Composite<dim> const& composite)
        : arrays(composite.levels.size())
        , pointers(composite.levels.size())
    {
        for (std::size_t l = 0; l < composite.levels.size(); ++l)
        {
            arrays[l].reserve(composite.levels[l].local.size());
            for (std::size_t i = 0; i < composite.levels[l].local.size(); ++i)
                pointers[l].push_back(&arrays[l].emplace_back(grown(composite.box(l, i), 2)));
        }
    }

    // fn(level, local patch, array)
    void forEach(auto&& fn)
    {
        for (std::size_t l = 0; l < arrays.size(); ++l)
            for (std::size_t i = 0; i < arrays[l].size(); ++i)
                fn(l, i, arrays[l][i]);
    }

    std::vector<std::vector<Particles>> arrays;
    std::vector<std::vector<Particles*>> pointers;
};


template<std::size_t dim>
struct Orbit
{
    std::array<double, dim> x; // in cells of level 0
    std::array<double, 3> v;
};

template<typename VecField>
struct ElectromagRef
{
    VecField const &E, &B;
};


// Uniform E and B, given on the unknowns only and filled: a particle follows the orbit of the
// scheme without a grid, whatever the borders it crosses, and keeps its charge to the last bit
TYPED_TEST(FKComposite, particlesCrossBordersOnTheExactOrbit)
{
    static constexpr auto dim = TestFixture::dim;
    using Composite_t         = Composite<dim>;
    this->onEachLayout([&](auto& composite, auto const& name) {
        auto const& levels = composite.levels;
        typename Composite_t::Filter const filter{"two_pass", 0.05};
        std::array<double, 3> const E0{5e-5, -1e-4, 7e-5}, B0{0.06, 0.05, 0.03};
        double const dt = 0.5, charge = -1., mass = 1.;

        auto E = composite.make(Quantity::electric, 0.), B = composite.make(Quantity::magnetic, 0.);
        composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c, auto const& s) {
            E.views[l][i][c](s) = E0[c];
        });
        forEachArray(levels, Quantity::magnetic, [&](auto l, auto i, auto c) {
            forEachPoint(Centering<dim>{Quantity::magnetic, c}.samplesOf(composite.box(l, i)),
                         [&](auto const& s) {
                             if (magneticVolume(levels, l, c, s, 1.) > 0.)
                                 B.views[l][i][c](s) = B0[c];
                         });
        });
        FillWidths const widths{.strip = FilterBridge<dim>::strip(2)};
        CompositeFill<dim>{levels, Quantity::electric, widths}.fill(E.views);
        CompositeFill<dim>{levels, Quantity::magnetic, widths}.fill(B.views);

        for (auto const& [cellsPerStep, isBridged] :
             {std::pair{0.1, false}, std::pair{0.9, false}, std::pair{0.9, true}})
        {
            auto FE                = isBridged ? composite.bridged(Quantity::electric, E, filter, 2)
                                               : composite.filtered(Quantity::electric, E, filter);
            auto FB                = isBridged ? composite.bridged(Quantity::magnetic, B, filter, 2)
                                               : composite.filtered(Quantity::magnetic, B, filter);
            int const nbrParticles = dim == 3 ? 400 : 600, nbrSteps = 100;
            auto const finest = composite.cell(levels.size() - 1);
            std::vector<Orbit<dim>> references;
            Plasmas<dim> plasma{composite};
            std::mt19937_64 gen(17); // the same on all ranks
            std::uniform_real_distribution<double> uniform;
            std::normal_distribution<double> normal;
            for (int id = 0; id < nbrParticles; ++id)
            {
                core::Particle<dim> particle;
                particle.weight = 1. + id / 1024.; // names it
                auto& r         = references.emplace_back();
                // of the length asked in the grid directions
                double length = 0;
                for (std::size_t d = 0; d < 3; ++d)
                {
                    r.v[d] = normal(gen);
                    length += r.v[d] * r.v[d];
                }
                for (auto& v : r.v)
                    v *= cellsPerStep * finest / dt / std::sqrt(length);
                particle.v = r.v;

                // anywhere, or a few steps before a corner of a patch of the finest level
                auto const& patches  = levels[levels.size() - 1].patches;
                auto const& box      = patches[id % patches.size()].box;
                double const steps   = 8 * uniform(gen);
                double const n       = composite.nbrCells;
                bool const toACorner = id % 2;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    auto const side   = uniform(gen) < 0.5 ? box.lower[d] : box.upper[d] + 1;
                    auto const corner = side * finest / H;
                    auto const x = toACorner ? corner - steps * r.v[d] * dt / H : uniform(gen) * n;
                    r.x[d]       = x - n * std::floor(x / n);
                    particle.iCell[d] = static_cast<int>(r.x[d]);
                    particle.delta[d] = r.x[d] - particle.iCell[d];
                }
                for (std::size_t i = 0; i < levels[0].local.size(); ++i)
                    if (core::isIn(Point<dim>{particle.iCell}, composite.box(0, i)))
                        plasma.arrays[0][i].push_back(particle);
            }

            // as at t = 0: loaded on level 0, then one level at a time
            ParticleTransfer<dim> transfer{levels};
            for (std::size_t l = 1; l < levels.size(); ++l)
                transfer(plasma.pointers);

            // of the way from level 0 to the finest one and back: 1, 2, 3 at each end reached
            std::vector<int> levelOf(nbrParticles, -1), ends(nbrParticles, 0);
            double worstX = 0, worstV = 0, wrong = 0, changes = 0, diagonal = 0;
            for (int step = 0; step <= nbrSteps; ++step)
            {
                std::vector<int> seen(nbrParticles, 0), newLevel(nbrParticles, 0);
                std::vector<int> directions(nbrParticles, 0);
                plasma.forEach([&](auto const l, auto const i, auto const& particles) {
                    for (auto const& p : particles)
                    {
                        // the charge, in cells of level 0, to the last bit
                        double const w = p.weight / (1 << (dim * l));
                        int const id   = static_cast<int>((w - 1.) * 1024.);
                        wrong += w != 1. + id / 1024. or id < 0 or id >= nbrParticles;
                        Point<dim> const cell{p.iCell};
                        wrong += !core::isIn(cell, composite.box(l, i))
                                 or levels.notRefined(l, {cell, cell}).empty();
                        ++seen[id];
                        newLevel[id]  = static_cast<int>(l);
                        auto const& r = references[id];
                        for (std::size_t d = 0; d < dim; ++d)
                        {
                            double const x    = (p.iCell[d] + p.delta[d]) / (1 << l);
                            double const away = x - r.x[d], n = composite.nbrCells;
                            worstX = std::max(worstX, std::abs(away - n * std::round(away / n)));
                            // coarse cells left in this step
                            double const before = r.x[d] - r.v[d] * dt / H;
                            directions[id] += std::floor(before) != std::floor(r.x[d]);
                        }
                        for (std::size_t d = 0; d < 3; ++d)
                            worstV = std::max(worstV, std::abs(p.v[d] - r.v[d]) * dt / finest);
                    }
                });
                for (auto* all : {&seen, &newLevel, &directions})
                    MPI_Allreduce(MPI_IN_PLACE, all->data(), nbrParticles, MPI_INT, MPI_SUM,
                                  MPI_COMM_WORLD);
                for (int id = 0; id < nbrParticles; ++id)
                {
                    wrong += seen[id] != 1;
                    if (step > 0 and newLevel[id] != levelOf[id])
                    {
                        ++changes;
                        diagonal += directions[id] > 1;
                    }
                    int const next = ends[id] == 1 ? static_cast<int>(levels.size()) - 1 : 0;
                    ends[id] += ends[id] < 3 and newLevel[id] == next;
                }
                levelOf = newLevel;

                plasma.forEach([&](auto const l, auto const i, auto& particles) {
                    ElectromagRef const em{FE.fields[l][i].super(), FB.fields[l][i].super()};
                    auto const layout = composite.gridLayout(l, i);
                    core::Interpolator<dim, 1> interpolator;
                    core::HalfStepLeapfrog<dim>{layout.meshSize(), dt, 1.}(
                        particles, em, charge, mass, interpolator, layout);
                });
                transfer(plasma.pointers);

                double const beta = 0.5 * charge * dt / mass;
                auto const alpha  = core::ecsimRotation(B0, beta);
                for (auto& r : references)
                {
                    std::array<double, 3> mean{};
                    for (std::size_t a = 0; a < 3; ++a)
                        for (std::size_t b = 0; b < 3; ++b)
                            mean[a] += alpha[a][b] * (r.v[b] + beta * E0[b]);
                    for (std::size_t d = 0; d < 3; ++d)
                        r.v[d] = 2. * mean[d] - r.v[d];
                    for (std::size_t d = 0; d < dim; ++d)
                        r.x[d] += dt * r.v[d] / H;
                }
            }
            EXPECT_EQ(sumOverRanks(wrong), 0);
            EXPECT_LT(maxOverRanks(worstX), 1e-12);
            EXPECT_LT(maxOverRanks(worstV), 1e-12);
            if (levels.size() > 1)
            {
                EXPECT_GT(changes, 0);
                if (dim > 1)
                {
                    EXPECT_GT(diagonal, 0);
                }
            }
            auto const through = std::ranges::count(ends, 3);
            if (levels.size() == 3 and cellsPerStep > 0.5)
            {
                EXPECT_GT(through, 0);
            }
            worstX = maxOverRanks(worstX);
            worstV = maxOverRanks(worstV);
            if (mpi::rank() == 0)
                std::cout << "ORBIT " << dim << "D " << name << ", " << cellsPerStep
                          << " cell per step: x " << worstX << " v " << worstV << ", " << changes
                          << " changes of level, " << diagonal << " over an edge or a corner, "
                          << through << " particles to the finest level and back\n";
        }
    });
}


// what the shift works on, for a composite grid
template<std::size_t dim>
struct GaussArrays
{
    using Gauss = CompositeGauss<dim>;

    explicit GaussArrays(Composite<dim> const& composite)
        : charge{composite.makeNodes(0.)}
        , electronCharge{composite.makeNodes(0.)}
        , psi{composite.makeNodes(0.)}
        , displacement{composite.make(Quantity::electric, 0.)}
        , gauss{composite.levels,
                core::ConstArray<double, dim>(H),
                {charge.views, electronCharge.views, psi.views, displacement.views},
                [](std::span<double> values) {
                    MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()),
                                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                },
                maxOverRanks}
    {
    }

    Composite<dim>::Nodes charge, electronCharge, psi;
    Composite<dim>::Fields displacement;
    Gauss gauss;
};

// what the particles, at given places of each cell that is not refined, give to the nodes of their
// patch. place(level, cell) -> position in the cell, charge
template<std::size_t dim>
void depositOnNodes(Composite<dim> const& composite, std::vector<LevelViews<dim>> const& nodes,
                    auto&& place)
{
    setAll(nodes, 0.);
    for (std::size_t l = 0; l < composite.levels.size(); ++l)
        for (std::size_t i = 0; i < composite.levels[l].local.size(); ++i)
            for (auto const& cells : composite.levels.notRefined(l, composite.box(l, i)))
                forEachPoint(cells, [&](auto const& cell) {
                    auto const [delta, charge] = place(l, cell);
                    forEachPoint(cube<dim>(0, 1), [&](auto const& corner) {
                        double w = charge;
                        for (std::size_t d = 0; d < dim; ++d)
                            w *= corner[d] ? delta[d] : 1. - delta[d];
                        nodes[l][i][0](cell + corner) += w;
                    });
                });
}


// one particle in the middle of each cell: the density is 1 on all the nodes, borders and refined
// coarse nodes included, for the charge of the shift and for the diagnostics
TYPED_TEST(FKComposite, uniformPlasmaHasAUniformDensity)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const&) {
        auto const middle
            = [](auto, auto const&) { return std::pair{core::ConstArray<double, dim>(0.5), 1.}; };
        GaussArrays<dim> arrays{composite};
        auto const E = composite.make(Quantity::electric, 0.);
        std::vector<double> r;
        depositOnNodes(composite, arrays.charge.views, middle);
        arrays.gauss.residual(E.views, 1., r);
        double worst = 0;
        for (auto const value : r)
            worst = std::max(worst, std::abs(value + 1.));
        EXPECT_LT(maxOverRanks(worst), 1e-13);

        // without the transposed fill the nodes on a border only have what one level gives
        depositOnNodes(composite, arrays.charge.views, middle);
        worst           = 0;
        auto const& all = arrays.charge.views;
        composite.forEachUnknown(Quantity::node, [&](auto l, auto i, auto c, auto const& s) {
            if (composite.nbrHolders(Quantity::node, l, c, s) == 1)
                worst = std::max(worst, std::abs(all[l][i][c](s) - 1.));
        });
        if (composite.levels.size() > 1)
        {
            EXPECT_GT(maxOverRanks(worst), 0.2);
        }

        auto density = composite.makeNodes(0.);
        depositOnNodes(composite, density.views, middle);
        CompositeMoments<dim>{composite.levels, 1}(density.views);
        worst = 0;
        forEachView(density.views, [&](auto, auto const& view) {
            for (std::size_t n = 0; n < view.box.size(); ++n)
                worst = std::max(worst, std::abs(view.data[n] - 1.));
        });
        EXPECT_LT(maxOverRanks(worst), 1e-13);
    });
}


// with enough iterations, the field of psi added to E leaves the mean charge alone
TYPED_TEST(FKComposite, gaussSolveRemovesTheResidual)
{
    static constexpr auto dim = TestFixture::dim;
    this->onEachLayout([&](auto& composite, auto const& name) {
        double const c2 = 4.;
        // the position of the only electron of each cell, on ions that are uniform
        auto const electron = [&](auto l, auto const& cell) {
            std::array<double, dim> delta;
            for (std::size_t d = 0; d < dim; ++d)
                delta[d] = 0.5 + composite.noise(l, d + 5, cell); // not those of E
            return std::pair{delta, -1.};
        };
        GaussArrays<dim> arrays{composite};
        auto E = composite.make(Quantity::electric, 0.);
        composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c, auto const& s) {
            E.views[l][i][c](s) = composite.noise(l, c, s);
        });

        std::vector<double> before, after;
        depositOnNodes(composite, arrays.charge.views, electron);
        arrays.gauss.residual(E.views, c2, before);
        depositOnNodes(composite, arrays.charge.views, electron);
        depositOnNodes(composite, arrays.electronCharge.views, electron);
        auto const iterations = arrays.gauss(E.views, c2, 1000);

        composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c, auto const& s) {
            if (c >= dim)
                return;
            auto next = s;
            ++next[c];
            auto const& psi = arrays.psi.views[l][i][0];
            E.views[l][i][c](s) += c2 * (psi(next) - psi(s)) / composite.cell(l);
        });
        depositOnNodes(composite, arrays.charge.views, electron);
        arrays.gauss.residual(E.views, c2, after);

        auto const spread = [](auto const& values) {
            auto const max = maxOverRanks(values.empty() ? -1e300 : std::ranges::max(values));
            auto const min = -maxOverRanks(values.empty() ? -1e300 : -std::ranges::min(values));
            return max - min;
        };
        EXPECT_GT(spread(before), 0.1);
        EXPECT_LT(spread(after) / spread(before), 1e-11);

        // the displacement is that field over the density of electrons, everywhere finite
        double notFinite = 0;
        forEachView(arrays.displacement.views, [&](auto, auto const& view) {
            for (std::size_t n = 0; n < view.box.size(); ++n)
                notFinite += !std::isfinite(view.data[n]);
        });
        EXPECT_EQ(sumOverRanks(notFinite), 0);
        if (mpi::rank() == 0)
            std::cout << "GAUSS " << dim << "D " << name << ": " << iterations << " iterations\n";
    });
}


// a residual with a value of its own on each node: its rms over the domain, and over the faces and
// corners of each border
TEST(FKCompositeGauss, residualOnTheBorders)
{
    struct Expected
    {
        std::string layout;
        std::vector<double> nodes; // for each border: all, at corners
    };
    std::vector<Expected> const expected{{"one box", {48, 4}},
                                         {"L", {60, 6}},
                                         {"boxes touching at a corner", {71, 6}},
                                         {"three levels, thin middle", {64, 4, 96, 4}},
                                         {"three levels, finest in a corner", {64, 4, 48, 4}},
                                         {"three levels, thin L", {80, 6, 128, 6}}};
    std::size_t found = 0;
    for (auto const& layout : layouts<2>())
        for (auto const& [name, nodes] : expected)
        {
            if (name != layout.name)
                continue;
            ++found;
            SCOPED_TRACE(name);
            Composite<2> composite{layout};
            GaussArrays<2> arrays{composite};
            auto E = composite.make(Quantity::electric, 0.);
            composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c, auto s) {
                E.views[l][i][c](s) = composite.noise(l, c, s);
            });
            setAll(arrays.charge.views, 0.);
            std::vector<double> residual;
            arrays.gauss.residual(E.views, 1., residual);

            // copies of a node share it, so that it counts once
            std::vector<double> sums(2 * (1 + nodes.size()), 0.);
            std::size_t n = 0;
            composite.forEachUnknown(Quantity::node, [&](auto l, auto, auto c, auto const& s) {
                auto const share = 1. / composite.nbrHolders(Quantity::node, l, c, s);
                auto const r2    = share * residual[n] * residual[n];
                ++n;
                int refinedCells = 0;
                for (int const x : {-1, 0})
                    for (int const y : {-1, 0})
                    {
                        Point<2> const cell{s[0] + x, s[1] + y};
                        refinedCells += composite.levels.notRefined(l, {cell, cell}).empty();
                    }
                auto const add = [&](std::size_t const place) {
                    sums[2 * place] += r2;
                    sums[2 * place + 1] += share;
                };
                add(0);
                if (refinedCells > 0)
                    add(1 + 2 * l);
                if (refinedCells == 1 or refinedCells == 3)
                    add(2 + 2 * l);
            });
            ASSERT_EQ(n, residual.size());

            setAll(arrays.charge.views, 0.);
            auto const places = arrays.gauss.squaredResiduals(E.views, 1.);
            ASSERT_EQ(places.size(), 1 + nodes.size());
            for (std::size_t place = 0; place < places.size(); ++place)
            {
                auto const sum = sumOverRanks(places[place].sum);
                EXPECT_NEAR(sum / sumOverRanks(sums[2 * place]), 1., 1e-12);
                EXPECT_NEAR(sumOverRanks(places[place].nodes), sumOverRanks(sums[2 * place + 1]),
                            1e-9);
                if (place > 0)
                {
                    EXPECT_NEAR(sumOverRanks(places[place].nodes), nodes[place - 1], 1e-9);
                }
            }
        }
    EXPECT_EQ(found, expected.size());
}


// about as many iterations as a uniform grid with the finest cells, for a field with all the waves
// of the grid. A smooth field needs fewer on a uniform grid, not here: its border makes short waves
TEST(FKCompositeCost, iterationsOfAUniformFineGrid)
{
    auto const coarse  = tiles(cube<2>(0, 31), 8);
    auto const middle  = tiles(refined(cube<2>(8, 23)), 16);
    auto const finest  = tiles(refined(refined(cube<2>(12, 19))), 16);
    auto const uniform = [](int const nbrCells) {
        return std::vector<Boxes<2>>{tiles(cube<2>(0, nbrCells - 1), 16)};
    };

    auto const mean = [&](std::vector<Boxes<2>> const& boxes, int const nbrCells,
                          double const cells, bool const isPulse, std::size_t const restart) {
        Composite<2> composite{{"", nbrCells, boxes}};
        Vacuum<2> vacuum{composite};
        vacuum.gmres = core::Gmres{restart, 2000};
        vacuum.setNoise();
        if (isPulse)
            composite.forEachUnknown(Quantity::electric, [&](auto l, auto i, auto c,
                                                             auto const& s) {
                double r2 = 0;
                for (std::size_t d = 0; d < 2; ++d)
                    r2 += std::pow(
                        composite.position({Quantity::electric, c}, l, s, d) / nbrCells - 0.4, 2);
                vacuum.E.views[l][i][c](s) = std::exp(-r2 * 200);
            });
        vacuum.step.complete(vacuum.fields());
        double iterations = 0;
        for (int n = 0; n < 5; ++n)
            iterations += vacuum.advance(cells).second / 5.;
        return iterations;
    };
    for (double const cells : {0.5, 2., 4.})
        for (std::size_t const restart : {60, 200})
        {
            std::array<double, 2> noise{}; // on the uniform grids
            for (bool const isPulse : {false, true})
            {
                auto const of = [&](std::vector<Boxes<2>> const& boxes, int const nbrCells) {
                    return mean(boxes, nbrCells, cells, isPulse, restart);
                };
                std::array const one{of(uniform(64), 64), of(uniform(128), 128)};
                std::array const composite{of({coarse, middle}, 32),
                                           of({coarse, middle, finest}, 32)};
                if (!isPulse)
                    noise = one;
                for (std::size_t n = 0; n < 2; ++n)
                {
                    EXPECT_LT(composite[n], noise[n] + 4);
                    if (mpi::rank() == 0)
                        std::cout << "ITERATIONS restart " << restart
                                  << (isPulse ? " pulse" : " noise") << " c dt / h " << cells
                                  << ": uniform " << one[n] << ", " << n + 2 << " levels "
                                  << composite[n] << "\n";
                }
            }
        }
}


// text files as below: the unknowns before, and all the samples after 10 steps
TEST(FKCompositeDump, writesTheSteps)
{
    if (dumpDirectory.empty())
        GTEST_SKIP() << "no --dump";
    for (auto const& layout : layouts<2>())
        for (double const cells : {0.5, 2., 4.})
        {
            Composite<2> composite{layout};
            Vacuum<2> vacuum{composite};
            vacuum.setNoise();
            auto const write = [&](std::string const& when) {
                Samples<2> const E{composite, Quantity::electric, vacuum.E.views},
                    B{composite, Quantity::magnetic, vacuum.B.views};
                if (mpi::rank() != 0)
                    return;
                auto name = layout.name;
                std::ranges::replace(name, ' ', '_');
                std::ofstream file{dumpDirectory + "/step." + name + "."
                                   + std::to_string(static_cast<int>(10 * cells)) + "." + when + "."
                                   + std::to_string(mpi::size())};
                file.precision(17);
                for (auto const& [quantity, samples] :
                     {std::pair{Quantity::electric, &E}, std::pair{Quantity::magnetic, &B}})
                    for (auto const& [key, value] : samples->values)
                    {
                        auto const& [l, c] = key.first;
                        Centering<2> const centering{quantity, c};
                        file << (quantity == Quantity::magnetic) << " "
                             << 2 * key.second[0] + !centering.primal[0] << " "
                             << 2 * key.second[1] + !centering.primal[1] << " " << c << " " << l
                             << " " << value << "\n";
                    }
            };
            vacuum.step.complete(vacuum.fields());
            write("before");
            for (int n = 0; n < 10; ++n)
                vacuum.advance(cells);
            write("after");
        }
}


// text files: "<i> <j> <component> <level> <value>", i and j in half cells of the level
TEST(FKCompositeDump, writesTheFills)
{
    if (dumpDirectory.empty())
        GTEST_SKIP() << "no --dump";
    for (auto const& layout : layouts<2>())
    {
        if (layout.levels.size() != 2 or layout.name == "across the domain")
            continue;
        Composite<2> composite{layout};
        auto const open = [&](std::string const& what) {
            auto name = layout.name;
            std::ranges::replace(name, ' ', '_');
            std::ofstream file{dumpDirectory + "/" + name + "." + what + "."
                               + std::to_string(mpi::rank())};
            file.precision(17);
            return file;
        };
        auto const write = [](auto& file, auto quantity, auto l, auto c, auto const& s, double v) {
            Centering<2> const centering{quantity, c};
            file << 2 * s[0] + !centering.primal[0] << " " << 2 * s[1] + !centering.primal[1] << " "
                 << c << " " << l << " " << v << "\n";
        };

        for (auto const quantity : {Quantity::electric, Quantity::magnetic})
        {
            std::string const q = quantity == Quantity::electric ? "E" : "B";
            auto unknowns = open(q + "_unknowns"), filled = open(q + "_filled");
            auto f = composite.make(quantity, nan_);
            composite.forEachUnknown(quantity, [&](auto l, auto i, auto c, auto const& s) {
                f.views[l][i][c](s) = composite.noise(l, c, s);
                write(unknowns, quantity, l, c, s, f.views[l][i][c](s));
            });
            CompositeFill<2> fill{composite.levels, quantity};
            fill.fill(f.views);
            composite.forEachRead(quantity, 4, [&](auto l, auto i, auto c, auto const& s) {
                write(filled, quantity, l, c, s, f.views[l][i][c](s));
            });
        }

        // the other code has one array per level: each sample is given by one patch only
        CompositeFill<2> fill{composite.levels, Quantity::electric};
        auto const& levels     = composite.levels;
        auto constexpr E       = Quantity::electric;
        auto const depositOnce = [&](auto& file, int const reach) {
            auto J = composite.make(Quantity::electric, 0.);
            for (std::size_t l = 0; l < levels.size(); ++l)
                for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        auto const p = levels[l].local[i];
                        auto mine    = composite.readBy(E, l, p, c, reach);
                        for (std::size_t q = 0; q <= p; ++q)
                            for (auto const& shift : levels[l].shifts)
                                if (q < p or shift[0] > 0 or (shift[0] == 0 and shift[1] > 0))
                                    for (auto const& other : composite.readBy(E, l, q, c, reach))
                                        mine = without(mine, core::shift(other, shift));
                        for (auto const& samples : mine)
                            forEachPoint(samples, [&](auto const& s) {
                                J.views[l][i][c](s) = composite.noise(l, c, s);
                                write(file, E, l, c, s, J.views[l][i][c](s));
                            });
                    }
            return J;
        };
        auto deposit = open("J_deposited"), summed = open("J_summed");
        auto J = depositOnce(deposit, 4);
        fill.transpose(J.views);
        composite.forEachUnknown(E, [&](auto l, auto i, auto c, auto const& s) {
            write(summed, E, l, c, s, J.views[l][i][c](s));
        });

        // what particles read and give through the bridge
        int const width = 2;
        FillWidths const widths{.strip = FilterBridge<2>::strip(width)};
        Composite<2>::Filter const filter{"two_pass", 0.05};
        for (auto const quantity : {Quantity::electric, Quantity::magnetic})
        {
            auto f = composite.make(quantity, nan_);
            composite.forEachUnknown(quantity, [&](auto l, auto i, auto c, auto const& s) {
                f.views[l][i][c](s) = composite.noise(l, c, s);
            });
            CompositeFill<2>{levels, quantity, widths}.fill(f.views);
            auto const read = composite.bridged(quantity, f, filter, width);
            auto file       = open(quantity == E ? "E_read" : "B_read");
            composite.forEachRead(quantity, 1, [&](auto l, auto i, auto c, auto const& s) {
                write(file, quantity, l, c, s, read.views[l][i][c](s));
            });
        }
        auto given = open("J_given"), back = open("J_back");
        auto density = depositOnce(given, 1);
        FilterBridge<2>{levels, E, filter.weights(), width, core::ConstArray<double, 2>(H)}
            .transpose(density.views, [&](std::size_t const l) {
                for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                    filter.transpose(composite.gridLayout(l, i), density.fields[l][i].super());
            });
        timesCellVolumes(density.views, 1.);
        CompositeFill<2>{levels, E, widths}.transpose(density.views);
        composite.forEachUnknown(E, [&](auto l, auto i, auto c, auto const& s) {
            write(back, E, l, c, s, density.views[l][i][c](s));
        });
    }
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    for (int i = 1; i < argc; ++i)
        if (std::string const arg{argv[i]}; arg.starts_with("--dump="))
            dumpDirectory = arg.substr(7);
    MPI_Init(&argc, &argv);
    auto const result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
