// Cell deposit (CellDeposit, sorted domain arrays) against the per-particle
// deposit (Interpolator::depositOn): same particles, density and flux equal up
// to the summation order. The predictor (BorisPusher::pushEachDepositCell) against
// push + deposit of a copy of each particle.

#include "core/data/particles/particle_array.hpp"
#include "core/numerics/interpolator/cell_deposit.hpp"
#include "core/numerics/boundary_condition/boundary_condition.hpp"
#include "core/numerics/interpolator/interpolator.hpp"
#include "core/numerics/pusher/boris.hpp"
#include "core/utilities/point/point.hpp"
#include "core/utilities/range/range.hpp"
#include "phare_core.hpp"
#include "simulator/simulator_def.hpp"

#include "tests/core/data/electromag/test_electromag_fixtures.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

namespace PHARE::core
{
// the AMR to local index shift of a patch whose first domain cell is local
// index `ghosts`
template<std::size_t dim>
struct ShiftLayout
{
    static constexpr int ghosts = 5;
    Point<int, dim> AMRToLocal(Point<int, dim> amr) const
    {
        for (std::size_t d = 0; d < dim; ++d)
            amr[d] += ghosts;
        return amr;
    }
};

template<std::size_t dim>
struct Moments
{
    std::array<std::size_t, dim> shape;
    std::vector<double> n, x, y, z;

    explicit Moments(std::size_t const nodes)
    {
        shape.fill(nodes);
        std::size_t size = 1;
        for (auto s : shape)
            size *= s;
        n.assign(size, 0.);
        x.assign(size, 0.);
        y.assign(size, 0.);
        z.assign(size, 0.);
    }

    struct Targets
    {
        double *density, *xFlux, *yFlux, *zFlux;
        std::array<std::size_t, dim> shape;
    };
    Targets targets() { return {n.data(), x.data(), y.data(), z.data(), shape}; }
};

// max |a - b| / max |b| over one moment
inline double relDiff(std::vector<double> const& a, std::vector<double> const& b)
{
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        num = std::max(num, std::abs(a[i] - b[i]));
        den = std::max(den, std::abs(b[i]));
    }
    return den > 0 ? num / den : num;
}

enum class ArrayLayout { unsorted, rows, bags };

template<std::size_t dim, std::size_t interp>
void cellDepositMatchesPerParticle(ArrayLayout const layout)
{
#if PHARE_HYB_XSIMD
    constexpr int cells = 6;
    constexpr int ppc   = 21; // not a multiple of the lane count: partial blocks in every row
    std::mt19937_64 gen(1234 + 10 * dim + interp);
    std::uniform_real_distribution<double> unit(0., 1.);
    std::uniform_int_distribution<int> cell(0, cells - 1);

    Box<int, dim> box;
    for (std::size_t d = 0; d < dim; ++d)
    {
        box.lower[d] = 0;
        box.upper[d] = cells - 1;
    }
    ParticleArray<dim> particles(box);
    for (int i = 0; i < ppc * static_cast<int>(box.size()); ++i)
    {
        Particle<dim> p;
        p.weight = .5 + unit(gen);
        for (std::size_t d = 0; d < dim; ++d)
        {
            p.iCell[d] = cell(gen);
            p.delta[d] = unit(gen);
        }
        for (auto& v : p.v)
            v = 2. * unit(gen) - 1.;
        particles.push_back(p);
    }

    typename ParticleArray<dim>::SortScratch scratch;
    auto const keyOf = [&](auto const& p) { return particles.key(p.iCell); };
    if (layout == ArrayLayout::rows)
        particles.layoutRows(keyOf, scratch);
    else if (layout == ArrayLayout::bags)
    {
        std::vector<std::pair<std::size_t, int>> noCrossers;
        particles.sortBags(keyOf, 0, noCrossers, scratch);
        ASSERT_TRUE(particles.bagged());
    }

    std::size_t const nodes = cells + 2 * ShiftLayout<dim>::ghosts + 1;
    Moments<dim> reference(nodes), cellDeposited(nodes);

    ShiftLayout<dim> const shift;
    Interpolator<dim, interp> interpolator;
    auto const refTargets = reference.targets();
    particles.forEachLiveRun([&](std::size_t const first, std::size_t const last) {
        for (auto i = first; i < last; ++i)
            interpolator.depositOn(particles.raw(i), refTargets, shift);
    });

    std::array<int, dim> a2l;
    a2l.fill(ShiftLayout<dim>::ghosts);
    CellDeposit<dim, interp> cellDeposit;
    cellDeposit.depositArray(particles, cellDeposited.targets(), a2l);

    // the b-spline weights of a particle sum to 1: the density sums to the total weight
    double totalWeight = 0, totalDensity = 0;
    particles.forEachLiveRun([&](std::size_t const first, std::size_t const last) {
        for (auto i = first; i < last; ++i)
            totalWeight += particles.raw(i).weight;
    });
    for (auto const n : reference.n)
        totalDensity += n;
    EXPECT_NEAR(totalDensity, totalWeight, 1e-12 * totalWeight);

    double const tol = 1e-14;
    EXPECT_LE(relDiff(cellDeposited.n, reference.n), tol);
    EXPECT_LE(relDiff(cellDeposited.x, reference.x), tol);
    EXPECT_LE(relDiff(cellDeposited.y, reference.y), tol);
    EXPECT_LE(relDiff(cellDeposited.z, reference.z), tol);
#else
    (void)layout;
    GTEST_SKIP() << "cell kernels need the xsimd backend";
#endif
}

template<std::size_t dim, std::size_t interp>
void allLayouts()
{
    for (auto layout : {ArrayLayout::unsorted, ArrayLayout::rows, ArrayLayout::bags})
    {
        SCOPED_TRACE("dim " + std::to_string(dim) + " interp " + std::to_string(interp) + " layout "
                     + std::to_string(static_cast<int>(layout)));
        cellDepositMatchesPerParticle<dim, interp>(layout);
    }
}

struct PredictorCase
{
    std::string name;
    double maxMove;             // largest displacement of a particle over the step, in cells
    int ppc;                    // particles per cell, random cell: rows of uneven length
    int longRow        = 0;     // additional particles in one cell
    int unsortedTail   = 0;     // particles appended after the sort
    bool trimmedKeep   = false; // particles ending outside a smaller box are not deposited
    ArrayLayout layout = ArrayLayout::bags;
};

template<std::size_t dim, std::size_t interp>
struct PredictorSetup
{
    static constexpr int cells = 8;
    using GridLayout_t   = typename PHARE_Types<PHARE::SimOpts{dim, interp}>::Hybrid::GridLayout_t;
    using Particles      = ParticleArray<dim>;
    using Electromag_t   = Electromag<VecField_t<dim>>;
    using Interpolator_t = Interpolator<dim, interp>;
    using Pusher_t       = BorisPusher<dim, IndexRange<Particles>, Electromag_t, Interpolator_t,
                                       BoundaryCondition<dim, interp>, GridLayout_t>;

    GridLayout_t layout{ConstArray<double, dim>(1. / cells), ConstArray<std::uint32_t, dim>(cells),
                        Point<double, dim>{ConstArray<double, dim>(0.)}};
    UsableElectromag<dim> em{layout};
    Particles particles{layout.AMRBox()};
    Interpolator_t interpolator;
    Pusher_t pusher;
    std::mt19937_64 gen{4321 + 10 * dim + interp};
    double coef = 0;

    explicit PredictorSetup(PredictorCase const& test)
    {
        std::uniform_real_distribution<double> unit(0., 1.);
        for (auto* field : {&em.E, &em.B})
            for (std::size_t c = 0; c < 3; ++c)
                for (auto& value : (*field)[c])
                    value = 2. * unit(gen) - 1.;

        std::uniform_int_distribution<int> cell(0, cells - 1);
        auto add = [&](int const n, bool const oneCell) {
            for (int i = 0; i < n; ++i)
            {
                Particle<dim> p;
                p.weight = .5 + unit(gen);
                for (std::size_t d = 0; d < dim; ++d)
                {
                    p.iCell[d] = oneCell ? cells / 2 : cell(gen);
                    p.delta[d] = unit(gen);
                }
                for (auto& v : p.v)
                    v = 2. * unit(gen) - 1.;
                particles.push_back(p);
            }
        };
        add(test.ppc * static_cast<int>(layout.AMRBox().size()), false);
        add(test.longRow, true);

        typename Particles::SortScratch scratch;
        auto const keyOf = [&](auto const& p) { return particles.key(p.iCell); };
        if (test.layout == ArrayLayout::rows)
            particles.layoutRows(keyOf, scratch);
        else if (test.layout == ArrayLayout::bags)
        {
            std::vector<std::pair<std::size_t, int>> noCrossers;
            particles.sortBags(keyOf, 0, noCrossers, scratch);
        }
        add(test.unsortedTail, false);

        double const dt = test.maxMove / cells;
        pusher.setMeshAndTimeStep(ConstArray<double, dim>(1. / cells), dt);
        pusher.cellKernels(true);
        coef = pusher.accelerationCoef(1., 1.);
    }

    // the cells of the domain and one ghost layer, or without two layers of the domain
    auto keepBox(bool const trimmed) const
    {
        return trimmed ? shrink(layout.AMRBox(), 2) : grow(layout.AMRBox(), 1);
    }
};

template<std::size_t dim, std::size_t interp>
void predictorMatchesPerParticle(PredictorCase const& test)
{
#if PHARE_HYB_XSIMD
    SCOPED_TRACE("dim " + std::to_string(dim) + " interp " + std::to_string(interp) + " "
                 + test.name);
    PredictorSetup<dim, interp> s{test};
    auto const box  = s.keepBox(test.trimmedKeep);
    auto const keep = [&](auto const& cell) { return isIn(Point{cell}, box); };

    std::size_t const nodes = s.layout.allocSize(HybridQuantity::Scalar::rho)[0];
    Moments<dim> reference(nodes), predicted(nodes);

    auto const refTargets = reference.targets();
    std::size_t crossed = 0, dropped = 0;
    s.particles.forEachLiveRun([&](std::size_t const first, std::size_t const last) {
        for (auto i = first; i < last; ++i)
        {
            auto pushed = s.particles.raw(i);
            s.pusher.push(pushed, s.em, s.interpolator, s.layout, s.coef);
            crossed += pushed.iCell != s.particles.raw(i).iCell;
            if (keep(pushed.iCell))
                s.interpolator.depositOn(pushed, refTargets, s.layout);
            else
                ++dropped;
        }
    });
    EXPECT_GT(crossed, 0u);
    EXPECT_EQ(dropped > 0, test.trimmedKeep);

    CellDeposit<dim, interp> cellDeposit;
    // twice with the same object: the first pass must leave nothing behind
    for (int pass = 0; pass < 2; ++pass)
    {
        predicted = Moments<dim>(nodes);
        s.pusher.pushEachDepositCell(s.particles, s.em, s.interpolator, s.layout, s.coef,
                                     predicted.targets(), cellDeposit, keep);
        double const tol = 1e-13;
        EXPECT_LE(relDiff(predicted.n, reference.n), tol);
        EXPECT_LE(relDiff(predicted.x, reference.x), tol);
        EXPECT_LE(relDiff(predicted.y, reference.y), tol);
        EXPECT_LE(relDiff(predicted.z, reference.z), tol);
    }
#else
    (void)test;
    GTEST_SKIP() << "cell kernels need the xsimd backend";
#endif
}

template<std::size_t dim, std::size_t interp>
void allPredictorCases()
{
    PredictorCase const cases[] = {
        {.name = "few crossers", .maxMove = .05, .ppc = 21},
        {.name = "many crossers", .maxMove = .9, .ppc = 21},
        {.name = "short and empty rows", .maxMove = .9, .ppc = 2},
        {.name = "long row", .maxMove = .1, .ppc = 5, .longRow = 1003},
        {.name = "outside keep", .maxMove = .3, .ppc = 21, .trimmedKeep = true},
        {.name = "unsorted tail", .maxMove = .1, .ppc = 9, .unsortedTail = 77},
        {.name = "packed rows", .maxMove = .1, .ppc = 9, .layout = ArrayLayout::rows},
        {.name = "never sorted", .maxMove = .1, .ppc = 9, .layout = ArrayLayout::unsorted},
    };
    for (auto const& test : cases)
        predictorMatchesPerParticle<dim, interp>(test);
}

TEST(CellPredictor, matchesPerParticlePushAndDeposit1D)
{
    allPredictorCases<1, 1>();
    allPredictorCases<1, 2>();
    allPredictorCases<1, 3>();
}

TEST(CellPredictor, matchesPerParticlePushAndDeposit2D)
{
    allPredictorCases<2, 1>();
    allPredictorCases<2, 2>();
    allPredictorCases<2, 3>();
}

TEST(CellPredictor, matchesPerParticlePushAndDeposit3D)
{
    allPredictorCases<3, 1>();
    allPredictorCases<3, 2>();
    allPredictorCases<3, 3>();
}

template<std::size_t dim>
void throwsOnTooFastParticle()
{
#if PHARE_HYB_XSIMD
    PredictorSetup<dim, 2> s{{.name = "too fast", .maxMove = .1, .ppc = 9}};
    s.particles.raw(static_cast<std::size_t>(s.particles.csr()[3])).v[0] = 1e3;
    Moments<dim> moments(s.layout.allocSize(HybridQuantity::Scalar::rho)[0]);
    CellDeposit<dim, 2> cellDeposit;
    auto const keep = [](auto const&) { return true; };
    EXPECT_ANY_THROW(s.pusher.pushEachDepositCell(s.particles, s.em, s.interpolator, s.layout,
                                                  s.coef, moments.targets(), cellDeposit, keep));
#else
    GTEST_SKIP() << "cell kernels need the xsimd backend";
#endif
}

TEST(CellPredictor, throwsWhenAParticleMovesTooFar)
{
    throwsOnTooFastParticle<1>();
    throwsOnTooFastParticle<2>();
    throwsOnTooFastParticle<3>();
}

TEST(CellDeposit, matchesPerParticleDeposit2D)
{
    allLayouts<2, 1>();
    allLayouts<2, 2>();
    allLayouts<2, 3>();
}

TEST(CellDeposit, matchesPerParticleDeposit3D)
{
    allLayouts<3, 1>();
    allLayouts<3, 2>();
    allLayouts<3, 3>();
}

} // namespace PHARE::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
