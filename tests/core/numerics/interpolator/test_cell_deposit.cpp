// Cell deposit (CellDeposit, sorted domain arrays) against the per-particle
// deposit (Interpolator::depositOn): same particles, density and flux equal up
// to the summation order. The predictor (BorisPusher::pushEachDepositCell) against
// push + deposit of a copy of each particle. The corrector that deposits while it pushes
// (BorisPusher::moveInPlaceDepositCell) against moveInPlace + deposit, then in the ion updater.
// The E and B read of the push kernels, whatever the backend, against the interpolator's.

#include "core/data/particles/particle_array.hpp"
#include "core/numerics/ion_updater/ion_updater.hpp"
#include "core/numerics/interpolator/cell_deposit.hpp"
#include "core/numerics/boundary_condition/boundary_condition.hpp"
#include "core/numerics/interpolator/interpolator.hpp"
#include "core/numerics/pusher/boris.hpp"
#include "core/utilities/point/point.hpp"
#include "core/utilities/range/range.hpp"
#include "phare_core.hpp"
#include "simulator/simulator_def.hpp"

#include "tests/core/data/electromag/test_electromag_fixtures.hpp"
#include "tests/core/data/ion_population/test_ion_population_fixtures.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <tuple>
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

// largest difference between two pushed particles, in position (cells) and in velocity
template<std::size_t dim>
double pushDiff(Particle<dim> const& a, Particle<dim> const& b)
{
    double diff = 0;
    for (std::size_t d = 0; d < dim; ++d)
        diff = std::max(diff, std::abs((a.iCell[d] - b.iCell[d]) + (a.delta[d] - b.delta[d])));
    for (std::size_t c = 0; c < 3; ++c)
        diff = std::max(diff, std::abs(a.v[c] - b.v[c]));
    return diff;
}

// The kernels read E and B themselves: with random fields and this acceleration coefficient, a
// kernel that reads other nodes or uses other weights than the interpolator gives velocities off by
// order 1.
constexpr double strongFields = .5;

template<std::size_t dim, std::size_t interp, typename Backend>
void blocksReadTheFieldsAsTheInterpolator(ArrayLayout const arrayLayout)
{
    SCOPED_TRACE("dim " + std::to_string(dim) + " interp " + std::to_string(interp) + " layout "
                 + std::to_string(static_cast<int>(arrayLayout)));
    PredictorSetup<dim, interp> s{
        {.name = "field read", .maxMove = .5, .ppc = 21, .layout = arrayLayout}};

    std::vector<Particle<dim>> expected;
    s.particles.forEachLiveParticle([&](auto particle) {
        s.pusher.push(particle, s.em, s.interpolator, s.layout, strongFields);
        expected.push_back(particle);
    });

    std::size_t i = 0;
    double diff   = 0;
    s.pusher.template pushEach_<Backend>(
        s.particles, s.em, s.interpolator, s.layout, strongFields,
        [&](auto const& pushed) { diff = std::max(diff, pushDiff(pushed, expected.at(i++))); });
    EXPECT_EQ(i, expected.size());
    EXPECT_LE(diff, 1e-13);
}

// move() pushes the level ghost particles: here from every cell of the ghost box, so that the
// stencils reach the last ghost nodes
template<std::size_t dim, std::size_t interp>
void ghostParticlesReadTheFieldsAsTheInterpolator()
{
    SCOPED_TRACE("dim " + std::to_string(dim) + " interp " + std::to_string(interp));
    using Setup          = PredictorSetup<dim, interp>;
    using Range          = IndexRange<typename Setup::Particles>;
    constexpr int ghosts = Setup::GridLayout_t::options.particle_ghost_width;
    double const maxMove = .1;
    Setup s{{.name = "ghosts", .maxMove = maxMove, .ppc = 0}};

    auto const ghostBox = grow(s.layout.AMRBox(), ghosts);
    typename Setup::Particles particles{grow(ghostBox, particleMapMargin(ghosts))};
    std::uniform_real_distribution<double> unit(0., 1.);
    // in the cell at mid step, where the fields are read, in both halves of the cell
    std::uniform_real_distribution<double> inside(maxMove, 1. - maxMove);
    for (std::size_t i = 0; i < 20 * ghostBox.size(); ++i)
    {
        Particle<dim> p;
        p.weight = 1.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            std::uniform_int_distribution<int> cell(ghostBox.lower[d], ghostBox.upper[d]);
            p.iCell[d] = cell(s.gen);
            p.delta[d] = inside(s.gen);
        }
        for (auto& v : p.v)
            v = 2. * unit(s.gen) - 1.;
        particles.push_back(p);
    }

    double const charge = strongFields / s.pusher.accelerationCoef(1., 1.);
    std::vector<Particle<dim>> expected;
    for (auto particle : particles)
    {
        s.pusher.push(particle, s.em, s.interpolator, s.layout, strongFields);
        expected.push_back(particle);
    }

    typename Setup::Pusher_t::Super::ParticleSelector const all = [](Range& r) { return r; };
    Range range{particles, 0, particles.size()};
    s.pusher.move(range, range, s.em, charge, 1., s.interpolator, s.layout, all, all);

    double diff = 0;
    for (std::size_t i = 0; i < expected.size(); ++i)
        diff = std::max(diff, pushDiff(particles[i], expected[i]));
    EXPECT_LE(diff, 1e-13);
}

template<std::size_t dim, std::size_t interp>
void kernelsReadTheFieldsAsTheInterpolator()
{
    // hyb::Backend is hyb::AutoVec without xsimd
    blocksReadTheFieldsAsTheInterpolator<dim, interp, hyb::AutoVec>(ArrayLayout::unsorted);
    blocksReadTheFieldsAsTheInterpolator<dim, interp, hyb::Backend>(ArrayLayout::unsorted);
    blocksReadTheFieldsAsTheInterpolator<dim, interp, hyb::Backend>(ArrayLayout::rows);
    blocksReadTheFieldsAsTheInterpolator<dim, interp, hyb::Backend>(ArrayLayout::bags);
    ghostParticlesReadTheFieldsAsTheInterpolator<dim, interp>();
}

TEST(FieldRead, kernelsReadTheFieldsAsTheInterpolator1D)
{
    kernelsReadTheFieldsAsTheInterpolator<1, 1>();
    kernelsReadTheFieldsAsTheInterpolator<1, 2>();
    kernelsReadTheFieldsAsTheInterpolator<1, 3>();
}

TEST(FieldRead, kernelsReadTheFieldsAsTheInterpolator2D)
{
    kernelsReadTheFieldsAsTheInterpolator<2, 1>();
    kernelsReadTheFieldsAsTheInterpolator<2, 2>();
    kernelsReadTheFieldsAsTheInterpolator<2, 3>();
}

TEST(FieldRead, kernelsReadTheFieldsAsTheInterpolator3D)
{
    kernelsReadTheFieldsAsTheInterpolator<3, 1>();
    kernelsReadTheFieldsAsTheInterpolator<3, 2>();
    kernelsReadTheFieldsAsTheInterpolator<3, 3>();
}

template<std::size_t dim, std::size_t interp>
void throwsOnTooFastParticle()
{
#if PHARE_HYB_XSIMD
    PredictorSetup<dim, interp> s{{.name = "too fast", .maxMove = .1, .ppc = 9}};
    s.particles.raw(static_cast<std::size_t>(s.particles.csr()[3])).v[0] = 1e3;
    Moments<dim> moments(s.layout.allocSize(HybridQuantity::Scalar::rho)[0]);
    CellDeposit<dim, interp> cellDeposit;
    auto const keep = [](auto const&) { return true; };
    EXPECT_ANY_THROW(s.pusher.pushEachDepositCell(s.particles, s.em, s.interpolator, s.layout,
                                                  s.coef, moments.targets(), cellDeposit, keep));
#else
    GTEST_SKIP() << "cell kernels need the xsimd backend";
#endif
}

TEST(CellPredictor, throwsWhenAParticleMovesTooFar)
{
    throwsOnTooFastParticle<1, 1>();
    throwsOnTooFastParticle<1, 2>();
    throwsOnTooFastParticle<2, 1>();
    throwsOnTooFastParticle<2, 2>();
    throwsOnTooFastParticle<3, 1>();
    throwsOnTooFastParticle<3, 2>();
}

template<std::size_t dim, std::size_t interp>
void correctorMatchesPushThenDeposit(PredictorCase const& test)
{
#if PHARE_HYB_XSIMD
    SCOPED_TRACE("dim " + std::to_string(dim) + " interp " + std::to_string(interp) + " "
                 + test.name);
    using Setup  = PredictorSetup<dim, interp>;
    using Range  = IndexRange<typename Setup::Particles>;
    using Change = std::tuple<std::size_t, std::array<int, dim>, std::array<int, dim>>;
    Setup expected{test}, fused{test}; // same seed, same particles and fields
    auto const box  = expected.keepBox(test.trimmedKeep);
    auto const keep = [&](auto const& cell) { return isIn(Point{cell}, box); };
    auto changes    = [](auto const& pusher) {
        std::vector<Change> list;
        pusher.forEachCellChange([&](auto const idx, auto const& before, auto const& after) {
            list.emplace_back(idx, before, after);
        });
        return list;
    };

    std::size_t const nodes = expected.layout.allocSize(HybridQuantity::Scalar::rho)[0];
    CellDeposit<dim, interp> cellDeposit;
    expected.particles.dropMap();
    fused.particles.dropMap();

    Range range{expected.particles, 0, expected.particles.rawSize()};
    typename Setup::Pusher_t::Super::ParticleSelector const all = [](Range& r) { return r; };
    expected.pusher.moveInPlace(range, expected.em, 1., 1., expected.interpolator, expected.layout,
                                all);

    Moments<dim> reference(nodes), deposited(nodes);
    fused.pusher.moveInPlaceDepositCell(fused.particles, fused.em, fused.interpolator, fused.layout,
                                        fused.coef, deposited.targets(), cellDeposit, keep);

    auto const refTargets = reference.targets();
    std::size_t different = 0, dropped = 0;
    expected.particles.forEachLiveRun([&](std::size_t const first, std::size_t const last) {
        for (auto i = first; i < last; ++i)
        {
            auto const& a = expected.particles.raw(i);
            auto const& b = fused.particles.raw(i);
            different += !(a.weight == b.weight and a.iCell == b.iCell and a.delta == b.delta
                           and a.v == b.v);
            if (keep(a.iCell))
                expected.interpolator.depositOn(a, refTargets, expected.layout);
            else
                ++dropped;
        }
    });
    EXPECT_EQ(different, 0u);
    EXPECT_EQ(dropped > 0, test.trimmedKeep);
    EXPECT_GT(changes(expected.pusher).size(), 0u);
    EXPECT_TRUE(changes(expected.pusher) == changes(fused.pusher));

    double const tol = 1e-13;
    EXPECT_LE(relDiff(deposited.n, reference.n), tol);
    EXPECT_LE(relDiff(deposited.x, reference.x), tol);
    EXPECT_LE(relDiff(deposited.y, reference.y), tol);
    EXPECT_LE(relDiff(deposited.z, reference.z), tol);
#else
    (void)test;
    GTEST_SKIP() << "cell kernels need the xsimd backend";
#endif
}

template<std::size_t dim, std::size_t interp>
void allCorrectorCases()
{
    PredictorCase const cases[] = {
        {.name = "few crossers", .maxMove = .05, .ppc = 21},
        {.name = "many crossers", .maxMove = .9, .ppc = 21},
        {.name = "short and empty rows", .maxMove = .9, .ppc = 2},
        {.name = "long row", .maxMove = .1, .ppc = 5, .longRow = 1003},
        {.name = "outside keep", .maxMove = .3, .ppc = 21, .trimmedKeep = true},
        {.name = "unsorted tail", .maxMove = .1, .ppc = 9, .unsortedTail = 77},
        {.name = "packed rows", .maxMove = .1, .ppc = 9, .layout = ArrayLayout::rows},
    };
    for (auto const& test : cases)
        correctorMatchesPushThenDeposit<dim, interp>(test);
}

TEST(CellCorrector, matchesPushThenDeposit1D)
{
    allCorrectorCases<1, 1>();
    allCorrectorCases<1, 2>();
    allCorrectorCases<1, 3>();
}

TEST(CellCorrector, matchesPushThenDeposit2D)
{
    allCorrectorCases<2, 1>();
    allCorrectorCases<2, 2>();
    allCorrectorCases<2, 3>();
}

TEST(CellCorrector, matchesPushThenDeposit3D)
{
    allCorrectorCases<3, 1>();
    allCorrectorCases<3, 2>();
    allCorrectorCases<3, 3>();
}

// the message of the exception of a particle too fast along component c, two passes or one
template<std::size_t dim>
void throwsAsMoveInPlace(std::size_t const c, double const v)
{
#if PHARE_HYB_XSIMD
    using Setup = PredictorSetup<dim, 2>;
    using Range = IndexRange<typename Setup::Particles>;
    auto cause  = [&](bool const fused) -> std::string {
        Setup s{{.name = "too fast", .maxMove = .1, .ppc = 9}};
        s.particles.raw(static_cast<std::size_t>(s.particles.csr()[3])).v[c] = v;
        s.particles.dropMap();
        Moments<dim> moments(s.layout.allocSize(HybridQuantity::Scalar::rho)[0]);
        CellDeposit<dim, 2> cellDeposit;
        try
        {
            if (fused)
                s.pusher.moveInPlaceDepositCell(s.particles, s.em, s.interpolator, s.layout, s.coef,
                                                 moments.targets(), cellDeposit,
                                                 [](auto const&) { return true; });
            else
            {
                Range range{s.particles, 0, s.particles.rawSize()};
                typename Setup::Pusher_t::Super::ParticleSelector const all
                    = [](Range& r) { return r; };
                s.pusher.moveInPlace(range, s.em, 1., 1., s.interpolator, s.layout, all);
            }
        }
        catch (DictionaryException const& ex)
        {
            return ex.what();
        }
        return "";
    };
    auto const expected = cause(false);
    EXPECT_NE(expected.find("moved 2 cells"), std::string::npos) << expected;
    EXPECT_EQ(cause(true), expected);
#else
    (void)c, (void)v;
    GTEST_SKIP() << "cell kernels need the xsimd backend";
#endif
}

TEST(CellCorrector, throwsAsMoveInPlaceWhenAParticleMovesTooFar)
{
    throwsAsMoveInPlace<1>(0, 1e3);
    throwsAsMoveInPlace<2>(0, 1e3);
    throwsAsMoveInPlace<3>(0, 1e3);
    // out of plane: too far only in the second half step, once B has turned the velocity
    throwsAsMoveInPlace<1>(2, 1e5);
    throwsAsMoveInPlace<2>(2, 1e5);
}

// IonUpdater, mode all, several steps, two populations. Same-level neighbour above the domain in
// x, level ghosts on the other sides, a corner of the domain owned by another patch. The moments
// must be those of the owned particles, the patch ghosts and the level ghosts that entered an owned
// cell, each deposited once.
template<std::size_t dim, std::size_t interp>
void updaterDepositsEveryParticleOnce()
{
    SCOPED_TRACE("dim " + std::to_string(dim) + " interp " + std::to_string(interp));
    using Setup          = PredictorSetup<dim, interp>;
    using Particles      = typename Setup::Particles;
    using GridLayout     = typename Setup::GridLayout_t;
    using UsableIons     = UsableIons_t<Particles, interp>;
    using Ions           = std::decay_t<decltype(*std::declval<UsableIons&>())>;
    using Updater        = IonUpdater<Ions, typename Setup::Electromag_t, GridLayout>;
    using Boxing         = UpdaterSelectionBoxing<Updater, GridLayout>;
    constexpr int cells  = Setup::cells;
    constexpr int ghosts = GridLayout::options.particle_ghost_width;

    // for its fields, layout and reference pusher; displacements up to half a cell
    double const maxMove = .5;
    Setup s{{.name = "updater", .maxMove = maxMove, .ppc = 0}};
    auto const domainBox = s.layout.AMRBox();
    auto withNeighbour   = domainBox;
    withNeighbour.upper[0] += ghosts;
    auto notOwned = domainBox;
    for (std::size_t d = 0; d < dim; ++d)
        notOwned.lower[d] = notOwned.upper[d] - 1;
    Boxing const boxing{s.layout, {withNeighbour}, {notOwned}};

    std::uniform_real_distribution<double> unit(0., 1.);
    auto fill = [&](Particles& particles, auto const& box, int const n, auto const& accept) {
        for (int i = 0; i < n;)
        {
            Particle<dim> p;
            p.weight = .5 + unit(s.gen);
            for (std::size_t d = 0; d < dim; ++d)
            {
                p.iCell[d] = std::uniform_int_distribution<int>(box.lower[d], box.upper[d])(s.gen);
                p.delta[d] = unit(s.gen);
            }
            for (auto& v : p.v)
                v = 2. * unit(s.gen) - 1.;
            if (!accept(p.iCell))
                continue;
            particles.push_back(p);
            ++i;
        }
    };
    auto const owned      = [&](auto const& cell) { return boxing.isOwned(cell); };
    auto const levelGhost = [&](auto const& cell) { return !isIn(Point{cell}, withNeighbour); };
    auto const patchGhost = [&](auto const& cell) {
        return isIn(Point{cell}, withNeighbour) and !isIn(Point{cell}, domainBox);
    };

    UsableIons ions{s.layout, std::vector<std::string>{"protons", "alpha"}};
    auto const mapBox = grow(domainBox, ghosts + particleMapMargin(ghosts));
    int const nCells  = static_cast<int>(domainBox.size());
    for (auto& pop : ions.populations)
    {
        pop.particles.domain_particles      = Particles{mapBox};
        pop.particles.patch_ghost_particles = Particles{mapBox};
        pop.particles.level_ghost_particles = Particles{mapBox};
        fill(pop.particles.domain_particles, domainBox, 21 * nCells, owned);
        fill(pop.particles.patch_ghost_particles, boxing.ghostBox, 13, patchGhost);
        fill(pop.particles.level_ghost_particles, boxing.ghostBox, 10 * nCells, levelGhost);
    }

    initializer::PHAREDict dict;
    dict["pusher"]["name"] = std::string{"modified_boris"};
    Updater updater{dict};
    std::size_t const nodes = s.layout.allocSize(HybridQuantity::Scalar::rho)[0];

    // the array has no rows in the first step (deposit after the push), then it has
    for (int step = 0; step < 4; ++step)
    {
        SCOPED_TRACE("step " + std::to_string(step));
        std::vector<Moments<dim>> references;
        std::vector<std::array<std::size_t, 2>> counts; // domain and patch ghosts after the step
        for (auto& pop : ions.populations)
        {
            if (step > 0) // as received from a neighbour
                fill(pop.particles.domain_particles, domainBox, 37, owned);

            references.emplace_back(nodes);
            auto const targets = references.back().targets();
            auto& count        = counts.emplace_back();
            count              = {0, pop.particles.patch_ghost_particles.size()};
            for (auto const& p : pop.particles.patch_ghost_particles)
                s.interpolator.depositOn(p, targets, s.layout);

            std::size_t left = 0, dropped = 0, entered = 0;
            auto push = [&](Particle<dim> p) {
                s.pusher.push(p, s.em, s.interpolator, s.layout, s.coef);
                return p;
            };
            pop.particles.domain_particles.forEachLiveParticle([&](auto const& before) {
                auto const p     = push(before);
                bool const stays = owned(p.iCell), sent = !stays and !levelGhost(p.iCell);
                if (stays or sent)
                    s.interpolator.depositOn(p, targets, s.layout);
                count[0] += stays;
                count[1] += sent;
                left += sent;
                dropped += !stays and !sent;
            });
            for (auto const& before : pop.particles.level_ghost_particles)
            {
                // dropped before the fields are read if half a step takes it out of the ghost box
                auto midCell = before.iCell;
                for (std::size_t d = 0; d < dim; ++d)
                    midCell[d] += static_cast<int>(
                        std::floor(before.delta[d] + .5 * maxMove * before.v[d]));
                if (!isIn(Point{midCell}, boxing.ghostBox))
                    continue;
                if (auto const p = push(before); owned(p.iCell))
                {
                    s.interpolator.depositOn(p, targets, s.layout);
                    ++count[0];
                    ++entered;
                }
            }
            EXPECT_GT(left, 0u);
            EXPECT_GT(dropped, 0u);
            if (step == 0)
            {
                EXPECT_GT(entered, 0u);
            }
        }

        updater.updatePopulations(*ions, s.em, boxing, maxMove / cells, UpdaterMode::all);

        for (std::size_t i = 0; i < ions.populations.size(); ++i)
        {
            auto& pop = ions.populations[i];
            EXPECT_EQ(pop.particles.domain_particles.liveSize(), counts[i][0]);
            EXPECT_EQ(pop.particles.patch_ghost_particles.size(), counts[i][1]);
            auto values = [](auto const& field) {
                return std::vector<double>(field.data(), field.data() + field.size());
            };
            double const tol = 1e-13;
            EXPECT_LE(relDiff(values(pop.particleDensity), references[i].n), tol);
            EXPECT_LE(relDiff(values(pop.F[0]), references[i].x), tol);
            EXPECT_LE(relDiff(values(pop.F[1]), references[i].y), tol);
            EXPECT_LE(relDiff(values(pop.F[2]), references[i].z), tol);
#if PHARE_HYB_XSIMD
            EXPECT_TRUE(pop.particles.domain_particles.bagged());
#endif
        }
    }
}

TEST(CellCorrector, updaterDepositsEveryParticleOnce1D)
{
    updaterDepositsEveryParticleOnce<1, 1>();
    updaterDepositsEveryParticleOnce<1, 2>();
    updaterDepositsEveryParticleOnce<1, 3>();
}

TEST(CellCorrector, updaterDepositsEveryParticleOnce2D)
{
    updaterDepositsEveryParticleOnce<2, 1>();
    updaterDepositsEveryParticleOnce<2, 2>();
    updaterDepositsEveryParticleOnce<2, 3>();
}

TEST(CellCorrector, updaterDepositsEveryParticleOnce3D)
{
    updaterDepositsEveryParticleOnce<3, 1>();
    updaterDepositsEveryParticleOnce<3, 2>();
    updaterDepositsEveryParticleOnce<3, 3>();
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
