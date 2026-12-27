// Fully kinetic ghosts, over patches and ranks:
// - the J ghost fill copies every ghost node from the patch that owns it, corners and edges
//   included: the filter of the explicit solver reads them all;
// - the ghost fill of E then the filter of ECsim, and the transposed filter then the border sum of
//   J, are transposes of each other.

#include "phare_mpi.hpp"

#include "amr/messengers/hybrid_messenger.hpp"
#include "amr/resources_manager/amr_utils.hpp"
#include "amr/solvers/level_vector.hpp"

#include "core/numerics/ecsim/ecsim_filter.hpp"

#include "tests/core/data/vecfield/test_vecfield_fixtures.hpp"
#include "tests/simulator/per_test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <vector>


using namespace PHARE;

static constexpr SimOpts opts{
    .dimension = 2, .interp_order = 1, .nbRefinedPart = 4, .fully_kinetic = true};
using Simulator_t = SimulatorTestParam<opts>;
using FKModel     = solver::PHARE_Types<opts>::FK::Model_t;
using GridLayout  = FKModel::gridlayout_type;


template<typename VecField>
auto components(VecField& vecfield)
{
    return std::array{&vecfield[0], &vecfield[1], &vecfield[2]};
}


// sets the physical nodes of each component to a periodic function and the ghosts to NaN,
// fills the ghosts, then every ghost node must hold the function, corners included
template<typename Resource, typename FillGhosts>
void checkGhostsAreCopiedFromTheirOwner(Simulator_t& sim, Resource& resource,
                                        FillGhosts&& fillGhosts)
{
    auto& model = *sim.getFKModel();
    auto& rm    = *model.resourcesManager;
    auto& level = *sim.hierarchy->getPatchLevel(0);

    double constexpr L = 16 * 0.04;
    double constexpr k = 2 * std::numbers::pi / L;
    auto const nan     = std::numeric_limits<double>::quiet_NaN();

    // periodic, different on each component
    auto const f = [&](std::size_t c, auto const& r) {
        return std::sin(k * r[0] + c) * std::cos(k * r[1] - 0.3 * c) + c;
    };

    auto const isPhysical = [](auto const& layout, auto const& field, auto const&... ijk) {
        std::array<std::uint32_t, 2> const index{static_cast<std::uint32_t>(ijk)...};
        for (std::size_t d = 0; d < 2; ++d)
        {
            auto const direction = static_cast<core::Direction>(d);
            if (index[d] < layout.physicalStartIndex(field, direction)
                or index[d] > layout.physicalEndIndex(field, direction))
                return false;
        }
        return true;
    };

    auto const position = [](auto const& layout, auto const& field, auto const&... ijk) {
        return layout.fieldNodeCoordinates(
            field, layout.localToAMR(core::Point{static_cast<std::uint32_t>(ijk)...}.as_signed()));
    };

    double nbrPatches = 0;
    for (auto& patch : rm.enumerate(level, resource))
    {
        ++nbrPatches;
        auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
        std::size_t c     = 0;
        for (auto* field : components(resource))
        {
            layout.evalOnGhostBox(*field, [&](auto const&... ijk) {
                (*field)(ijk...) = isPhysical(layout, *field, ijk...)
                                       ? f(c, position(layout, *field, ijk...))
                                       : nan;
            });
            ++c;
        }
    }
    solver::sumOverRanks({&nbrPatches, 1});
    ASSERT_EQ(nbrPatches, 4.);

    fillGhosts(level);

    std::size_t corners = 0;
    for (auto& patch : rm.enumerate(level, resource))
    {
        auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
        std::size_t c     = 0;
        for (auto* field : components(resource))
        {
            layout.evalOnGhostBox(*field, [&](auto const&... ijk) {
                auto const expected = f(c, position(layout, *field, ijk...));
                EXPECT_NEAR((*field)(ijk...), expected, 1e-14) << field->name();

                std::array<std::uint32_t, 2> const index{static_cast<std::uint32_t>(ijk)...};
                std::size_t outside = 0;
                for (std::size_t d = 0; d < 2; ++d)
                {
                    auto const direction = static_cast<core::Direction>(d);
                    outside += index[d] < layout.physicalStartIndex(*field, direction)
                               or index[d] > layout.physicalEndIndex(*field, direction);
                }
                corners += outside == 2;
            });
            ++c;
        }
    }
    EXPECT_GT(corners, 0u);
}


auto& messengerOf(Simulator_t& sim)
{
    return dynamic_cast<amr::HybridMessenger<FKModel>&>(
        sim.getMultiPhysicsIntegrator()->messenger(0));
}


TEST(FullyKineticGhosts, currentGhostsAreCopiedFromTheirOwnerWithCorners)
{
    Simulator_t sim;
    auto& state     = sim.getFKModel()->state;
    auto& messenger = messengerOf(sim);

    checkGhostsAreCopiedFromTheirOwner(
        sim, state.J, [&](auto& level) { messenger.fillCurrentGhosts(state.J, level, 0.); });
}


TEST(FullyKineticGhosts, filteredFillAndFilteredSumAreTransposes)
{
    Simulator_t sim;
    auto& model     = *sim.getFKModel();
    auto& rm        = *model.resourcesManager;
    auto& level     = *sim.hierarchy->getPatchLevel(0);
    auto& messenger = messengerOf(sim);
    auto& E         = model.state.electromag.E;
    auto& J         = model.state.J;

    int constexpr nbrCells = 16;
    solver::LevelVector<GridLayout, std::decay_t<decltype(rm)>, std::decay_t<decltype(level)>> const
        vectors{rm, level};
    auto dot
        = vectors.scalarProduct(J, [&](auto& v) { messenger.fillCurrentBorders(v, level, 0.); });

    // noise, the same on all the copies of a node
    std::mt19937_64 gen{3};
    std::normal_distribution<double> normal;
    std::vector<double> noise(3 * nbrCells * nbrCells);
    for (auto& v : noise)
        v = normal(gen);
    auto const nan = std::numeric_limits<double>::quiet_NaN();

    for (std::string const name : {"two_pass", "binomial"})
    {
        core::EcsimFilter<GridLayout> const filter{name, 0.05};

        for (auto& patch : rm.enumerate(level, E))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            for (std::size_t c = 0; c < 3; ++c)
            {
                layout.evalOnGhostBox(E[c], [&](auto const&... ijk) { E[c](ijk...) = nan; });
                layout.evalOnBox(E[c], [&](auto const&... ijk) {
                    auto const node = layout.localToAMR(
                        core::Point{static_cast<std::uint32_t>(ijk)...}.as_signed());
                    auto const i = (node[0] + nbrCells) % nbrCells;
                    auto const j = (node[1] + nbrCells) % nbrCells;
                    E[c](ijk...) = noise[(c * nbrCells + i) * nbrCells + j];
                });
            }
        }
        std::vector<double> onNodes, summed;
        vectors.toVector(E, onNodes);

        messenger.fillElectricGhosts(E, level, 0.);

        // x: what the particles of a patch deposit, unrelated from one patch to another
        std::mt19937_64 patchGen{static_cast<std::uint64_t>(17 + mpi::rank())};
        core::Point<std::uint32_t, 2> const reach{1u, 1u};
        std::array<double, 2> sums{}; // of x.(F Q y), and of the absolute values
        for (auto& patch : rm.enumerate(level, E, J))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core::UsableVecField<2> filtered{"filtered", layout, core::HybridQuantity::Vector::E};
            filter.apply(layout, E, filtered.super());
            for (std::size_t c = 0; c < 3; ++c)
            {
                layout.evalOnGhostBox(J[c], [&](auto const&... ijk) { J[c](ijk...) = nan; });
                layout.evalOnBiggerBox(J[c], reach, [&](auto const&... ijk) {
                    J[c](ijk...)       = normal(patchGen);
                    auto const product = J[c](ijk...) * filtered[c](ijk...);
                    sums[0] += product;
                    sums[1] += std::abs(product);
                });
            }
            filter.transpose(layout, J);
        }
        solver::sumOverRanks(sums);

        messenger.fillCurrentBorders(J, level, 0.);
        vectors.toVector(J, summed);

        EXPECT_GT(sums[1], 0.);
        EXPECT_LT(std::abs(dot(summed, onNodes) - sums[0]) / sums[1], 1e-14) << name;
    }
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    PHARE::SamraiLifeCycle samsam(argc, argv);
    return RUN_ALL_TESTS();
}
