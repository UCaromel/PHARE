#include "core/data/grid/gridlayout.hpp"
#include "core/models/options/mhd_options.hpp"
#include "core/numerics/primite_conservative_converter/mhd_conversion.hpp"
#include "core/numerics/primite_conservative_converter/positivity_floors.hpp"
#include "core/numerics/primite_conservative_converter/to_primitive_converter.hpp"

#include "simulator/simulator_def.hpp"

#include "tests/core/data/mhd_state/test_mhd_state_fixtures.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace
{
using namespace PHARE::core;

constexpr double adiabaticIndex = 5.0 / 3.0;
constexpr double eps            = 1e-12;

inline constexpr PHARE::SimOpts constantOptions{
    .dimension           = 2,
    .interp_order        = 1,
    .reconstruction_type = PHARE::MHDOpts::ReconstructionType::Constant,
    .slope_limiter_type  = PHARE::MHDOpts::SlopeLimiterType::None,
    .riemann_solver_type = PHARE::MHDOpts::RiemannSolverType::Rusanov};

inline constexpr PHARE::MHDFieldOptions<constantOptions> constantFieldOptions{};

using TestLayout = GridLayout<PHARE::MHDOptions<constantFieldOptions>{}>;

struct StateFixture
{
    TestLayout layout{{1.0, 1.0}, {8u, 8u}, {0.0, 0.0}};
    UsableMHDState<2> state{layout, "state"};

    StateFixture()
    {
        layout.evalOnGhostBox(state.rho, [&](auto i, auto j) {
            state.rho(i, j)   = 1.0 + 0.1 * static_cast<double>(i);
            state.Etot1(i, j) = 2.0;
            for (auto c : {Component::X, Component::Y, Component::Z})
                state.rhoV(c)(i, j) = c == Component::X ? 0.2 : 0.0;
        });
        for (auto c : {Component::X, Component::Y, Component::Z})
            layout.evalOnGhostBox(state.B1(c), [&](auto i, auto j) {
                state.B1(c)(i, j) = c == Component::Y ? 0.5 : 0.0;
            });
    }

    MeshIndex<2> cell(std::uint32_t i, std::uint32_t j) const
    {
        auto const s = layout.physicalStartIndex(QtyCentering::dual, Direction::X);
        return {s + i, s + j};
    }

    auto convert(PositivityFloors const& floors = {}, double const te = 0.)
    {
        return ToPrimitiveConverter<TestLayout>{layout}(adiabaticIndex, te, state.rho, state.rhoV,
                                                        state.B1, state.Etot1, state.V, state.P,
                                                        floors);
    }

    double b1yAtCell(MeshIndex<2> idx) const
    {
        return TestLayout::project<MHDQuantity::Scalar::By, MHDQuantity::Scalar::rho>(
            state.B1(Component::Y), idx);
    }
};

} // namespace

TEST(PositivityFloors, pressureFloorRewritesEtot1)
{
    StateFixture fix;
    auto const idx   = fix.cell(3, 3);
    double const rho = fix.state.rho(idx), vx = fix.state.rhoV(Component::X)(idx) / rho;
    fix.state.Etot1(idx)
        = eosPToEtot1(adiabaticIndex, 0., rho, vx, 0., 0., 0., fix.b1yAtCell(idx), 0., -1e-3);

    auto const counts = fix.convert({0.0, 1e-2});

    EXPECT_NEAR(fix.state.P(idx), 1e-2, eps);
    EXPECT_NEAR(eosEtot1ToP(adiabaticIndex, 0., rho, vx, 0., 0., 0., fix.b1yAtCell(idx), 0.,
                            fix.state.Etot1(idx)),
                1e-2, eps);
    EXPECT_EQ(counts.pressure, 1u);
    EXPECT_EQ(counts.density, 0u);
}

TEST(PositivityFloors, pressureFloorActsOnTheIonPressureWithIsothermalElectrons)
{
    // the pressure of the electrons, te rho, is far above the floor and that of the ions below it
    double const te = 0.5;
    StateFixture fix;
    auto const idx   = fix.cell(3, 3);
    double const rho = fix.state.rho(idx), vx = fix.state.rhoV(Component::X)(idx) / rho;
    fix.state.Etot1(idx)
        = eosPToEtot1(adiabaticIndex, te, rho, vx, 0., 0., 0., fix.b1yAtCell(idx), 0., -1e-3);

    auto const counts = fix.convert({0.0, 1e-2}, te);

    EXPECT_NEAR(fix.state.P(idx), 1e-2, eps);
    EXPECT_NEAR(eosEtot1ToP(adiabaticIndex, te, rho, vx, 0., 0., 0., fix.b1yAtCell(idx), 0.,
                            fix.state.Etot1(idx)),
                1e-2, eps);
    EXPECT_EQ(counts.pressure, 1u);
    EXPECT_EQ(counts.density, 0u);
}

TEST(PositivityFloors, pressureFloorCatchesNaN)
{
    StateFixture fix;
    auto const idx       = fix.cell(2, 5);
    fix.state.Etot1(idx) = std::numeric_limits<double>::quiet_NaN();

    fix.convert({0.0, 1e-2});

    EXPECT_NEAR(fix.state.P(idx), 1e-2, eps);
    EXPECT_TRUE(std::isfinite(fix.state.Etot1(idx)));
}

TEST(PositivityFloors, densityFloorKeepsMomentum)
{
    StateFixture fix;
    auto const idx     = fix.cell(4, 1);
    fix.state.rho(idx) = 1e-5;

    auto const counts = fix.convert({1e-2, 0.0});

    EXPECT_NEAR(fix.state.rho(idx), 1e-2, eps);
    EXPECT_NEAR(fix.state.rhoV(Component::X)(idx), 0.2, eps);
    EXPECT_NEAR(fix.state.V(Component::X)(idx), 0.2 / 1e-2, 1e-9);
    EXPECT_EQ(counts.density, 1u);
}

TEST(PositivityFloors, floorsOffChangeNothing)
{
    StateFixture fix;
    auto const idx       = fix.cell(3, 3);
    fix.state.rho(idx)   = 1e-5;
    fix.state.Etot1(idx) = -1.0;

    StateFixture ref;
    ref.state.rho(idx)   = 1e-5;
    ref.state.Etot1(idx) = -1.0;

    auto const counts = fix.convert();
    ToPrimitiveConverter<TestLayout>{ref.layout}(adiabaticIndex, 0., ref.state.rho, ref.state.rhoV,
                                                 ref.state.B1, ref.state.Etot1, ref.state.V,
                                                 ref.state.P);

    EXPECT_EQ(counts.density + counts.pressure, 0u);
    fix.layout.evalOnGhostBox(fix.state.rho, [&](auto i, auto j) {
        EXPECT_EQ(fix.state.rho(i, j), ref.state.rho(i, j));
        EXPECT_EQ(fix.state.Etot1(i, j), ref.state.Etot1(i, j));
        EXPECT_TRUE(fix.state.P(i, j) == ref.state.P(i, j)
                    || (std::isnan(fix.state.P(i, j)) && std::isnan(ref.state.P(i, j))));
    });
}

TEST(ReconstructionPositivity, faceStatesFallBackToTheCellsWhenOneIsNotPositive)
{
    for (auto const& [faceL, faceR] :
         {std::pair{-1., 3.}, std::pair{2., 0.}, std::pair{-1., -3.}, std::pair{std::nan(""), 3.}})
    {
        double L = faceL, R = faceR;
        positive_or_first_order(L, R, 5., 7.);
        EXPECT_EQ(L, 5.);
        EXPECT_EQ(R, 7.);
    }
}

TEST(ReconstructionPositivity, positiveFaceStatesAreKept)
{
    double L = 2., R = 3.;
    positive_or_first_order(L, R, 5., 7.);
    EXPECT_EQ(L, 2.);
    EXPECT_EQ(R, 3.);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
