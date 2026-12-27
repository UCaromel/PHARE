#include "core/numerics/primite_conservative_converter/to_conservative_converter.hpp"
#include "core/numerics/primite_conservative_converter/to_primitive_converter.hpp"
#include "core/numerics/MHD_equations/MHD_equations.hpp"
#include "core/numerics/riemann_solvers/hll.hpp"
#include "core/numerics/riemann_solvers/hlld.hpp"
#include "core/numerics/riemann_solvers/rusanov.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <vector>

using namespace PHARE::core;

// the pre-electron-temperature expressions, inlined to check bitwise equality at te = 0
auto const old_eosPToEtot
    = [](double const gamma, double const rho, double const vx, double const vy, double const vz,
         double const bx, double const by, double const bz, double const p) {
          auto const v2 = vx * vx + vy * vy + vz * vz;
          auto const b2 = bx * bx + by * by + bz * bz;
          return p / (gamma - 1.0) + 0.5 * rho * v2 + 0.5 * b2;
      };

auto const old_eosEtotToP
    = [](double const gamma, double const rho, double const vx, double const vy, double const vz,
         double const bx, double const by, double const bz, double const etot) {
          auto const v2 = vx * vx + vy * vy + vz * vz;
          auto const b2 = bx * bx + by * by + bz * bz;
          return (gamma - 1.0) * (etot - 0.5 * rho * v2 - 0.5 * b2);
      };

// a set of primitive states: sub/supersonic speeds, various B and P
auto const states = []() {
    std::vector<std::array<double, 8>> s; // {rho, vx, vy, vz, bx, by, bz, P}
    for (double rho : {0.05, 1.0, 12.0})
        for (double v : {0.0, 0.3, 3.0})
            for (double B : {0.0, 0.7, 2.5})
                for (double P : {0.02, 1.0, 4.0})
                    s.push_back({rho, v, -0.5 * v, 0.0, B, 0.4 * B, -0.2 * B, P});
    return s;
}();

TEST(Eos, BitwiseEqualWithTheColdExpressionsWhenTeIsZero)
{
    for (double gamma : {5.0 / 3.0, 1.4, 2.0})
    {
        for (auto const& s : states)
        {
            auto const [rho, vx, vy, vz, bx, by, bz, P] = s;

            EXPECT_EQ(eosPToEtot(gamma, 0.0, rho, vx, vy, vz, bx, by, bz, P),
                      old_eosPToEtot(gamma, rho, vx, vy, vz, bx, by, bz, P));

            auto const etot = old_eosPToEtot(gamma, rho, vx, vy, vz, bx, by, bz, P);
            EXPECT_EQ(eosEtotToP(gamma, 0.0, rho, vx, vy, vz, bx, by, bz, etot),
                      old_eosEtotToP(gamma, rho, vx, vy, vz, bx, by, bz, etot));
        }
    }
}

TEST(Eos, PToEtotCarriesTheIsothermalElectronTerm)
{
    double const gamma = 5.0 / 3.0, te = 0.25;
    for (auto const& s : states)
    {
        auto const [rho, vx, vy, vz, bx, by, bz, P] = s;
        auto const v2                               = vx * vx + vy * vy + vz * vz;
        auto const b2                               = bx * bx + by * by + bz * bz;

        auto const expected
            = P / (gamma - 1.0) + 0.5 * rho * v2 + 0.5 * b2 + te * rho * std::log(rho);
        EXPECT_DOUBLE_EQ(eosPToEtot(gamma, te, rho, vx, vy, vz, bx, by, bz, P), expected);
    }
}

TEST(Eos, RoundTripWithTe)
{
    double const gamma = 5.0 / 3.0, te = 0.25;
    for (auto const& s : states)
    {
        auto const [rho, vx, vy, vz, bx, by, bz, P] = s;

        auto const etot = eosPToEtot(gamma, te, rho, vx, vy, vz, bx, by, bz, P);
        auto const P2   = eosEtotToP(gamma, te, rho, vx, vy, vz, bx, by, bz, etot);

        EXPECT_NEAR(P2, P, 1e-14 * std::max(1.0, P));
    }
}

TEST(Eos, EtotToPSubtractsTheIsothermalElectronTerm)
{
    double const gamma = 5.0 / 3.0, te = 0.25;
    for (auto const& s : states)
    {
        auto const [rho, vx, vy, vz, bx, by, bz, P] = s;

        auto const etot  = eosPToEtot(gamma, te, rho, vx, vy, vz, bx, by, bz, P);
        auto const coldP = eosEtotToP(gamma, 0.0, rho, vx, vy, vz, bx, by, bz, etot);
        auto const hotP  = eosEtotToP(gamma, te, rho, vx, vy, vz, bx, by, bz, etot);

        EXPECT_DOUBLE_EQ(coldP - (gamma - 1.0) * te * rho * std::log(rho), hotP);
    }
}

// the energy of the evolved field B1 carries the electrons as the total one does
TEST(Eos, Etot1CarriesTheSameElectronTermAsEtot)
{
    double const gamma = 5.0 / 3.0, te = 0.25;
    std::array<double, 3> const b0{0.7, -0.4, 1.1};
    for (auto const& s : states)
    {
        auto const [rho, vx, vy, vz, b1x, b1y, b1z, P] = s;

        auto const etot1 = eosPToEtot1(gamma, te, rho, vx, vy, vz, b1x, b1y, b1z, P);
        auto const etot
            = eosPToEtot(gamma, te, rho, vx, vy, vz, b1x + b0[0], b1y + b0[1], b1z + b0[2], P);
        EXPECT_NEAR(etotToEtot1(etot, b1x, b1y, b1z, b0[0], b0[1], b0[2]), etot1,
                    1e-13 * std::max(1.0, etot));
        EXPECT_NEAR(eosEtot1ToP(gamma, te, rho, vx, vy, vz, b1x, b1y, b1z, etot1), P,
                    1e-13 * std::max(1.0, std::abs(etot1)));
    }
}


// a density jump at rest, ions and electrons in balance, across a uniform normal B: a contact,
// which HLLD resolves exactly. The electron pressure must be in the speed of the contact too
TEST(Riemann, HLLDKeepsAContactAtRestWithWarmElectrons)
{
    using State        = PerIndex<double>;
    double const gamma = 5.0 / 3.0, te = 0.2, Ptot = 1.0;
    auto const side = [&](double const rho) {
        return State{rho, {0., 0., 0.}, {0.5, 0., 0.}, Ptot - te * rho, {0., 0., 0.}};
    };
    auto uL = side(1.), uR = side(3.);
    MHDEquations const equations{gamma, te};
    auto const fL = equations.compute<Direction::X>(uL);
    auto const fR = equations.compute<Direction::X>(uR);

    HLLD hlld{gamma, te};
    auto const f = hlld.solve<Direction::X>(uL, uR, fL, fR);
    EXPECT_NEAR(f.rho, 0., 1e-15);
    EXPECT_NEAR(f.P, 0., 1e-15); // the energy flux
    EXPECT_NEAR(f.V.x, Ptot + 0.5 * 0.25 - 0.25, 1e-14);
}


// the fluxes of a state equal on both sides are those of the equations: pressure Pi + te rho,
// energy (Pi gamma / (gamma - 1) + rho v^2 / 2 + te rho (ln(rho) + 1)) v + E x B1
TEST(Riemann, FluxesOfAUniformStateCarryTheElectrons)
{
    using State        = PerIndex<double>;
    double const gamma = 5.0 / 3.0, te = 0.2, rho = 2.3, Pi = 0.4;
    std::array<double, 3> const v{0.3, -0.2, 0.1}, b1{0.5, 0.2, -0.3}, b0{-0.1, 0.6, 0.4};
    auto const state = [&]() {
        return State{rho, {v[0], v[1], v[2]}, {b1[0], b1[1], b1[2]}, Pi, {b0[0], b0[1], b0[2]}};
    };
    double const v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    double const Ey = v[0] * (b0[2] + b1[2]) - v[2] * (b0[0] + b1[0]);
    double const Ez = v[1] * (b0[0] + b1[0]) - v[0] * (b0[1] + b1[1]);
    double const energy
        = (gamma / (gamma - 1.) * Pi + 0.5 * rho * v2 + te * rho * (std::log(rho) + 1.)) * v[0]
          + Ey * b1[2] - Ez * b1[1];
    double const B2       = b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2];
    double const momentum = rho * v[0] * v[0] + Pi + te * rho + 0.5 * B2 + b0[0] * b1[0]
                            + b0[1] * b1[1] + b0[2] * b1[2] - b1[0] * b1[0] - 2. * b1[0] * b0[0];

    auto const check = [&](auto solver) {
        auto uL = state(), uR = state();
        MHDEquations const equations{gamma, te};
        auto const F = equations.template compute<Direction::X>(uL);
        auto const f = solver.template solve<Direction::X>(uL, uR, F, F);
        EXPECT_NEAR(f.V.x, momentum, 1e-14);
        EXPECT_NEAR(f.P, energy, 1e-14);
    };
    check(Rusanov{gamma, te});
    check(HLL{gamma, te});
    check(HLLD{gamma, te});
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
