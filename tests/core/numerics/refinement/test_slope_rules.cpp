#include "core/numerics/refinement/slope_rules.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <vector>

using namespace PHARE::core::refinement;

namespace
{
// five coarse values u[-2..+2] (anchor u[0]) and the expected slope
struct Row
{
    std::array<double, 5> u;
    double slope;
};

double unlimitedSlope(std::array<double, 5> const& u)
{
    return (u[3] - u[1]) / 2.;
}

// the rule's slope as the kernels ask for it, on a row of coarse mesh size `meshSize`
template<SlopeRule Rule>
double slopeOf(std::array<double, 5> const& u, double param = Rule::defaultParam,
               double meshSize = 1.)
{
    std::array<double, 2 * Rule::width + 1> line{};
    std::copy_n(u.begin() + 2 - Rule::width, line.size(), line.begin());
    return PHARE::core::refinement::slopeOf<Rule>(line, unlimitedSlope(u), param, meshSize);
}

// w3z_h written out: L, R the one-sided slopes, eps = (h / l)^2
double w3zh(std::array<double, 5> const& u, double h, double l)
{
    double const L = u[2] - u[1], R = u[3] - u[2];
    double const betaL = L * L, betaR = R * R;
    double const tau    = std::abs(betaL - betaR);
    double const eps    = (h / l) * (h / l);
    double const alphaL = 0.5 * (1. + std::pow(tau / (betaL + eps), 2));
    double const alphaR = 0.5 * (1. + std::pow(tau / (betaR + eps), 2));
    return (alphaL * L + alphaR * R) / (alphaL + alphaR);
}

double scaleOf(std::array<double, 5> const& u)
{
    return std::abs(*std::ranges::max_element(u, {}, [](double x) { return std::abs(x); }));
}

// Expected slopes computed by the offline study scripts (eps_study, mc_study, mcd_study, mp_study);
// generator:
// refinement-weno-limiter/2026-11-26-pluggable-refinement-limiters/gates/slope_numbers.py.
// Tolerance 1e-14 relative to the data: the scripts reach the slope through other round-off paths
// (one-sided weights, children differences).
template<SlopeRule Rule>
void expectTable(std::vector<Row> const& rows, double param = Rule::defaultParam)
{
    for (auto const& row : rows)
        EXPECT_NEAR(slopeOf<Rule>(row.u, param), row.slope,
                    1e-14 * std::max(std::abs(row.slope), scaleOf(row.u)))
            << "u = {" << row.u[0] << ", " << row.u[1] << ", " << row.u[2] << ", " << row.u[3]
            << ", " << row.u[4] << "}";
}

std::array<double, 5> linear(double a, double b)
{
    return {a - 2 * b, a - b, a, a + b, a + 2 * b};
}
} // namespace


TEST(SlopeRules, LinearDataGivesTheUnlimitedSlope)
{
    for (auto const& [a, b] : std::vector<std::pair<double, double>>{
             {1., 0.25}, {-3., 0.7}, {10., -2.}, {0., 1e-3}, {1e5, 3.}})
    {
        auto const u   = linear(a, b);
        auto const s   = unlimitedSlope(u);
        auto const tol = 1e-14 * std::max(std::abs(s), scaleOf(u));
        EXPECT_NEAR(slopeOf<CentralRule>(u), s, tol);
        EXPECT_NEAR(slopeOf<VanLeerRule>(u), s, tol);
        EXPECT_NEAR(slopeOf<MCRule>(u), s, tol);
        EXPECT_NEAR(slopeOf<MCGateRule>(u), s, tol);
        EXPECT_NEAR(slopeOf<MCGateRule>(u, 0.), s, tol);
        EXPECT_NEAR(slopeOf<AO5ZRule>(u), s, tol);
        EXPECT_NEAR(slopeOf<MPRule>(u), s, tol);
        for (double const h : {1e-200, 0.3, 1., 1e6})
            EXPECT_NEAR(slopeOf<W3ZHRule>(u, 1., h), s, tol);
    }
}


TEST(SlopeRules, VanLeerAndMCAreZeroAtAnExtremum)
{
    for (auto const& u : std::vector<std::array<double, 5>>{
             {0., 1., 2., 1.5, 0.}, {3., 2., 1., 1.2, 5.}, {0., 1., 1., 0., 0.}})
    {
        EXPECT_EQ(slopeOf<VanLeerRule>(u), 0.);
        EXPECT_EQ(slopeOf<MCRule>(u), 0.);
    }
}


TEST(SlopeRules, MCGateKeepsTheUnlimitedSlopeBelowTheDistanceThreshold)
{
    // D- = 0.1, D+ = 0.4: unlimited 0.25, MC 0.2; |unlimited|/4 = 0.0625 = d |u0| at d = 0.015625
    std::array<double, 5> const u{3.5, 3.9, 4., 4.4, 4.6};
    double const s = unlimitedSlope(u), mc = slopeOf<MCRule>(u);
    ASSERT_NEAR(mc, 0.2, 1e-14);
    EXPECT_EQ(slopeOf<MCGateRule>(u, 0.0625 / 4. * 1.001), s);
    EXPECT_EQ(slopeOf<MCGateRule>(u, 0.0625 / 4. * 0.999), mc);

    // extremum: MC gives 0, the open gate keeps the unlimited slope
    std::array<double, 5> const e{1., 1.1, 1.5, 1.4, 1.2};
    EXPECT_EQ(slopeOf<MCGateRule>(e, 0.05), unlimitedSlope(e));
    EXPECT_EQ(slopeOf<MCGateRule>(e, 0.0125), 0.);
}


TEST(SlopeRules, FivePointRulesAreUnlimitedOnAResolvedSine)
{
    // cell averages of sin over 64 cells per wavelength. ao5z deviates by O(h^p) through its Z
    // weights (offline: 1.8e-10 of max |s| at 64 cells); mp keeps the unlimited slope exactly,
    // extrema included.
    std::size_t constexpr n = 64;
    double const h          = 2. * std::numbers::pi / n;
    auto const average      = [&](long i) {
        double const x = (static_cast<double>(i) + 0.5) * h;
        return (std::cos(x - h / 2.) - std::cos(x + h / 2.)) / h;
    };
    double maxSlope = 0.;
    std::vector<std::array<double, 5>> lines;
    for (std::size_t i = 0; i < n; ++i)
    {
        std::array<double, 5> u{};
        for (long o = -2; o <= 2; ++o)
            u[static_cast<std::size_t>(o + 2)] = average(static_cast<long>(i) + o);
        maxSlope = std::max(maxSlope, std::abs(unlimitedSlope(u)));
        lines.push_back(u);
    }
    for (auto const& u : lines)
    {
        EXPECT_NEAR(slopeOf<AO5ZRule>(u), unlimitedSlope(u), 1e-9 * maxSlope);
        EXPECT_NEAR(slopeOf<MPRule>(u), unlimitedSlope(u), 1e-13 * maxSlope);
    }
}


TEST(SlopeRules, FivePointRulesLimitAStep)
{
    for (auto const& u :
         std::vector<std::array<double, 5>>{{0., 0., 0., 1., 1.}, {0., 0., 1., 1., 1.}})
    {
        EXPECT_LT(std::abs(slopeOf<AO5ZRule>(u)), 1e-6 * std::abs(unlimitedSlope(u)));
        EXPECT_EQ(slopeOf<MPRule>(u), 0.);
    }
}


TEST(SlopeRules, MinMod4)
{
    EXPECT_EQ(minmod4(1., 2.), 1.);
    EXPECT_EQ(minmod4(-1., -2.), -1.);
    EXPECT_EQ(minmod4(1., 5.), 0.); // 4a - b < 0
    EXPECT_EQ(minmod4(1., -1.), 0.);
    EXPECT_EQ(minmod4(0., 0.), 0.);
    EXPECT_EQ(minmod4(1., 0.5), 0.5);
    EXPECT_DOUBLE_EQ(minmod4(1., 0.3), 0.2); // 4b - a
}


TEST(SlopeRules, VanLeerMatchesTheOfflineScripts)
{
    expectTable<VanLeerRule>({
        {{0.29999999999999999, 1, 1.25, 2, 2.2000000000000002}, 0.375},
        {{2, 1.7, 1, 0.90000000000000002, 0.20000000000000001}, -0.17499999999999996},
        {{1, 1.1000000000000001, 1.5, 1.3999999999999999, 1.2}, 0},
        {{0.10000000000000001, 0.20000000000000001, 0.40000000000000002, 1.5, 3},
         0.33846153846153848},
        {{5, 4, 3.8999999999999999, 3.8500000000000001, 1}, -0.066666666666666527},
        {{-1, -0.5, 0.25, 0.29999999999999999, 2}, 0.093749999999999972},
        {{1, 1, 1, 2, 2}, 0},
        {{0.20000000000000001, -0.29999999999999999, 0.69999999999999996, 0.75,
          -1.1000000000000001},
         0.095238095238095316},
        {{3.5, 3.8999999999999999, 4, 4.4000000000000004, 4.5999999999999996}, 0.16000000000000014},
    });
}

TEST(SlopeRules, MCMatchesTheOfflineScripts)
{
    expectTable<MCRule>({
        {{0.29999999999999999, 1, 1.25, 2, 2.2000000000000002}, 0.5},
        {{2, 1.7, 1, 0.90000000000000002, 0.20000000000000001}, -0.19999999999999996},
        {{1, 1.1000000000000001, 1.5, 1.3999999999999999, 1.2}, 0},
        {{0.10000000000000001, 0.20000000000000001, 0.40000000000000002, 1.5, 3},
         0.40000000000000002},
        {{5, 4, 3.8999999999999999, 3.8500000000000001, 1}, -0.074999999999999956},
        {{-1, -0.5, 0.25, 0.29999999999999999, 2}, 0.099999999999999978},
        {{1, 1, 1, 2, 2}, 0},
        {{0.20000000000000001, -0.29999999999999999, 0.69999999999999996, 0.75,
          -1.1000000000000001},
         0.10000000000000009},
        {{3.5, 3.8999999999999999, 4, 4.4000000000000004, 4.5999999999999996}, 0.20000000000000018},
    });
}

TEST(SlopeRules, MCGateMatchesTheOfflineScripts)
{
    expectTable<MCGateRule>(
        {
            {{0.29999999999999999, 1, 1.25, 2, 2.2000000000000002}, 0.5},
            {{2, 1.7, 1, 0.90000000000000002, 0.20000000000000001}, -0.19999999999999996},
            {{1, 1.1000000000000001, 1.5, 1.3999999999999999, 1.2}, 0.14999999999999991},
            {{0.10000000000000001, 0.20000000000000001, 0.40000000000000002, 1.5, 3},
             0.40000000000000002},
            {{5, 4, 3.8999999999999999, 3.8500000000000001, 1}, -0.074999999999999956},
            {{-1, -0.5, 0.25, 0.29999999999999999, 2}, 0.099999999999999978},
            {{1, 1, 1, 2, 2}, 0},
            {{0.20000000000000001, -0.29999999999999999, 0.69999999999999996, 0.75,
              -1.1000000000000001},
             0.10000000000000009},
            {{3.5, 3.8999999999999999, 4, 4.4000000000000004, 4.5999999999999996},
             0.25000000000000022},
        },
        0.05);
    expectTable<MCGateRule>(
        {
            {{0.29999999999999999, 1, 1.25, 2, 2.2000000000000002}, 0.5},
            {{2, 1.7, 1, 0.90000000000000002, 0.20000000000000001}, -0.19999999999999996},
            {{1, 1.1000000000000001, 1.5, 1.3999999999999999, 1.2}, 0},
            {{0.10000000000000001, 0.20000000000000001, 0.40000000000000002, 1.5, 3},
             0.40000000000000002},
            {{5, 4, 3.8999999999999999, 3.8500000000000001, 1}, -0.074999999999999956},
            {{-1, -0.5, 0.25, 0.29999999999999999, 2}, 0.099999999999999978},
            {{1, 1, 1, 2, 2}, 0},
            {{0.20000000000000001, -0.29999999999999999, 0.69999999999999996, 0.75,
              -1.1000000000000001},
             0.10000000000000009},
            {{3.5, 3.8999999999999999, 4, 4.4000000000000004, 4.5999999999999996},
             0.20000000000000018},
        },
        0.0125);
}

TEST(SlopeRules, AO5ZMatchesTheOfflineScripts)
{
    expectTable<AO5ZRule>({
        {{0.29999999999999999, 1, 1.25, 2, 2.2000000000000002}, 0.42931255432315335},
        {{2, 1.7, 1, 0.90000000000000002, 0.20000000000000001}, -0.38930106592466296},
        {{1, 1.1000000000000001, 1.5, 1.3999999999999999, 1.2}, -0.037684797072576291},
        {{0.10000000000000001, 0.20000000000000001, 0.40000000000000002, 1.5, 3},
         0.3217450419445913},
        {{5, 4, 3.8999999999999999, 3.8500000000000001, 1}, -0.074978261940912963},
        {{-1, -0.5, 0.25, 0.29999999999999999, 2}, 0.43828485406891454},
        {{1, 1, 1, 2, 2}, 6.1312704275976737e-56},
        {{0.20000000000000001, -0.29999999999999999, 0.69999999999999996, 0.75,
          -1.1000000000000001},
         0.52456389221704369},
        {{3.5, 3.8999999999999999, 4, 4.4000000000000004, 4.5999999999999996}, 0.24011438977919439},
    });
}

TEST(SlopeRules, MPMatchesTheOfflineScripts)
{
    expectTable<MPRule>(
        {
            {{0.29999999999999999, 1, 1.25, 2, 2.2000000000000002}, 0.5},
            {{2, 1.7, 1, 0.90000000000000002, 0.20000000000000001}, -0.39999999999999991},
            {{1, 1.1000000000000001, 1.5, 1.3999999999999999, 1.2}, 0},
            {{0.10000000000000001, 0.20000000000000001, 0.40000000000000002, 1.5, 3},
             0.64999999999999991},
            {{5, 4, 3.8999999999999999, 3.8500000000000001, 1}, -0.074999999999999289},
            {{-1, -0.5, 0.25, 0.29999999999999999, 2}, 0.19999999999999996},
            {{1, 1, 1, 2, 2}, 0},
            {{0.20000000000000001, -0.29999999999999999, 0.69999999999999996, 0.75,
              -1.1000000000000001},
             0.52499999999999991},
            {{3.5, 3.8999999999999999, 4, 4.4000000000000004, 4.5999999999999996}, 0.25},
        },
        3. / 8.);
    expectTable<MPRule>(
        {
            {{0.29999999999999999, 1, 1.25, 2, 2.2000000000000002}, 0.5},
            {{2, 1.7, 1, 0.90000000000000002, 0.20000000000000001}, -0.39999999999999991},
            {{1, 1.1000000000000001, 1.5, 1.3999999999999999, 1.2}, 0},
            {{0.10000000000000001, 0.20000000000000001, 0.40000000000000002, 1.5, 3},
             0.64999999999999991},
            {{5, 4, 3.8999999999999999, 3.8500000000000001, 1}, -0.074999999999999289},
            {{-1, -0.5, 0.25, 0.29999999999999999, 2}, 0.19999999999999996},
            {{1, 1, 1, 2, 2}, 0},
            {{0.20000000000000001, -0.29999999999999999, 0.69999999999999996, 0.75,
              -1.1000000000000001},
             0.40625},
            {{3.5, 3.8999999999999999, 4, 4.4000000000000004, 4.5999999999999996}, 0.25},
        },
        3. / 32.);
}


TEST(SlopeRules, W3ZHMatchesTheFormula)
{
    // L = 1, R = 2: beta = 1, 4, tau = 3.
    // h = 0.5, l = 1: eps = 0.25, alphaL = (1 + 2.4^2) / 2 = 3.38, alphaR = (1 + (3 / 4.25)^2) / 2,
    // s = (3.38 + 2 alphaR) / (3.38 + alphaR)
    std::array<double, 5> const u{-7., 0., 1., 3., 11.};
    EXPECT_NEAR(slopeOf<W3ZHRule>(u, 1., 0.5), 1.1814266081185263, 1e-15);
    // only h / l counts
    EXPECT_NEAR(slopeOf<W3ZHRule>(u, 4., 2.), 1.1814266081185263, 1e-15);
    // l = 0.25: eps = 4, alphaL = 0.68, alphaR = 0.5703125, s = 1.820625 / 1.2503125
    EXPECT_NEAR(slopeOf<W3ZHRule>(u, 0.25, 0.5), 1.820625 / 1.2503125, 1e-15);
    // the default length is 1
    EXPECT_EQ(W3ZHRule::defaultParam, 1.);
    EXPECT_EQ(slopeOf<W3ZHRule>(u, W3ZHRule::defaultParam, 0.5), slopeOf<W3ZHRule>(u, 1., 0.5));

    // L = -2, R = -0.5, h = 0.3
    EXPECT_NEAR(slopeOf<W3ZHRule>({0., 3., 1., 0.5, 0.}, 1., 0.3), -0.5221785576181124, 1e-15);

    // generic rows, mesh sizes and lengths against the formula; the outer values are not read
    for (auto const& row : std::vector<std::array<double, 5>>{{9., 1., 1.25, 2., 9.},
                                                              {9., 1.7, 1., 0.9, -9.},
                                                              {0., 1.1, 1.5, 1.4, 0.},
                                                              {0., 0.2, 0.4, 1.5, 0.},
                                                              {0., -0.5, 0.25, 0.3, 0.},
                                                              {0., -0.3, 0.7, 0.75, 0.},
                                                              {0., 1e3, 1e3 + 1., 1e3 + 5., 0.}})
        for (double const h : {0.01, 0.3, 0.7, 1.9})
            for (double const l : {0.1, 1., 7.})
            {
                double const expected = w3zh(row, h, l);
                EXPECT_NEAR(slopeOf<W3ZHRule>(row, l, h), expected, 1e-14 * std::abs(expected))
                    << "h " << h << " l " << l;
                // a convex combination of the one-sided slopes
                double const L = row[2] - row[1], R = row[3] - row[2];
                EXPECT_GE(slopeOf<W3ZHRule>(row, l, h), std::min(L, R));
                EXPECT_LE(slopeOf<W3ZHRule>(row, l, h), std::max(L, R));
            }
}


TEST(SlopeRules, W3ZHIsCentralWhenTheJumpsAreFarBelowTheThreshold)
{
    // eps = (h / l)^2 = 1e12 against beta <= 4: both weights are 1/2 to 1e-23
    for (auto const& u : std::vector<std::array<double, 5>>{
             {0., 0., 1., 3., 0.}, {0., 1.1, 1.5, 1.4, 0.}, {0., 1., 1., 3., 0.}})
    {
        EXPECT_NEAR(slopeOf<W3ZHRule>(u, 1., 1e6), unlimitedSlope(u), 1e-15);
        EXPECT_NEAR(slopeOf<W3ZHRule>(u, 1e-6, 1.), unlimitedSlope(u), 1e-15);
    }
}


TEST(SlopeRules, W3ZHWithoutThresholdTakesTheSmallerJumpSide)
{
    // h = 0: eps is at its floor, DBL_MIN
    // a flat side: its weight overflows and the slope is that side's, 0, exactly
    EXPECT_EQ(slopeOf<W3ZHRule>({0., 1., 1., 3., 0.}, 1., 0.), 0.);
    EXPECT_EQ(slopeOf<W3ZHRule>({0., -4., 1., 1., 0.}, 1., 0.), 0.);
    // a step between the anchor and a neighbour of 5 cells: no slope
    EXPECT_EQ(slopeOf<W3ZHRule>({0., 0., 0., 1., 1.}, 1., 0.), 0.);
    EXPECT_EQ(slopeOf<W3ZHRule>({0., 0., 1., 1., 1.}, 1., 0.), 0.);
    // flat data
    EXPECT_EQ(slopeOf<W3ZHRule>({2., 2., 2., 2., 2.}, 1., 0.), 0.);
    EXPECT_EQ(slopeOf<W3ZHRule>({0., 0., 0., 0., 0.}, 1., 0.), 0.);
    // equal jumps: tau = 0, the common slope
    EXPECT_EQ(slopeOf<W3ZHRule>({0., 1., 1.5, 2., 0.}, 1., 0.), 0.5);

    // one-sided data, L = 1e-3 against R = 1: alphaL ~ 5e11, alphaR ~ 1, the slope is L to
    // (R - L) alphaR / alphaL = 2e-12, and the formula with eps = 0 gives the same number
    std::array<double, 5> const oneSided{0., 1., 1.001, 2.001, 0.};
    EXPECT_NEAR(slopeOf<W3ZHRule>(oneSided, 1., 0.), 0.0010000000019978919, 1e-17);
    EXPECT_NEAR(slopeOf<W3ZHRule>(oneSided, 1., 0.), w3zh(oneSided, 0., 1.), 1e-17);
    // a mesh size so small that (h / l)^2 underflows is the same limit
    EXPECT_EQ(slopeOf<W3ZHRule>(oneSided, 1., 1e-170), slopeOf<W3ZHRule>(oneSided, 1., 0.));
    EXPECT_EQ(slopeOf<W3ZHRule>({0., 1., 1., 3., 0.}, 1., 1e-170), 0.);
}


TEST(SlopeRules, OnlyW3ZHDependsOnTheMeshSize)
{
    static_assert(W3ZHRule::usesMeshSize);
    static_assert(!CentralRule::usesMeshSize and !VanLeerRule::usesMeshSize
                  and !MCRule::usesMeshSize and !MCGateRule::usesMeshSize
                  and !AO5ZRule::usesMeshSize and !MPRule::usesMeshSize);

    auto const sameForEveryMeshSize = [](auto rule, std::array<double, 5> const& u) {
        using Rule = decltype(rule);
        for (double const param : {Rule::defaultParam, 0.3})
            for (double const h : {0., 1e-300, 0.3, 1.9, 1e9, std::nan("")})
                EXPECT_EQ(slopeOf<Rule>(u, param, h), slopeOf<Rule>(u, param, 1.));
    };

    for (auto const& u : std::vector<std::array<double, 5>>{{0.3, 1., 1.25, 2., 2.2},
                                                            {2., 1.7, 1., 0.9, 0.2},
                                                            {1., 1.1, 1.5, 1.4, 1.2},
                                                            {0.1, 0.2, 0.4, 1.5, 3.},
                                                            {-1., -0.5, 0.25, 0.3, 2.},
                                                            {1., 1., 1., 2., 2.}})
    {
        sameForEveryMeshSize(CentralRule{}, u);
        sameForEveryMeshSize(VanLeerRule{}, u);
        sameForEveryMeshSize(MCRule{}, u);
        sameForEveryMeshSize(MCGateRule{}, u);
        sameForEveryMeshSize(AO5ZRule{}, u);
        sameForEveryMeshSize(MPRule{}, u);
    }

    std::array<double, 5> const u{0., 0., 1., 3., 0.};
    EXPECT_GT(std::abs(slopeOf<W3ZHRule>(u, 1., 0.3) - slopeOf<W3ZHRule>(u, 1., 1.9)), 0.1);
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
