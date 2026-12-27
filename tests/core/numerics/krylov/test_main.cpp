#include "core/numerics/krylov/conjugate_gradient.hpp"
#include "core/numerics/krylov/gmres.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>


using namespace PHARE::core;
using Vector = std::vector<double>;


// a dense matrix that is not symmetric, with a positive symmetric part, as the ECsim one
struct Dense
{
    explicit Dense(std::size_t const size, double const spread)
        : n{size}
        , a(size * size)
    {
        std::mt19937_64 gen{7};
        std::normal_distribution<double> normal;
        Vector g(n * n);
        for (auto& e : g)
            e = normal(gen) * spread / std::sqrt(n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                a[i * n + j] = i == j;
                for (std::size_t k = 0; k < n; ++k)
                    a[i * n + j] += g[k * n + i] * g[k * n + j]; // symmetric, positive
                a[i * n + j] += g[i * n + j] - g[j * n + i];     // antisymmetric
            }
    }

    Vector operator*(Vector const& x) const
    {
        Vector y(n, 0.);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                y[i] += a[i * n + j] * x[j];
        return y;
    }

    // gaussian elimination with partial pivoting
    Vector solve(Vector b) const
    {
        auto m = a;
        for (std::size_t c = 0; c < n; ++c)
        {
            std::size_t pivot = c;
            for (std::size_t i = c + 1; i < n; ++i)
                if (std::abs(m[i * n + c]) > std::abs(m[pivot * n + c]))
                    pivot = i;
            for (std::size_t j = 0; j < n; ++j)
                std::swap(m[c * n + j], m[pivot * n + j]);
            std::swap(b[c], b[pivot]);
            for (std::size_t i = c + 1; i < n; ++i)
            {
                auto const f = m[i * n + c] / m[c * n + c];
                for (std::size_t j = c; j < n; ++j)
                    m[i * n + j] -= f * m[c * n + j];
                b[i] -= f * b[c];
            }
        }
        for (std::size_t i = n; i-- > 0;)
        {
            for (std::size_t j = i + 1; j < n; ++j)
                b[i] -= m[i * n + j] * b[j];
            b[i] /= m[i * n + i];
        }
        return b;
    }

    std::size_t n;
    Vector a;
};


Vector randomVector(std::size_t const n, int const seed)
{
    std::mt19937_64 gen{static_cast<std::uint64_t>(seed)};
    std::normal_distribution<double> normal;
    Vector v(n);
    for (auto& e : v)
        e = normal(gen);
    return v;
}

double maxDifference(Vector const& a, Vector const& b)
{
    double worst = 0., scale = 0.;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        worst = std::max(worst, std::abs(a[i] - b[i]));
        scale = std::max(scale, std::abs(b[i]));
    }
    return worst / scale;
}


class GmresTest : public ::testing::TestWithParam<std::size_t>
{
};

TEST_P(GmresTest, agreesWithADenseSolve)
{
    std::size_t constexpr n = 80;
    Dense const A{n, 2.};
    auto const b        = randomVector(n, 1);
    auto const expected = A.solve(b);

    Gmres gmres{/*restart=*/GetParam(), /*maxIterations=*/2000};
    WeightedDot dot{Vector(n, 1.)};
    auto x            = randomVector(n, 2); // a bad first guess
    auto const report = gmres.solve([&](auto const& in, auto& out) { out = A * in; }, dot, b, x,
                                    /*tolerance=*/1e-14);

    EXPECT_TRUE(report.converged);
    EXPECT_LT(maxDifference(x, expected), 1e-13);

    auto residual = A * x;
    axpy(-1., b, residual);
    EXPECT_LT(std::sqrt(dot(residual, residual) / dot(b, b)), 1e-13);
}

INSTANTIATE_TEST_SUITE_P(Restarts, GmresTest, ::testing::Values(10, 30, 100));


TEST(Gmres, unknownsStoredTwiceCountOnce)
{
    // the last 10 unknowns are stored twice, as the nodes shared by two patches
    std::size_t constexpr n = 40, copies = 10;
    Dense const A{n, 1.};
    auto const b = randomVector(n, 3);

    auto const spread = [&](Vector const& v) {
        auto w = v;
        w.insert(w.end(), v.end() - copies, v.end());
        return w;
    };
    Vector weights(n + copies, 1.);
    std::fill(weights.end() - 2 * copies, weights.end(), 0.5);

    auto const applied
        = [&](auto const& in, auto& out) { out = spread(A * Vector(in.begin(), in.begin() + n)); };

    Gmres gmres{30, 500};
    WeightedDot once{Vector(n, 1.)}, twice{weights};
    Vector x(n, 0.), y(n + copies, 0.);
    auto const one
        = gmres.solve([&](auto const& in, auto& out) { out = A * in; }, once, b, x, 1e-13);
    auto const two = gmres.solve(applied, twice, spread(b), y, 1e-13);

    EXPECT_EQ(one.iterations, two.iterations);
    EXPECT_LT(maxDifference(y, spread(x)), 1e-13);
    for (std::size_t i = 0; i < copies; ++i)
        EXPECT_EQ(y[n - copies + i], y[n + i]); // bitwise
}


TEST(Gmres, zeroRightHandSideAndIterationLimit)
{
    std::size_t constexpr n = 30;
    Dense const A{n, 3.};
    auto const apply = [&](auto const& in, auto& out) { out = A * in; };
    WeightedDot dot{Vector(n, 1.)};
    Gmres gmres{5, 3};

    auto x = randomVector(n, 4);
    EXPECT_TRUE(gmres.solve(apply, dot, Vector(n, 0.), x, 1e-12).converged);
    EXPECT_EQ(x, Vector(n, 0.));

    auto const report = gmres.solve(apply, dot, randomVector(n, 5), x, 1e-14);
    EXPECT_FALSE(report.converged);
    EXPECT_EQ(report.iterations, 3u);
}


TEST(ConjugateGradient, solvesAPeriodicLaplacian)
{
    std::size_t constexpr n = 64;
    auto const apply        = [&](auto const& in, auto& out) {
        for (std::size_t i = 0; i < n; ++i)
            out[i] = 2 * in[i] - in[(i + 1) % n] - in[(i + n - 1) % n];
    };

    auto expected = randomVector(n, 6);
    double mean   = 0.;
    for (auto const e : expected)
        mean += e / n;
    for (auto& e : expected)
        e -= mean;
    Vector b(n), x;
    apply(expected, b);

    WeightedDot dot{Vector(n, 1.)};
    auto const report = conjugateGradient(apply, dot, b, x, 1e-13, 200);
    EXPECT_TRUE(report.converged);
    EXPECT_LT(maxDifference(x, expected), 1e-11);

    EXPECT_EQ(conjugateGradient(apply, dot, b, x, 1e-13, 3).iterations, 3u);
}


TEST(ConjugateGradient, stopsQuietlyInTheKernelAndThrowsOnValuesNotFinite)
{
    std::size_t constexpr n = 16;
    auto const laplacian    = [&](auto const& in, auto& out) {
        for (std::size_t i = 0; i < n; ++i)
            out[i] = 2 * in[i] - in[(i + 1) % n] - in[(i + n - 1) % n];
    };
    WeightedDot dot{Vector(n, 1.)};
    Vector x;

    // what a uniform charge leaves once its mean is removed: round-off, the same everywhere
    auto const report = conjugateGradient(laplacian, dot, Vector(n, 1e-17), x, 1e-13, 10);
    EXPECT_FALSE(report.converged);
    EXPECT_EQ(report.iterations, 1u);
    EXPECT_EQ(x, Vector(n, 0.));

    auto const nan = std::numeric_limits<double>::quiet_NaN();
    auto const inf = std::numeric_limits<double>::infinity();
    auto const b   = randomVector(n, 7);
    for (auto const bad : {nan, inf, -inf})
    {
        auto const broken = [&](auto const& in, auto& out) {
            laplacian(in, out);
            out[3] = bad;
        };
        EXPECT_THROW(conjugateGradient(broken, dot, b, x, 1e-13, 10), std::runtime_error);

        auto wrong = b;
        wrong[5]   = bad;
        EXPECT_THROW(conjugateGradient(laplacian, dot, wrong, x, 1e-13, 10), std::runtime_error);
    }
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
