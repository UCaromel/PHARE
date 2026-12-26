// The ECsim deposits on one patch, without communications. The expected values are sums over the
// particles with hat functions written here, not the weights of the interpolator. Every field node
// the particles of the patch must not reach holds NaN.

#include "phare_core.hpp"
#include "simulator/simulator_def.hpp"

#include "core/data/particles/particle_array.hpp"
#include "core/numerics/ecsim/ecsim_interpolator.hpp"
#include "core/numerics/ecsim/mass_matrix.hpp"
#include "core/numerics/pusher/boris.hpp"

#include "tests/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>


using namespace PHARE::core;


template<typename Dim>
class EcsimDeposit : public ::testing::Test
{
protected:
    static constexpr std::size_t dim = Dim::value;
    using GridLayout_t               = PHARE_Types<PHARE::SimOpts{dim, 1}>::Hybrid::GridLayout_t;
    using ParticleArray_t            = ParticleArray<dim>;
    using MassMatrix_t               = MassMatrix<GridLayout_t>;

    static constexpr std::uint32_t nCells = 6;
    static constexpr double charge        = -1.3;
    static constexpr double beta          = -0.7; // q dt / (2 m)

    GridLayout_t layout{ConstArray<double, dim>(0.1), ConstArray<std::uint32_t, dim>(nCells),
                        Point<double, dim>{}};
    UsableVecField<dim> E{"E", layout, HybridQuantity::Vector::E};
    UsableVecField<dim> B{"B", layout, HybridQuantity::Vector::B};
    UsableVecField<dim> J{"J", layout, HybridQuantity::Vector::J};
    UsableVecField<dim> Y{"Y", layout, HybridQuantity::Vector::J};
    ParticleArray_t particles{grow(layout.AMRBox(), 1)};
    std::mt19937_64 gen{11};

    EcsimDeposit()
    {
        std::normal_distribution<double> normal;
        for (auto* vecfield : {&E, &B})
            for (auto& f : *vecfield)
            {
                layout.evalOnGhostBox(f, [&](auto const&... ijk) {
                    f(ijk...) = std::numeric_limits<double>::quiet_NaN();
                });
                layout.evalOnBiggerBox(f, ConstPoint_(1),
                                       [&](auto const&... ijk) { f(ijk...) = normal(gen); });
            }
        zero_(J);

        // everywhere in the patch, and on its very edges
        std::uniform_int_distribution<int> cell{0, nCells - 1};
        std::uniform_real_distribution<double> unit{0., 1.};
        for (std::size_t p = 0; p < 400; ++p)
        {
            Particle<dim> particle;
            particle.weight = 0.5 + unit(gen);
            for (std::size_t d = 0; d < dim; ++d)
            {
                particle.iCell[d] = p % 4 == 0 ? 0 : p % 4 == 1 ? int{nCells} - 1 : cell(gen);
                particle.delta[d] = p % 8 == 0 ? 0. : p % 8 == 1 ? 1. - 1e-16 : unit(gen);
            }
            for (auto& v : particle.v)
                v = normal(gen);
            particles.push_back(particle);
        }
    }

    static auto ConstPoint_(std::uint32_t const value)
    {
        Point<std::uint32_t, dim> p;
        for (std::size_t d = 0; d < dim; ++d)
            p[d] = value;
        return p;
    }

    void zero_(auto& vecfield)
    {
        for (auto& f : vecfield)
            layout.evalOnGhostBox(f, [&](auto const&... ijk) { f(ijk...) = 0.; });
    }

    // product of hats of one cell half width, between a particle and a node of f
    double hat(auto const& f, Particle<dim> const& particle, auto const... ijk) const
    {
        auto const centering = layout.centering(f);
        auto const node = layout.localToAMR(Point{static_cast<std::uint32_t>(ijk)...}.as_signed());
        double product  = 1.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            auto const half     = centering[d] == QtyCentering::dual ? 0.5 : 0.;
            auto const distance = (particle.iCell[d] - node[d]) + (particle.delta[d] - half);
            product *= std::max(0., 1. - std::abs(distance));
        }
        return product;
    }

    std::array<double, 3> gather(auto const& vecfield, Particle<dim> const& particle) const
    {
        std::array<double, 3> value{};
        for (std::size_t c = 0; c < 3; ++c)
            layout.evalOnBiggerBox(vecfield[c], ConstPoint_(1), [&](auto const&... ijk) {
                value[c] += hat(vecfield[c], particle, ijk...) * vecfield[c](ijk...);
            });
        return value;
    }

    // sum over the particles of charge W S u(particle), on all nodes
    void depositByHand(auto& vecfield, auto&& u) const
    {
        for (auto const& particle : particles)
        {
            std::array<double, 3> const up = u(particle);
            for (std::size_t c = 0; c < 3; ++c)
                layout.evalOnGhostBox(vecfield[c], [&](auto const&... ijk) {
                    vecfield[c](ijk...)
                        += charge * particle.weight * hat(vecfield[c], particle, ijk...) * up[c];
                });
        }
    }

    static std::array<double, 3> times(std::array<std::array<double, 3>, 3> const& m,
                                       std::array<double, 3> const& v)
    {
        std::array<double, 3> r{};
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
                r[a] += m[a][b] * v[b];
        return r;
    }

    void expectClose(auto const& actual, auto const& expected, double const tolerance) const
    {
        for (std::size_t c = 0; c < 3; ++c)
        {
            double scale = 0., worst = 0.;
            layout.evalOnGhostBox(actual[c], [&](auto const&... ijk) {
                ASSERT_TRUE(std::isfinite(actual[c](ijk...)));
                scale = std::max(scale, std::abs(expected[c](ijk...)));
                worst = std::max(worst, std::abs(actual[c](ijk...) - expected[c](ijk...)));
            });
            EXPECT_GT(scale, 0.);
            EXPECT_LT(worst / scale, tolerance) << "component " << c;
        }
    }
};

using Dims = ::testing::Types<std::integral_constant<std::size_t, 1>,
                              std::integral_constant<std::size_t, 2>>;
TYPED_TEST_SUITE(EcsimDeposit, Dims);


TYPED_TEST(EcsimDeposit, matrixTimesFieldIsTheSumOverParticles)
{
    typename TestFixture::MassMatrix_t mass{this->layout};
    mass.zero();
    mass.accumulate(this->particles, this->layout, this->B.super(), this->J.super(), this->charge,
                    this->beta);
    mass.apply(this->E.super(), this->Y.super());

    UsableVecField<TestFixture::dim> expected{"J", this->layout, HybridQuantity::Vector::J};

    this->zero_(expected);
    this->depositByHand(expected, [&](auto const& particle) {
        auto u = this->gather(this->E, particle);
        for (auto& e : u)
            e *= this->beta;
        return this->times(ecsimRotation(this->gather(this->B, particle), this->beta), u);
    });
    this->expectClose(this->Y, expected, 1e-13);

    this->zero_(expected);
    this->depositByHand(expected, [&](auto const& particle) {
        return this->times(ecsimRotation(this->gather(this->B, particle), this->beta), particle.v);
    });
    this->expectClose(this->J, expected, 1e-13);
}


TYPED_TEST(EcsimDeposit, depositIsTheTransposeOfTheGather)
{
    using GridLayout_t = TestFixture::GridLayout_t;

    // without B, alpha = 1 and Jhat is the deposit of the velocities
    this->zero_(this->B);
    typename TestFixture::MassMatrix_t mass{this->layout};
    mass.zero();
    mass.accumulate(this->particles, this->layout, this->B.super(), this->J.super(), this->charge,
                    this->beta);

    double onNodes = 0., onParticles = 0., scale = 0.;
    for (std::size_t c = 0; c < 3; ++c)
        this->layout.evalOnBiggerBox(this->E[c], this->ConstPoint_(1), [&](auto const&... ijk) {
            onNodes += this->E[c](ijk...) * this->J[c](ijk...);
            scale += std::abs(this->E[c](ijk...) * this->J[c](ijk...));
        });

    typename TestFixture::MassMatrix_t::Interpolator_t interpolator;
    for (auto const& particle : this->particles)
    {
        interpolator.locate(particle, this->layout);
        auto const e = interpolator.template gatherE<GridLayout_t>(this->E);
        for (std::size_t c = 0; c < 3; ++c)
            onParticles += this->charge * particle.weight * particle.v[c] * e[c];
    }
    EXPECT_LT(std::abs(onNodes - onParticles) / scale, 1e-14);
}


// the velocity after a step is 2 alpha (v + beta E) - v: the pusher must give the same
TYPED_TEST(EcsimDeposit, theMeanVelocityIsTheOneOfTheBorisPusher)
{
    for (auto particle : this->particles)
    {
        auto const e = this->gather(this->E, particle);
        auto const b = this->gather(this->B, particle);
        auto u       = particle.v;
        for (std::size_t c = 0; c < 3; ++c)
            u[c] += this->beta * e[c];
        auto const mean = this->times(ecsimRotation(b, this->beta), u);
        auto const v    = particle.v;

        borisAccelerate(particle, std::make_tuple(e, b), this->beta);
        for (std::size_t c = 0; c < 3; ++c)
            EXPECT_NEAR(particle.v[c], 2 * mean[c] - v[c], 1e-13);
    }
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
