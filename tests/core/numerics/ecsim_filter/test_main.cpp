// The filter of ECsim and its transpose on one patch. The layout has 6 ghosts, more than the 4 of
// the fully kinetic model: every node beyond those the filter claims to read holds NaN.

#include "phare_core.hpp"
#include "simulator/simulator_def.hpp"

#include "core/numerics/ecsim/ecsim_filter.hpp"

#include "tests/core/data/vecfield/test_vecfield_fixtures.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <type_traits>


using namespace PHARE::core;


template<auto opts>
struct WideFieldOptions : PHARE::HybridFieldOptions<opts>
{
    auto static constexpr field_ghost_width = 6;
};

template<auto opts>
struct WideOptions
{
    using GridLayoutImpl = hybrid::GridLayoutImplYee<opts>;
    using FieldOptions   = decltype(opts);

    auto static constexpr field_options        = opts;
    auto static constexpr dimension            = opts.dimension;
    auto static constexpr interp_order         = opts.interp_order;
    auto static constexpr field_ghost_width    = opts.field_ghost_width;
    auto static constexpr particle_ghost_width = opts.particle_ghost_width;
};


template<typename Dim>
class EcsimFilterTest : public ::testing::Test
{
protected:
    static constexpr std::size_t dim = Dim::value;
    static constexpr WideFieldOptions<PHARE::SimOpts{dim, 1}> fieldOptions{};
    using GridLayout_t = GridLayout<WideOptions<fieldOptions>{}>;
    using Filter_t     = EcsimFilter<GridLayout_t>;

    static constexpr double nan           = std::numeric_limits<double>::quiet_NaN();
    static constexpr std::uint32_t nCells = 7;

    GridLayout_t layout{ConstArray<double, dim>(0.1), ConstArray<std::uint32_t, dim>(nCells),
                        Point<double, dim>{}};
    UsableVecField<dim> x{"x", layout, HybridQuantity::Vector::E};
    UsableVecField<dim> y{"y", layout, HybridQuantity::Vector::E};
    UsableVecField<dim> out{"out", layout, HybridQuantity::Vector::E};
    std::mt19937_64 gen{5};

    std::array<std::string, 3> const names{"two_pass", "binomial", "none"};
    std::array<int, 3> const reaches{4, 2, 1};
    std::array<double, 2> const blends{0., 0.05};

    // fn on the physical nodes and `layers` ghosts, NaN beyond
    void set(auto& vecfield, int const layers, auto&& fn)
    {
        Point<std::uint32_t, dim> grow;
        for (std::size_t d = 0; d < dim; ++d)
            grow[d] = static_cast<std::uint32_t>(layers);
        for (auto& f : vecfield)
        {
            layout.evalOnGhostBox(f, [&](auto const&... ijk) { f(ijk...) = nan; });
            layout.evalOnBiggerBox(f, grow, [&](auto const&... ijk) { f(ijk...) = fn(ijk...); });
        }
    }

    void setRandom(auto& vecfield, int const layers)
    {
        std::normal_distribution<double> normal;
        set(vecfield, layers, [&](auto const&...) { return normal(gen); });
    }

    // sum of a b, and of |a b|, on the nodes where a is not NaN
    static std::array<double, 2> dot(auto const& a, auto const& b)
    {
        std::array<double, 2> sum{};
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t i = 0; i < a[c].size(); ++i)
                if (!std::isnan(a[c].data()[i]))
                {
                    auto const product = a[c].data()[i] * b[c].data()[i];
                    sum[0] += product;
                    sum[1] += std::abs(product);
                }
        return sum;
    }

    static bool sameNodesAreSet(auto const& a, auto const& b)
    {
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t i = 0; i < a[c].size(); ++i)
                if (std::isnan(a[c].data()[i]) != std::isnan(b[c].data()[i]))
                    return false;
        return true;
    }
};

using Dims = ::testing::Types<std::integral_constant<std::size_t, 1>,
                              std::integral_constant<std::size_t, 2>,
                              std::integral_constant<std::size_t, 3>>;
TYPED_TEST_SUITE(EcsimFilterTest, Dims);


TYPED_TEST(EcsimFilterTest, readsTheGhostsItClaimsAndNoMore)
{
    using Filter_t = TestFixture::Filter_t;
    for (std::size_t n = 0; n < this->names.size(); ++n)
    {
        Filter_t const filter{this->names[n]};
        ASSERT_EQ(filter.ghosts(), this->reaches[n]);

        this->setRandom(this->x, Filter_t::particleReach); // the nodes particles read
        this->set(this->out, 0, [&](auto const&...) { return this->nan; });

        this->setRandom(this->y, filter.ghosts());
        filter.apply(this->layout, this->y.super(), this->out.super());
        EXPECT_TRUE(this->sameNodesAreSet(this->out, this->x)) << this->names[n];

        // one layer less: some of them are lost
        this->setRandom(this->y, filter.ghosts() - 1);
        filter.apply(this->layout, this->y.super(), this->out.super());
        EXPECT_FALSE(this->sameNodesAreSet(this->out, this->x)) << this->names[n];
    }
}


TYPED_TEST(EcsimFilterTest, transposeIsTheTranspose)
{
    using Filter_t = TestFixture::Filter_t;
    for (std::size_t n = 0; n < this->names.size() * this->blends.size(); ++n)
    {
        auto const& name = this->names[n % this->names.size()];
        Filter_t const filter{name, this->blends[n / this->names.size()]};
        this->setRandom(this->x, Filter_t::particleReach);
        this->setRandom(this->y, filter.ghosts());
        this->set(this->out, 0, [&](auto const&...) { return this->nan; });
        filter.apply(this->layout, this->y.super(), this->out.super());
        auto const [onParticleNodes, scale] = this->dot(this->x, this->out);

        // reads the nodes of x that are set, and gives numbers everywhere
        filter.transpose(this->layout, this->x.super());
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t i = 0; i < this->x[c].size(); ++i)
                if (filter.active())
                {
                    ASSERT_TRUE(std::isfinite(this->x[c].data()[i]));
                    // nothing beyond the ghosts F reads
                    if (std::isnan(this->y[c].data()[i]))
                    {
                        ASSERT_EQ(this->x[c].data()[i], 0.);
                    }
                }
        auto const onGrid = this->dot(this->y, this->x)[0];

        EXPECT_GT(scale, 0.);
        if (filter.active())
        {
            EXPECT_LT(std::abs(onParticleNodes - onGrid) / scale, 1e-14) << name;
        }
    }
}


// a plane wave is multiplied by the product over directions of w_0 + 2 sum_m w_m cos(m k dx)
TYPED_TEST(EcsimFilterTest, wavesAreDampedAsExpected)
{
    using Filter_t             = TestFixture::Filter_t;
    static constexpr auto dim  = TestFixture::dim;
    static constexpr auto pi   = std::numbers::pi;
    static constexpr double w1 = 9. / 32;
    static constexpr double w3 = -1. / 32;
    auto const response        = [](std::string const& name, double const blend, double const k) {
        auto const F = name == "two_pass" ? 0.5 + 2 * w1 * std::cos(k) + 2 * w3 * std::cos(3 * k)
                                                 : 0.5 + 0.5 * std::cos(k);
        return (1 - blend) * F + blend;
    };

    for (std::size_t n = 0; n < this->names.size() * this->blends.size(); ++n)
        for (std::array<double, 3> const k :
             {std::array{0., 0., 0.}, {pi / 4, 0.3, 1.1}, {pi, 0., 0.2}})
        {
            auto const& name = this->names[n % this->names.size()];
            auto const blend = this->blends[n / this->names.size()];
            Filter_t const filter{name, blend};
            if (!filter.active())
                continue;

            auto const wave = [&](auto const&... ijk) {
                std::array<std::uint32_t, dim> const node{static_cast<std::uint32_t>(ijk)...};
                double phase = 0.4;
                for (std::size_t d = 0; d < dim; ++d)
                    phase += k[d] * node[d];
                return std::cos(phase);
            };
            this->set(this->y, filter.ghosts(), wave);
            this->set(this->x, Filter_t::particleReach, wave);
            this->set(this->out, 0, [&](auto const&...) { return this->nan; });
            filter.apply(this->layout, this->y.super(), this->out.super());

            double expected = 1.;
            for (std::size_t d = 0; d < dim; ++d)
                expected *= response(name, blend, k[d]);
            for (std::size_t c = 0; c < 3; ++c)
                for (std::size_t i = 0; i < this->x[c].size(); ++i)
                    if (!std::isnan(this->x[c].data()[i]))
                    {
                        ASSERT_NEAR(this->out[c].data()[i], expected * this->x[c].data()[i], 1e-14)
                            << name;
                    }
        }
}


TEST(EcsimFilterOptions, onlyTheFullyKineticLayoutHasTheWiderGhosts)
{
    using Hybrid       = PHARE_Types<PHARE::SimOpts{2, 1}>::Hybrid::GridLayout_t;
    using FullyKinetic = PHARE_Types<PHARE::SimOpts{
        .dimension = 2, .interp_order = 1, .fully_kinetic = true}>::Hybrid::GridLayout_t;

    EXPECT_EQ(Hybrid::options.field_ghost_width, 2);
    EXPECT_EQ(FullyKinetic::options.field_ghost_width, 4);
    EXPECT_EQ(Hybrid::options.particle_ghost_width, 1);
    EXPECT_EQ(FullyKinetic::options.particle_ghost_width, 1);
    EXPECT_THROW(EcsimFilter<FullyKinetic>{"three_pass"}, std::runtime_error);
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
