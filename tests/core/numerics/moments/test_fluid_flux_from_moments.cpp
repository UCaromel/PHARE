#include "core/numerics/moments/fluid_flux_from_moments.hpp"
#include "core/utilities/meta/for_N.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <random>

/*
 * The fluxes a hybrid level hands back to the MHD level, with the magnetic field split into the
 * external B0 and the evolved B1, against the same field held all in B1:
 * - mass and energy without the Poynting flux do not see the split;
 * - the momentum fluxes differ by the stress of B0 alone, T(B0) = B0^2 / 2 I - B0 B0, and the
 *   Poynting fluxes by (E x B0)_d.
 */

using namespace PHARE::core;
using Vec = std::array<double, 3>;

namespace
{
double constexpr gamma_    = 5. / 3.;
double constexpr tolerance = 1e-13; // values of order 10

struct Draw
{
    std::mt19937_64 generator{2026};
    std::uniform_real_distribution<double> uniform{-2., 2.};

    double operator()() { return uniform(generator); }
    Vec vec() { return {(*this)(), (*this)(), (*this)()}; }

    HybridFluidPoint point()
    {
        HybridFluidPoint p;
        p.rho      = 3. + (*this)();
        p.massFlux = vec();
        p.momentumFlux
            = {9. + (*this)(), (*this)(), (*this)(), 9. + (*this)(), (*this)(), 9. + (*this)()};
        p.ne         = 3. + (*this)();
        p.nHall      = p.ne;
        p.chargeFlux = vec();
        p.B1         = vec();
        p.J          = vec();
        p.Pe         = 3. + (*this)();
        return p;
    }
};

Vec sum(Vec const& a, Vec const& b)
{
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

double stress(Vec const& B, std::size_t const d, std::size_t const j)
{
    double const B2 = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
    return (j == d ? 0.5 * B2 : 0.) - B[d] * B[j];
}
} // namespace


TEST(FluidFluxFromMoments, TheSplitDropsTheStressOfTheExternalFieldAlone)
{
    Draw draw;
    for (int n = 0; n < 100; ++n)
    {
        auto split = draw.point();
        split.B0   = draw.vec();
        auto total = split;
        total.B1   = split.B();
        total.B0.reset();
        EXPECT_EQ(total.B1, sum(*split.B0, split.B1));

        for_N<3>([&](auto const direction) {
            constexpr std::size_t d = direction;
            auto const fSplit       = fluidFluxFromMoments<d>(split, gamma_);
            auto const fTotal       = fluidFluxFromMoments<d>(total, gamma_);

            EXPECT_EQ(fSplit.mass, fTotal.mass);
            EXPECT_EQ(fSplit.energy(), fTotal.energy());
            for (std::size_t j = 0; j < 3; ++j)
                EXPECT_NEAR(fTotal.momentum()[j] - fSplit.momentum()[j], stress(*split.B0, d, j),
                            tolerance);

            auto const E = draw.vec();
            EXPECT_NEAR(poyntingFlux<d>(E, total.B1) - poyntingFlux<d>(E, split.B1),
                        poyntingFlux<d>(E, *split.B0), tolerance);
        });
    }
}


TEST(FluidFluxFromMoments, WithoutEvolvedFieldThereIsNoMagneticStress)
{
    Draw draw;
    auto p = draw.point();
    p.B1   = {0., 0., 0.};
    p.B0   = {300., -200., 500.};
    for_N<3>([&](auto const direction) {
        EXPECT_EQ((fluidFluxFromMoments<direction>(p, gamma_).momentumMagnetic), (Vec{0., 0., 0.}));
    });
}


TEST(FluidFluxFromMoments, WithoutExternalFieldTheStressIsThatOfTheEvolvedField)
{
    Draw draw;
    auto const p = draw.point();
    EXPECT_FALSE(p.B0);
    EXPECT_EQ(p.B(), p.B1);
    for_N<3>([&](auto const direction) {
        constexpr std::size_t d = direction;
        auto const magnetic     = fluidFluxFromMoments<d>(p, gamma_).momentumMagnetic;
        for (std::size_t j = 0; j < 3; ++j)
            EXPECT_NEAR(magnetic[j], stress(p.B1, d, j), tolerance);
    });
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
