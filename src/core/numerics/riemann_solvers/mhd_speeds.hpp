#ifndef PHARE_CORE_NUMERICS_MHD_SPEEDS_HPP
#define PHARE_CORE_NUMERICS_MHD_SPEEDS_HPP

#include "core/def.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

namespace PHARE::core
{
auto compute_fast_magnetosonic_(auto gamma, auto const& te, auto const& rho, auto const& B,
                                auto const& BdotB, auto const& P)
{
    // squared sound, Alfven and directional Alfven speeds, without taking their roots
    auto const invRho = 1. / rho;
    auto const c02    = (gamma * P + te * rho) * invRho; // te: isothermal electrons
    auto const cA2    = BdotB * invRho;
    auto const cAdir2 = B * B * invRho;

    auto const fast = std::sqrt(
        (c02 + cA2) * 0.5
        + std::sqrt(std::max(0.0, (c02 + cA2) * (c02 + cA2) - 4.0 * c02 * cAdir2)) * 0.5);

    // A negative pressure or density has no wave speed: NaN, as the root of its square gives.
    // Without it the speed can come out finite, and nothing stops the run on the corrupt state.
    // Added rather than selected: GCC would move the speed into a branch of the select, and the
    // face loops would not vectorise.
    double const guard = ((c02 < 0.) | (cA2 < 0.)) ? std::numeric_limits<double>::quiet_NaN() : 0.;
    return fast + guard;
}

auto compute_whistler_(auto const& invMeshSize, auto const& rho, auto const& BdotB)
{
    auto const sqrtRho = std::sqrt(rho);
    auto const vA      = std::sqrt(BdotB) / sqrtRho;
    auto const x       = std::numbers::pi * invMeshSize / (2.0 * sqrtRho);
    return vA * (std::sqrt(1.0 + x * x) + x);
}

// the normal velocity, squared total field and fast magnetosonic speed of the two states of a
// face
struct FaceWaves
{
    double vL, vR, BdotBL, BdotBR, cL, cR;

    // the largest wave speed in absolute value
    PHARE_ALWAYS_INLINE auto largest() const
    {
        return std::max(std::abs(vL) + cL, std::abs(vR) + cR);
    }

    // the slowest and fastest waves of the Riemann fan
    PHARE_ALWAYS_INLINE auto fan() const
    {
        // two-argument min/max: the initializer_list overloads keep their operands in memory,
        // which stops clang vectorising the face loop
        return std::pair{std::min(vL - cL, vR - cR), std::max(vL + cL, vR + cR)};
    }
};

template<auto direction>
PHARE_ALWAYS_INLINE auto face_waves(double const gamma, double const te, auto const& uL,
                                    auto const& uR)
{
    auto const BL     = uL.totalB();
    auto const BR     = uR.totalB();
    auto const BdotBL = BL.x * BL.x + BL.y * BL.y + BL.z * BL.z;
    auto const BdotBR = BR.x * BR.x + BR.y * BR.y + BR.z * BR.z;

    return FaceWaves{uL.V(direction),
                     uR.V(direction),
                     BdotBL,
                     BdotBR,
                     compute_fast_magnetosonic_(gamma, te, uL.rho, BL(direction), BdotBL, uL.P),
                     compute_fast_magnetosonic_(gamma, te, uR.rho, BR(direction), BdotBR, uR.P)};
}
} // namespace PHARE::core


#endif
