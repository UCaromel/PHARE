#ifndef PHARE_CORE_DATA_ELECTRONS_HALL_DENSITY_HPP
#define PHARE_CORE_DATA_ELECTRONS_HALL_DENSITY_HPP

#include "core/def.hpp"
#include "core/data/electrons/density_floor.hpp"
#include "core/utilities/fixed_fma.hpp"
#include "core/utilities/index/index.hpp"

#include "initializer/data_provider.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>


namespace PHARE::core
{
/* The density that divides J x B in the Hall term of Ohm's law:
 *
 *     nHall = max(n, n_f, C |B|)       n_f the density floor, B the total magnetic field
 *
 * C |B| is the Hall limiter, off by default (C = 0). It is for a time step that the whistler waves
 * of a strong field or of a tenuous plasma would make unstable. In a uniform plasma the fastest
 * whistler of a mesh has the frequency w = 4 |B| / (n dx^2), in 1D, 2D and 3D, dx the smallest side
 * of a cell. The time scheme is stable for w dt <= 2. With C = 4 dt / dx^2 (hybrid_time_step.py),
 * nHall gives w dt <= 1 on all the refinement levels (dt follows dx^2).
 *
 * In a plasma that is not uniform w dt <= 2 (1 in 1D), B reversing or not: Ohm divides by nHall on
 * the nodes of B, so that |B| / nHall <= 1 / C on each of them (ohm.hpp). This is proved on a
 * periodic mesh, n and B frozen during the step: neither at the border of a refined level nor at an
 * open or inflow face.
 *
 * The price: where nHall > n, the ions get the part n / nHall of the force J x B, as if the plasma
 * had an added inertia nHall - n. The Hall term still takes no energy from the field, but the
 * energy of the ions and of the field is not conserved: V the ion velocity, it changes by
 *
 *     sum (Ji - J).E = -sum over the nodes of B of (1 - n / nHall) V.(J x B)
 *
 * What is conserved, in a small motion, is nHall V^2 / 2 + B^2 / 2: ions pushed by the field gain
 * less than it loses, ions that push it lose less than it gains.
 *
 * The Hall term of MHD takes the same density, n being the mass density
 * (non_ideal_electric_field.hpp). There the price is another one: the fluid keeps the whole force
 * J x B, and its energy with that of the field is conserved.
 */
class HallDensity
{
public:
    explicit HallDensity(ElectronDensityFloor const& densityFloor = ElectronDensityFloor{},
                         double const limiterCoefficient          = 0.)
        : densityFloor_{densityFloor}
        , C_{limiterCoefficient}
    {
        if (not(C_ >= 0. and std::isfinite(C_)))
            throw std::runtime_error("Hall limiter coefficient must be finite and >= 0, got "
                                     + std::to_string(C_));
    }

    static HallDensity FROM(initializer::PHAREDict const& dict)
    {
        return HallDensity{ElectronDensityFloor::FROM(dict),
                           cppdict::get_value(dict, "hall_limiter_coefficient", 0.)};
    }

    //! no floor and no limiter: nHall is n, to the last bit
    static HallDensity none() { return HallDensity{ElectronDensityFloor::none()}; }

    //! as FROM, but without a floor if the dict has none
    static HallDensity optionalFROM(initializer::PHAREDict const& dict)
    {
        return dict.contains("density_floor")
                   ? FROM(dict)
                   : HallDensity{ElectronDensityFloor::none(),
                                 cppdict::get_value(dict, "hall_limiter_coefficient", 0.)};
    }

    //! the limiter is on
    NO_DISCARD bool dependsOnB() const { return C_ > 0.; }

    //! only when not dependsOnB(): it ignores the limiter
    NO_DISCARD double operator()(double const n) const { return densityFloor_.floored(n); }

    NO_DISCARD double operator()(double const n, double const normOfB) const
    {
        return std::max(densityFloor_.floored(n), C_ * normOfB);
    }

private:
    ElectronDensityFloor densityFloor_;
    double C_;
};


/* nHall on a node of the B component of quantity bQty, n being the density there. Bx, By, Bz: the
 * components of the total field, each on its own nodes, averaged to that node for |B|.
 */
template<typename GridLayout, auto bQty>
double hallDensityOnB(HallDensity const& hallDensity, double const n, auto const& Bx,
                      auto const& By, auto const& Bz, MeshIndex<GridLayout::dimension> const& bNode)
{
    if (not hallDensity.dependsOnB())
        return hallDensity(n);

    using Scalar  = GridLayout::Scalar;
    auto const bx = GridLayout::template project<Scalar::Bx, bQty>(Bx, bNode);
    auto const by = GridLayout::template project<Scalar::By, bQty>(By, bNode);
    auto const bz = GridLayout::template project<Scalar::Bz, bQty>(Bz, bNode);
    // the same bits on every patch that holds the node (fixed_fma.hpp)
    double const bxy2 = fixed_fma(bx) * fixed_fma(bx) + fixed_fma(by) * fixed_fma(by);
    double const b2   = fixed_fma(1.) * fixed_fma(bxy2) + fixed_fma(bz) * fixed_fma(bz);
    return hallDensity(n, std::sqrt(b2));
}

} // namespace PHARE::core

#endif
