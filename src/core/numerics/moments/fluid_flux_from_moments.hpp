#ifndef PHARE_CORE_NUMERICS_MOMENTS_FLUID_FLUX_FROM_MOMENTS_HPP
#define PHARE_CORE_NUMERICS_MOMENTS_FLUID_FLUX_FROM_MOMENTS_HPP

#include "core/numerics/primite_conservative_converter/mhd_conversion.hpp"

#include <array>
#include <cstddef>
#include <optional>

namespace PHARE::core
{
/**
 * @brief The ion moments, the electron pressure and the fields at one point of a hybrid level,
 * from which the fluxes of the MHD conserved quantities are built (fluidFluxFromMoments).
 *
 * The moments are sums over the ion populations s of what each one deposits: with n_s its
 * particle density, F_s its particle flux and T_s = sum_p w_p v_p v_p its second velocity moment,
 * all deposited per unit weight, and m_s, q_s its mass and charge.
 */
struct HybridFluidPoint
{
    double rho = 0;                       //!< sum_s m_s n_s
    std::array<double, 3> massFlux{};     //!< sum_s m_s F_s
    std::array<double, 6> momentumFlux{}; //!< sum_s m_s T_s, as xx, xy, xz, yy, yz, zz
    double ne    = 0;                     //!< electron density, sum_s q_s n_s
    double nHall = 0; //!< density under the Hall current (HallDensity), ne above its floor
    std::array<double, 3> chargeFlux{};   //!< sum_s q_s F_s
    std::array<double, 3> B1{};           //!< the evolved magnetic field
    std::optional<std::array<double, 3>> B0{}; //!< the external one, if there is one
    std::array<double, 3> J{};
    double Pe = 0; //!< electron pressure at ne

    //! the total magnetic field
    std::array<double, 3> B() const
    {
        if (!B0)
            return B1;
        return {(*B0)[0] + B1[0], (*B0)[1] + B1[1], (*B0)[2] + B1[2]};
    }
};


//! the component (i, j) of a symmetric tensor stored as xx, xy, xz, yy, yz, zz
constexpr std::size_t symmetricIndex(std::size_t const i, std::size_t const j)
{
    constexpr std::array<std::array<std::size_t, 3>, 3> index{{{0, 1, 2}, {1, 3, 4}, {2, 4, 5}}};
    return index[i][j];
}


/**
 * @brief The fluxes, through a surface of normal direction d, of the mass, momentum and total
 * energy of the MHD model (Etot1 = rho u^2 / 2 + P / (gamma - 1) + B1^2 / 2, P the total
 * pressure), term by term. The Poynting flux of the total energy is not here (poyntingFlux): it is
 * built with the electric field that advanced B1.
 */
struct FluidFluxTerms
{
    double mass = 0;                                  //!< sum_s m_s F_s,d
    std::array<double, 3> momentumBulk{};             //!< rho u_d u_j
    std::array<double, 3> momentumIonPressure{};      //!< ion pressure tensor P_dj
    std::array<double, 3> momentumElectronPressure{}; //!< Pe delta_dj
    //! B1^2/2 delta_dj - B1_d B1_j, and with an external field
    //! + B0.B1 delta_dj - B1_d B0_j - B0_d B1_j
    std::array<double, 3> momentumMagnetic{};
    double energyKinetic          = 0;                //!< rho u^2 / 2 u_d
    double energyIonEnthalpy      = 0;                //!< (P.u)_d + Pi / (gamma - 1) u_d
    //! gamma / (gamma - 1) Pe ue_d, or Te (ln(rho) + 1) times the mass flux
    double energyElectronEnthalpy = 0;

    std::array<double, 3> momentum() const
    {
        std::array<double, 3> total;
        for (std::size_t j = 0; j < 3; ++j)
            total[j] = momentumBulk[j] + momentumIonPressure[j] + momentumElectronPressure[j]
                       + momentumMagnetic[j];
        return total;
    }

    //! without the Poynting flux
    double energy() const { return energyKinetic + energyIonEnthalpy + energyElectronEnthalpy; }
};


/**
 * @brief The fluxes of the MHD conserved quantities through a surface of normal direction d,
 * from the moments of a hybrid level at one point (p).
 *
 * With u = massFlux / rho the ion bulk velocity and P = momentumFlux - rho u u the ion pressure
 * tensor, of scalar pressure Pi = tr(P) / 3:
 * - mass: massFlux_d, the deposited flux;
 * - momentum: momentumFlux_dj (= rho u_d u_j + P_dj) + Pe delta_dj + B1^2/2 delta_dj - B1_d B1_j,
 *   the magnetic stress in the form of the MHD flux (MHDEquations);
 *   with an external field B0, + B0.B1 delta_dj - B1_d B0_j - B0_d B1_j. The stress of B0 alone,
 *   which makes no force as curl B0 = 0, is left out as in the MHD flux: its discrete divergence
 *   is not 0 on a cell of which only one face has it;
 * - energy: rho u^2 / 2 u_d + (P.u)_d + Pi / (gamma - 1) u_d + gamma / (gamma - 1) Pe ue_d,
 *   plus the Poynting flux (poyntingFlux) E x B1. It has no other B0 than the one in E.
 *
 * The ion energy flux is the third velocity moment without the heat flux, which is not
 * deposited: it holds for any ion distribution whose heat flux vanishes (a drifting Maxwellian,
 * isotropic or not). Its internal energy is Pi / (gamma - 1), which is tr(P) / 2 at the gamma of
 * the particles (5/3, the value coupled runs require).
 * The electron internal energy is Pe / (gamma - 1), carried at the electron velocity of the
 * hybrid Ohm's law, ue = chargeFlux / ne - J / nHall: with the electric field of the hybrid model
 * E = -ue x B - grad(Pe) / ne (+ resistive terms) in the Poynting flux, the sum is the energy
 * flux of the hybrid model whose electrons are polytropic of index gamma (the work of the
 * electron pressure is in E x B, the transport of their enthalpy in the last term).
 *
 * With te > 0, the MHD energy carries the isothermal electrons apart, Etot1 = rho u^2 / 2
 * + Pi / (gamma - 1) + te rho ln(rho) + B1^2 / 2. The electron energy flux is then
 * te (ln(rho) + 1) massFlux_d, and the Poynting flux takes E without its pressure term: the form of
 * the MHD flux. With ue and the whole E the flux differs by a curl, which would act on the cell of
 * which only one face has it.
 */
template<std::size_t d>
FluidFluxTerms fluidFluxFromMoments(HybridFluidPoint const& p, double const gamma,
                                    double const te = 0.)
{
    static_assert(d < 3);
    FluidFluxTerms f;

    std::array<double, 3> u;
    for (std::size_t j = 0; j < 3; ++j)
        u[j] = p.massFlux[j] / p.rho;

    std::array<double, 6> P;
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = i; j < 3; ++j)
            P[symmetricIndex(i, j)]
                = p.momentumFlux[symmetricIndex(i, j)] - p.massFlux[i] * p.massFlux[j] / p.rho;
    double const Pi
        = (P[symmetricIndex(0, 0)] + P[symmetricIndex(1, 1)] + P[symmetricIndex(2, 2)]) / 3.;
    double const B2 = p.B1[0] * p.B1[0] + p.B1[1] * p.B1[1] + p.B1[2] * p.B1[2];
    double const u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];

    f.mass       = p.massFlux[d];
    double Pdotu = 0;
    for (std::size_t j = 0; j < 3; ++j)
    {
        double const delta            = j == d ? 1. : 0.;
        f.momentumBulk[j]             = p.massFlux[d] * p.massFlux[j] / p.rho;
        f.momentumIonPressure[j]      = P[symmetricIndex(d, j)];
        f.momentumElectronPressure[j] = p.Pe * delta;
        f.momentumMagnetic[j]         = 0.5 * B2 * delta - p.B1[d] * p.B1[j];
        Pdotu += P[symmetricIndex(d, j)] * u[j];
    }

    // apart, so that nothing changes without an external field
    if (p.B0)
    {
        auto const& B0     = *p.B0;
        double const B0dB1 = B0[0] * p.B1[0] + B0[1] * p.B1[1] + B0[2] * p.B1[2];
        for (std::size_t j = 0; j < 3; ++j)
            f.momentumMagnetic[j] += (j == d ? B0dB1 : 0.) - (p.B1[d] * B0[j] + B0[d] * p.B1[j]);
    }

    // as Ohm writes it, over the common ne: chargeFlux - J where nHall = ne
    double const ued         = (p.chargeFlux[d] - p.ne / p.nHall * p.J[d]) / p.ne;
    f.energyKinetic          = 0.5 * p.rho * u2 * u[d];
    f.energyIonEnthalpy      = Pdotu + Pi / (gamma - 1.) * u[d];
    f.energyElectronEnthalpy = te > 0 ? isothermalElectronEnthalpy(te, p.rho) * p.massFlux[d]
                                      : gamma / (gamma - 1.) * p.Pe * ued;
    return f;
}


//! (E x B)_d
template<std::size_t d>
double poyntingFlux(std::array<double, 3> const& E, std::array<double, 3> const& B)
{
    static_assert(d < 3);
    constexpr std::size_t i = (d + 1) % 3, j = (d + 2) % 3;
    return E[i] * B[j] - E[j] * B[i];
}

} // namespace PHARE::core

#endif
