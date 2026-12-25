#ifndef PHARE_CORE_NUMERICS_OHM_OHM_FROM_FLUID_HPP
#define PHARE_CORE_NUMERICS_OHM_OHM_FROM_FLUID_HPP

#include "core/numerics/ohm/ohm.hpp"
#include "core/numerics/ampere/ampere.hpp"
#include "core/data/electrons/hall_density.hpp"
#include "core/data/ions/charge_flux_on_e_nodes.hpp"
#include "core/data/tensorfield/tensorfield.hpp"
#include "core/data/vecfield/vecfield_component.hpp"
#include "core/models/external_field_state.hpp"
#include "core/utilities/box/box.hpp"
#include "core/utilities/scratch.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>


namespace PHARE::core
{
/**
 * @brief The electric field of the hybrid model's Ohm's law, evaluated from a fluid (Hall MHD)
 * state.
 *
 * A hybrid level above an MHD level takes its level ghost E from the MHD level. That E is the
 * one the hybrid Ohm (ohm.hpp), with the resistivities, the density floor and the Hall density of
 * the hybrid levels, would give for the MHD state:
 *
 *     E = -Ve x B - grad(Pe) / n + eta J - nu laplacian(J),    Ve = Ji / n - J / nHall,
 *
 * with n = c rho the electron density, equal to the ion charge density, Ji = c rhoV the ion
 * current, c the charge per unit mass of the ion mix, J = curl B1 and B = B0 + B1, B1 the field the
 * fluid evolves and B0 the external one, if there is one. With the spatial hyper-resistive mode, nu
 * is scaled as the hybrid Ohm does it, by (|B| / (n + 0.1) + 1) / 4^l, l the number of the level
 * the law is evaluated on (the MHD level). The ion populations made from the fluid share its
 * velocity: the differential drift term of the hybrid Ohm is 0.
 *
 * It is written on the hybrid layout of the patch, on the domain edges of E, by the hybrid Ohm,
 * from what that Ohm reads on a hybrid level:
 * - B: the MHD B1, same Yee staggering, copied on the hybrid ghost box, plus the B0 of the MHD
 *   level there;
 * - n and the charge flux on the hybrid moment nodes: rho and rhoV are cell centred, a node takes
 *   the mean of the 2^dim cells around it;
 * - Ji on the E nodes: the charge flux averaged there as that of the particles is
 *   (averageChargeFluxToENodes);
 * - the pressure term, given by the caller on the E edges from n (the hybrid electron
 *   closure, see pressure_term.hpp);
 * - J: the hybrid Ampere, on B1 alone.
 * Ohm reads n, Ji and J one node beyond the domain, so they are computed on the domain grown by
 * one. That reads rho, rhoV and B two cells out, whose ghosts must be filled.
 *
 * n and the charge flux are outputs too: on the domain nodes they are what the ion moments of the
 * next hybrid level are refined from.
 */
template<typename HybridLayout, typename FluidLayout>
class OhmFromFluid
{
    static constexpr auto dimension = HybridLayout::dimension;

    static_assert(dimension == FluidLayout::dimension);
    static_assert(FluidLayout::options.field_ghost_width >= HybridLayout::options.field_ghost_width,
                  "the fluid B must cover the hybrid ghost box");
    static_assert(FluidLayout::options.field_ghost_width >= 2,
                  "the moments one node beyond the domain read the fluid two cells out");

public:
    /**
     * @param ohmInfo the resistivities of the hybrid Ohm's law
     * @param hallDensity its density under the Hall current
     */
    OhmFromFluid(HybridLayout const& hybridLayout, FluidLayout const& fluidLayout,
                 double const chargePerMass, OhmInfo const& ohmInfo, HallDensity const& hallDensity)
        : hybridLayout_{hybridLayout}
        , fluidLayout_{fluidLayout}
        , chargePerMass_{chargePerMass}
        , ohmInfo_{ohmInfo}
        , hallDensity_{hallDensity}
    {
    }

    /**
     * @brief E on the domain edges of the patch, from the fluid rho, rhoV and B1, and the external
     * field on the fluid layout. B1h, J, n, chargeFlux (moment nodes), Ji (E nodes) and
     * pressureTerm are hybrid fields of the patch the evaluation fills and reads. B1h is left
     * holding B1, without the external field: finer hybrid levels refine their evolved B from it.
     * @param pressureTermFn called as pressureTermFn(hybridLayout, n, pressureTerm), gives
     * -grad(Pe)/n on the E edges
     */
    template<typename FluidField, typename FluidVecField, typename VecField, typename Field,
             typename PressureTermFn>
    void operator()(FluidField const& rho, FluidVecField const& rhoV, FluidVecField const& B1,
                    ExternalFieldState<FluidVecField> const& externalField, VecField& B1h,
                    VecField& J, Field& n, VecField& chargeFlux, VecField& Ji,
                    VecField& pressureTerm, PressureTermFn&& pressureTermFn, VecField& E) const
    {
        copyB_(B1, B1h);
        Ampere<HybridLayout, AmpereBox{AmpereMode::GrownPhysical, 1}>{hybridLayout_}(B1h, J);
        nodeMoments_(rho, rhoV, n, chargeFlux);
        averageChargeFluxToENodes(hybridLayout_, chargeFlux, Ji);
        pressureTermFn(hybridLayout_, n, pressureTerm);

        auto const ohm = [&](VecField const& B) {
            Ohm<HybridLayout>{ohmInfo_, hybridLayout_, hallDensity_,
                              PlanetOhm<HybridLayout>{std::nullopt, hybridLayout_}}(
                n, Ji, pressureTerm, B, J, E);
        };
        if (!externalField.isEnabled())
            return ohm(B1h);

        constexpr auto quantity = VecField::tensor_t::B;
        Scratch<typename VecField::value_type> scratch{
            alloc_size<VecField>(quantity, hybridLayout_)};
        auto B = view_on<VecField>("OhmFromFluid_B", scratch.span(), quantity, hybridLayout_);
        sumB_(externalField.B0(), B1h, B);
        ohm(B);
    }

private:
    // B := B0 + B1 on the hybrid ghost box, all that Ohm may read, B0 on the fluid layout
    void sumB_(auto const& fluidB0, auto const& B1h, auto& B) const
    {
        for (auto const c : {Component::X, Component::Y, Component::Z})
        {
            auto& dst      = B(c);
            auto const& b0 = fluidB0(c);
            auto const& b1 = B1h(c);
            hybridLayout_.ghost_amr_lcl_idx(dst, [&](auto const& amr, auto const& local) {
                dst(local) = b0(fluidLayout_.AMRToLocal(amr)) + b1(local);
            });
        }
    }

    void copyB_(auto const& fluidB, auto& B) const
    {
        for (auto const c : {Component::X, Component::Y, Component::Z})
        {
            auto& dst       = B(c);
            auto const& src = fluidB(c);
            hybridLayout_.ghost_amr_lcl_idx(dst, [&](auto const& amr, auto const& local) {
                dst(local) = src(fluidLayout_.AMRToLocal(amr));
            });
        }
    }

    // node p sits at the lower corner of cell p: the cells around it are p - {0,1}^dim
    void nodeMoments_(auto const& rho, auto const& rhoV, auto& n, auto& chargeFlux) const
    {
        constexpr std::size_t nCells = 1u << dimension;
        auto const oneNodeBeyond     = grow(hybridLayout_.AMRBoxFor(n), 1);

        hybridLayout_.amr_lcl_idx(oneNodeBeyond, [&](auto const& amr, auto const& local) {
            double rhoNode = 0;
            std::array<double, 3> rhoVNode{0, 0, 0};
            for (std::size_t corner = 0; corner < nCells; ++corner)
            {
                auto cell = amr;
                for (std::size_t d = 0; d < dimension; ++d)
                    cell[d] -= static_cast<int>((corner >> d) & 1u);
                auto const index = fluidLayout_.AMRToLocal(cell);
                rhoNode += rho(index);
                rhoVNode[0] += rhoV(Component::X)(index);
                rhoVNode[1] += rhoV(Component::Y)(index);
                rhoVNode[2] += rhoV(Component::Z)(index);
            }
            if (!(rhoNode > 0))
                throw std::runtime_error(nonPositiveDensity_(amr, rhoNode / nCells));

            n(local)                        = chargePerMass_ * rhoNode / nCells;
            chargeFlux(Component::X)(local) = chargePerMass_ * rhoVNode[0] / nCells;
            chargeFlux(Component::Y)(local) = chargePerMass_ * rhoVNode[1] / nCells;
            chargeFlux(Component::Z)(local) = chargePerMass_ * rhoVNode[2] / nCells;
        });
    }

    std::string nonPositiveDensity_(auto const& node, double const rho) const
    {
        std::ostringstream ss;
        ss.precision(17);
        ss << "Ohm from the fluid state: level " << hybridLayout_.levelNumber() << ", node (";
        for (std::size_t d = 0; d < dimension; ++d)
            ss << (d ? "," : "") << node[d];
        ss << "): mass density rho = " << rho << " <= 0";
        return ss.str();
    }

    HybridLayout hybridLayout_;
    FluidLayout fluidLayout_;
    double chargePerMass_;
    OhmInfo ohmInfo_;
    HallDensity hallDensity_;
};

} // namespace PHARE::core

#endif
