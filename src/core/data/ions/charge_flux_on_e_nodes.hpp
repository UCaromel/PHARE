#ifndef PHARE_CORE_DATA_IONS_CHARGE_FLUX_ON_E_NODES_HPP
#define PHARE_CORE_DATA_IONS_CHARGE_FLUX_ON_E_NODES_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/utilities/array.hpp"
#include "core/utilities/point/point.hpp"

#include <array>
#include <cstdint>

namespace PHARE::core
{
/**
 * @brief The ion current Ohm's law reads: chargeFlux, on the moment nodes, averaged to the E
 * nodes. Computed one node beyond the domain, where Ohm reads it: the ghosts of chargeFlux must
 * be filled there.
 *
 * The one definition of this average, for the ions (Ions::computeChargeFluxOnENodes) and for an
 * MHD state (OhmFromFluid).
 */
template<typename GridLayout, typename VecField>
void averageChargeFluxToENodes(GridLayout const& layout, VecField const& chargeFlux,
                               VecField& ionCurrent)
{
    using Scalar = GridLayout::Scalar;

    auto const average = [&]<auto fluxQty, auto ionCurrentQty>(Component const component) {
        auto const& chargeFluxComp = chargeFlux(component);
        auto& ionCurrentComp       = ionCurrent(component);
        auto const oneNodeBeyond   = Point<std::uint32_t, GridLayout::dimension>{
            ConstArray<std::uint32_t, GridLayout::dimension>(1)};
        layout.evalOnBiggerBox(ionCurrentComp, oneNodeBeyond, [&](auto const&... node) {
            ionCurrentComp(node...) = GridLayout::template project<fluxQty, ionCurrentQty>(
                chargeFluxComp, std::array{node...});
        });
    };
    average.template operator()<Scalar::Vx, Scalar::Jx>(Component::X);
    average.template operator()<Scalar::Vy, Scalar::Jy>(Component::Y);
    average.template operator()<Scalar::Vz, Scalar::Jz>(Component::Z);
}

} // namespace PHARE::core

#endif
