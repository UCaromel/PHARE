#ifndef PHARE_CORE_NUMERICS_PRESSURE_TERM_HPP
#define PHARE_CORE_NUMERICS_PRESSURE_TERM_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/numerics/differential_operators.hpp"

#include <cmath>
#include <stdexcept>


namespace PHARE::core
{
// The electron pressure term of Ohm's law, -grad(Pe)/n, on the E edges.
//
// The electron pressure closure computes it, not Ohm, because the discrete property it must keep
// depends on the pressure law. When Pe is a function of n only, -grad(Pe)/n is the gradient of a
// node quantity (the enthalpy). Written as a discrete gradient, its discrete curl vanishes exactly;
// any other form lets density noise create magnetic field (#1527). Ohm only adds the result to E,
// so it is computed on the box Ohm evaluates E on: the domain box of each E component.


// E += coef * grad(enthalpy), on the domain box of each E component. The enthalpy is primal, so its
// gradient lands on the E edges; only its domain nodes are read.
template<typename GridLayout, typename Enthalpy, typename VecField>
void addEnthalpyGradient(GridLayout const& layout, Enthalpy const& enthalpy, double const coef,
                         VecField& E)
{
    auto const gradient = grad(layout, enthalpy);
    auto const add      = [&](auto& component, auto const& partial) {
        if (layout.centering(component) != partial.centering())
            throw std::runtime_error("pressure term: grad(enthalpy) is not centred like E");
        layout.evalOnBox(
            component, [&](auto const&... ijk) { component(ijk...) += coef * partial({ijk...}); });
    };
    add(E(Component::X), gradient.x);
    add(E(Component::Y), gradient.y);
    add(E(Component::Z), gradient.z);
}


// Isothermal closure, Pe = Te n with a uniform Te: the enthalpy is Te ln(n), the pressure term
// -grad(Te ln n). n must be > 0 on the domain nodes, the only ones where the enthalpy is computed.
template<typename GridLayout>
class IsothermalPressureTerm
{
public:
    explicit IsothermalPressureTerm(double const Te)
        : Te_{Te}
    {
    }

    template<typename Density, typename Enthalpy, typename VecField>
    void operator()(GridLayout const& layout, Density const& n, Enthalpy& enthalpy,
                    VecField& pressureTerm) const
    {
        layout.evalOnBox(n,
                         [&](auto const&... ijk) { enthalpy(ijk...) = Te_ * std::log(n(ijk...)); });

        pressureTerm.zero();
        addEnthalpyGradient(layout, enthalpy, -1., pressureTerm);
    }

private:
    double Te_;
};

} // namespace PHARE::core

#endif
