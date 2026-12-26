#ifndef PHARE_CORE_NUMERICS_ECSIM_ECSIM_INTERPOLATOR_HPP
#define PHARE_CORE_NUMERICS_ECSIM_ECSIM_INTERPOLATOR_HPP

#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/models/quantities/hybrid_quantities.hpp"
#include "core/numerics/interpolator/interpolator.hpp"

#include <array>
#include <cstddef>
#include <tuple>


namespace PHARE::core
{
/**
 * @brief EcsimInterpolator gives the nodes and weights Interpolator gathers E and B with, one
 * particle at a time. The ECsim deposits use them too: a deposit is then the exact transpose of
 * the gather, which is what total energy conservation needs.
 */
template<std::size_t dim, std::size_t interpOrder>
class EcsimInterpolator : public Interpolator<dim, interpOrder>
{
    using Super  = Interpolator<dim, interpOrder>;
    using Scalar = HybridQuantity::Scalar;

public:
    using Super::operator();

    static constexpr std::size_t nbrPoints = nbrPointsSupport(interpOrder);

    template<typename Particle, typename GridLayout>
    void locate(Particle const& particle, GridLayout const& layout)
    {
        this->template indexAndWeights_<QtyCentering, QtyCentering::dual>(layout, particle.iCell,
                                                                          particle.delta);
        this->template indexAndWeights_<QtyCentering, QtyCentering::primal>(layout, particle.iCell,
                                                                            particle.delta);
    }

    // of the last particle located
    auto const& start(QtyCentering const centering) const
    {
        return centering == QtyCentering::primal ? this->primal_startIndex_
                                                 : this->dual_startIndex_;
    }
    auto const& weights(QtyCentering const centering) const
    {
        return centering == QtyCentering::primal ? this->primal_weights_ : this->dual_weights_;
    }

    template<typename GridLayout, auto quantity>
    double gather(auto const& field)
    {
        return this->meshToParticle_.template operator()<GridLayout, quantity>(
            field, std::forward_as_tuple(this->dual_startIndex_, this->dual_weights_,
                                         this->primal_startIndex_, this->primal_weights_));
    }

    template<typename GridLayout>
    std::array<double, 3> gatherE(auto const& E)
    {
        return {gather<GridLayout, Scalar::Ex>(E[0]), gather<GridLayout, Scalar::Ey>(E[1]),
                gather<GridLayout, Scalar::Ez>(E[2])};
    }

    template<typename GridLayout>
    std::array<double, 3> gatherB(auto const& B)
    {
        return {gather<GridLayout, Scalar::Bx>(B[0]), gather<GridLayout, Scalar::By>(B[1]),
                gather<GridLayout, Scalar::Bz>(B[2])};
    }

    // field += charge times the weight of the particle, on primal nodes
    void depositCharge(auto& field, auto const& particle, double const charge)
    {
        this->particleToMesh_(
            field, particle, [](auto const&) { return 1.; }, this->primal_startIndex_,
            this->primal_weights_, charge);
    }
};


/**
 * @brief ecsimRotation is the matrix alpha of the mean velocity of a step,
 * (v^n + v^{n+1}) / 2 = alpha (v^n + beta E), in the magnetic field B, beta = q dt / (2 m).
 */
inline std::array<std::array<double, 3>, 3> ecsimRotation(std::array<double, 3> const& B,
                                                          double const beta)
{
    double const x = beta * B[0], y = beta * B[1], z = beta * B[2];
    double const s = 1. / (1. + x * x + y * y + z * z);
    return {{{(1. + x * x) * s, (x * y + z) * s, (x * z - y) * s},
             {(y * x - z) * s, (1. + y * y) * s, (y * z + x) * s},
             {(z * x + y) * s, (z * y - x) * s, (1. + z * z) * s}}};
}

} // namespace PHARE::core

#endif
