#ifndef PHARE_CORE_PUSHER_HALF_STEP_LEAPFROG_HPP
#define PHARE_CORE_PUSHER_HALF_STEP_LEAPFROG_HPP


#include "core/errors.hpp"
#include "core/numerics/pusher/boris.hpp"


#include <array>
#include <cmath>
#include <string>
#include <cstddef>


namespace PHARE::core
{
/**
 * @brief HalfStepLeapfrog moves particles stored as (x^{n+1/2}, v^n): the velocity is known at
 * integer times, the position half a step ahead of it.
 *
 *     v^{n+1}   = Boris(v^n, E and B at x^{n+1/2})
 *     x^{n+3/2} = x^{n+1/2} + dt v^{n+1}
 *
 * This is the trajectory of BorisPusher, which stores (x^n, v^n), makes the same x^{n+1/2} with a
 * first half drift, and ends with a second one. Here the stored cell is the one the fields are
 * gathered in.
 *
 * A particle moving by maxDisplacement cells or more along a direction, in one call, throws: the
 * ghost widths and the deposit of the caller set that limit.
 */
template<std::size_t dim>
class HalfStepLeapfrog
{
public:
    HalfStepLeapfrog(std::array<double, dim> const& meshSize, double const dt,
                     double const maxDisplacement)
        : dt_{dt}
        , maxDisplacement_{maxDisplacement}
        , meshSize_{meshSize}
    {
    }


    // v^n -> v^{n+1}, x^{n+1/2} -> x^{n+3/2} for all particles
    template<typename Particles, typename Electromag, typename Interpolator, typename GridLayout>
    void operator()(Particles& particles, Electromag const& em, double const charge,
                    double const mass, Interpolator& interpolator, GridLayout const& layout) const
    {
        double const coef1 = 0.5 * charge * dt_ / mass;
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto& particle = particles[i];
            borisAccelerate(particle, interpolator(particle, em, layout), coef1);
            drift_(particles, i, dt_);
        }
    }


    // x += duration v for all particles
    template<typename Particles>
    void drift(Particles& particles, double const duration) const
    {
        for (std::size_t i = 0; i < particles.size(); ++i)
            drift_(particles, i, duration);
    }


    // the particle at x + duration v, the original is not modified
    template<typename Particle>
    Particle drifted(Particle particle, double const duration) const
    {
        for (std::size_t d = 0; d < dim; ++d)
        {
            auto const displacement = duration * particle.v[d] / meshSize_[d];
            if (!(std::abs(displacement) < maxDisplacement_)) // also true for NaN
                throw DictionaryException{}("ID", "HalfStepLeapfrog::displacement")(
                    "direction", std::to_string(d))("v", std::to_string(particle.v[d]))(
                    "duration", std::to_string(duration))("dx", std::to_string(meshSize_[d]))(
                    "max displacement", std::to_string(maxDisplacement_));
            moveBy_(particle, d, displacement);
        }
        return particle;
    }


    // moves particle i by a length per direction, whatever its velocity
    template<typename Particles>
    void displace(Particles& particles, std::size_t const i,
                  std::array<double, 3> const& length) const
    {
        auto moved = particles[i];
        for (std::size_t d = 0; d < dim; ++d)
        {
            auto const displacement = length[d] / meshSize_[d];
            if (!(std::abs(displacement) < maxDisplacement_)) // also true for NaN
                throw DictionaryException{}("ID", "HalfStepLeapfrog::displace")(
                    "direction", std::to_string(d))("length", std::to_string(length[d]))(
                    "dx", std::to_string(meshSize_[d]))("max displacement",
                                                        std::to_string(maxDisplacement_));
            moveBy_(moved, d, displacement);
        }
        store_(particles, i, moved);
    }


private:
    template<typename Particles>
    void drift_(Particles& particles, std::size_t const i, double const duration) const
    {
        store_(particles, i, drifted(particles[i], duration));
    }

    template<typename Particles, typename Particle>
    static void store_(Particles& particles, std::size_t const i, Particle const& moved)
    {
        particles[i].delta = moved.delta;
        if (moved.iCell != particles[i].iCell)
            particles.change_icell(moved.iCell, i);
    }

    // displacement in cells
    template<typename Particle>
    static void moveBy_(Particle& particle, std::size_t const d, double const displacement)
    {
        auto const position = particle.delta[d] + displacement;
        auto const shift    = std::floor(position);
        particle.delta[d]   = position - shift;
        particle.iCell[d] += static_cast<int>(shift);
    }

    double dt_;
    double maxDisplacement_;
    std::array<double, dim> meshSize_;
};

} // namespace PHARE::core

#endif
