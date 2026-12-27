#ifndef PHARE_AMR_SOLVERS_FK_PARTICLES_HPP
#define PHARE_AMR_SOLVERS_FK_PARTICLES_HPP

#include "core/errors.hpp"
#include "core/logger.hpp"
#include "core/numerics/esirkepov/esirkepov.hpp"
#include "core/numerics/filter/binomial_filter.hpp"
#include "core/numerics/interpolator/interpolator.hpp"
#include "core/numerics/moments/moments.hpp"
#include "core/numerics/pusher/half_step_leapfrog.hpp"
#include "mpi/mpi_utils.hpp"

#include "amr/resources_manager/amr_utils.hpp"
#include "amr/solvers/solver_field_evolvers.hpp"

#include <array>
#include <cstddef>
#include <iterator>
#include <algorithm>
#include <stdexcept>


// What a level of a fully kinetic model does with its particles, stored as (x^{n+1/2}, v^n): see
// solver_fk.hpp. A particle crossing a cell in a step stops the run on all ranks, the error names
// its population.
namespace PHARE::solver
{
// in cells, per step: the Esirkepov deposit needs less than a cell, and a particle leaving its
// patch must land in the first ghost cell
inline constexpr double maxFKDisplacement = 1.;


// fn(patch, pop) for every population of every patch of the level
template<typename FKModel, typename... Resources>
void forEachFKPopulation(typename FKModel::level_t& level, FKModel& model, char const* const id,
                         auto&& fn, Resources&... resources)
{
    auto& ions = model.state.ions;
    try
    {
        for (auto& patch : model.resourcesManager->enumerate(level, ions, resources...))
            for (auto& pop : ions)
                try
                {
                    fn(*patch, pop);
                }
                catch (core::DictionaryException& ex)
                {
                    throw ex("population", pop.name());
                }
    }
    catch (core::DictionaryException const& ex)
    {
        PHARE_LOG_ERROR(ex());
    }
    if (mpi::any_errors())
        throw core::DictionaryException{}("ID", id);
}


/**
 * @brief depositFKCurrent sets the current J of a level: the Esirkepov current of every domain
 * particle along its straight path from x - from dt v to x - to dt v, x being the stored position,
 * summed on patch borders, at time. from = 1 and to = 0 give the current of a whole step, from
 * x^{n-1/2} to x^{n+1/2}.
 *
 * With model.current_filter_passes > 0, J is then filtered by binomial passes. A pass reads one
 * ghost layer and writes the physical nodes only: the ghosts are filled again before every pass.
 */
template<typename FKModel, typename Messenger>
void depositFKCurrent(typename FKModel::level_t& level, FKModel& model, Messenger& messenger,
                      double const dt, double const from, double const to, double const time)
{
    PHARE_LOG_SCOPE(1, "depositFKCurrent");

    using GridLayout = FKModel::gridlayout_type;
    core::Esirkepov<FKModel::dimension, FKModel::interp_order> esirkepov;

    auto& rm = *model.resourcesManager;
    auto& J  = model.state.J;

    for (auto& patch : rm.enumerate(level, J))
        J.zero();

    // Esirkepov counts in half steps, from x - back (dt/2) v to x + front (dt/2) v
    forEachFKPopulation(
        level, model, "depositFKCurrent",
        [&](auto const& patch, auto const& pop) {
            esirkepov(pop.domainParticles(), J, amr::layoutFromPatch<GridLayout>(patch),
                      pop.charge(), dt, /*back=*/2. * from, /*front=*/-2. * to);
        },
        J);

    TimeSetter{level, model, time}(J);
    messenger.fillCurrentBorders(J, level, time);

    for (std::size_t pass = 0; pass < model.current_filter_passes; ++pass)
    {
        messenger.fillCurrentGhosts(J, level, time);
        for (auto& patch : rm.enumerate(level, J))
            core::BinomialFilter{amr::layoutFromPatch<GridLayout>(*patch)}(J);
    }
}


/**
 * @brief moveFKParticles calls move(patch, population) to move the domain particles of every
 * population, then gives each particle to the patch owning its new cell: it leaves the domain
 * array of its patch, goes through the patch ghost array, and the schedule puts it in the domain
 * array of its new patch. On overlapping patches only the owner keeps it.
 *
 * One level, periodic: every cell is owned by a patch. A leaving particle is less than a cell away
 * from its patch.
 */
template<typename FKModel, typename Messenger>
void moveFKParticles(typename FKModel::level_t& level, FKModel& model, Messenger& messenger,
                     auto const& patchBoxings, double const time, auto&& move, auto&... resources)
{
    PHARE_LOG_SCOPE(1, "moveFKParticles");

    auto& ions           = model.state.ions;
    auto const boxingsOf = [&](auto const& patch) -> auto const& {
        return patchBoxings.at(amr::to_string(patch.getGlobalId()));
    };

    forEachFKPopulation(
        level, model, "moveFKParticles",
        [&](auto const& patch, auto& pop) {
            move(patch, pop);

            auto const& boxing        = boxingsOf(patch);
            auto& particles           = pop.domainParticles();
            auto range                = core::makeIndexRange(particles);
            auto const kept           = boxing.inOwnedDomain(range);
            auto leavers              = core::makeRange(particles, kept.iend(), particles.size());
            auto const toOtherPatches = boxing.inNonLevelGhostBox(leavers);
            if (toOtherPatches.size() != leavers.size())
                throw core::DictionaryException{}("ID",
                                                  "moveFKParticles: particle out of the level");

            auto& leaving = pop.patchGhostParticles();
            leaving.reserve(leaving.size() + leavers.size());
            std::copy(leavers.begin(), leavers.end(), std::back_inserter(leaving));
            particles.erase(leavers);
        },
        resources...);

    TimeSetter{level, model, time}(ions);
    messenger.fillIonGhostParticles(ions, level, time);
    for (auto& patch : model.resourcesManager->enumerate(level, ions))
        ions.eraseDomainParticlesIn(boxingsOf(*patch).nonOwnedBoxes);
}


/**
 * @brief depositFKMoments sets the density and flux of every population at t^n to what the
 * particles of each patch give, at x^n = x^{n+1/2} - (dt/2) v^n.
 */
template<typename FKModel>
void depositFKMoments(typename FKModel::level_t& level, FKModel& model, double const dt)
{
    using GridLayout = FKModel::gridlayout_type;
    core::Interpolator<FKModel::dimension, FKModel::interp_order> interpolate;

    auto& rm   = *model.resourcesManager;
    auto& ions = model.state.ions;

    for (auto& patch : rm.enumerate(level, ions))
        core::resetMoments(ions);

    forEachFKPopulation(level, model, "computeFKMoments", [&](auto const& patch, auto& pop) {
        auto const layout = amr::layoutFromPatch<GridLayout>(patch);
        core::HalfStepLeapfrog<FKModel::dimension> const leapfrog{layout.meshSize(), dt,
                                                                  maxFKDisplacement};
        for (auto const& particle : pop.domainParticles())
        {
            std::array const atIntegerTime{leapfrog.drifted(particle, -0.5 * dt)};
            interpolate(atIntegerTime, pop.particleDensity(), pop.flux(), layout);
        }
    });
}

// those of the plasma, from the complete ones of its populations
template<typename FKModel>
void sumFKMoments(typename FKModel::level_t& level, FKModel& model)
{
    auto& ions = model.state.ions;
    for (auto& patch : model.resourcesManager->enumerate(level, ions))
    {
        ions.computeChargeDensity();
        ions.computeBulkVelocity();
        ions.computeChargeFlux();
    }
}

/** The moments of a level that is alone. For the diagnostics only, the fields never read them. */
template<typename FKModel, typename Messenger>
void computeFKMoments(typename FKModel::level_t& level, FKModel& model, Messenger& messenger,
                      double const dt, double const time)
{
    PHARE_LOG_SCOPE(1, "computeFKMoments");

    auto& ions = model.state.ions;
    depositFKMoments(level, model, dt);
    TimeSetter{level, model, time}(ions);
    messenger.fillFluxBorders(ions, level, time);
    messenger.fillDensityBorders(ions, level, time);
    sumFKMoments(level, model);
}

} // namespace PHARE::solver

#endif
