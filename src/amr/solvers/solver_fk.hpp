#ifndef PHARE_SOLVER_FK_HPP
#define PHARE_SOLVER_FK_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep
#include "core/models/quantities/hybrid_quantities.hpp"
#include "core/numerics/ampere/ampere_maxwell.hpp"
#include "core/numerics/interpolator/interpolator.hpp"
#include "core/numerics/ion_updater/ion_updater.hpp"
#include "core/numerics/pusher/half_step_leapfrog.hpp"

#include "amr/solvers/solver.hpp"
#include "amr/solvers/fk_particles.hpp"
#include "amr/solvers/particle_level_boxings.hpp"
#include "amr/messengers/hybrid_messenger.hpp"
#include "amr/messengers/hybrid_messenger_info.hpp"
#include "amr/resources_manager/amr_utils.hpp"
#include "amr/solvers/solver_field_evolvers.hpp"
#include "amr/physical_models/physical_model.hpp"

#include <SAMRAI/hier/Patch.h>
#include <SAMRAI/hier/PatchLevel.h>

#include <cmath>
#include <memory>
#include <string>
#include <stdexcept>


namespace PHARE::solver
{
/**
 * @brief SolverFK advances a fully kinetic model with an explicit leapfrog. At the start of the
 * step from n to n+1 it holds B^n, E^{n-1/2} and the particles as (x^{n+1/2}, v^n): the stored
 * position is half a step ahead of the velocity, where the fields are gathered. One step is
 *
 *  1. J^n by Esirkepov along the paths x^{n-1/2} -> x^{n+1/2}, x^{n-1/2} = x^{n+1/2} - dt v^n
 *  2. E^{n+1/2} = E^{n-1/2} + dt c^2 (curl B^n - J^n)
 *  3. B^{n+1/2} = B^n - (dt/2) curl E^{n+1/2}
 *  4. v^{n+1} from E^{n+1/2} and B^{n+1/2} at x^{n+1/2}, then x^{n+3/2} = x^{n+1/2} + dt v^{n+1}
 *  5. B^{n+1} = B^n - dt curl E^{n+1/2}
 *
 * The model E is labelled with its own time t_{n+1/2}, J with t_n. The particle diagnostics dump
 * the stored positions, half a step after their time label; the moments are deposited at the time
 * of the label. The deposit conserves charge: the residual of Gauss's law div E - c^2 rho, both at
 * n+1/2, keeps its initial value.
 *
 * One level only.
 */
template<typename FKModel, typename AMR_Types>
class SolverFK : public ISolver<AMR_Types>
{
private:
    static constexpr auto dimension    = FKModel::dimension;
    static constexpr auto interp_order = FKModel::interp_order;

    using Electromag       = FKModel::electromag_type;
    using Ions             = FKModel::ions_type;
    using GridLayout       = FKModel::gridlayout_type;
    using IPhysicalModel_t = IPhysicalModel<AMR_Types>;
    using IMessenger       = amr::IMessenger<IPhysicalModel_t>;
    using Messenger        = amr::HybridMessenger<FKModel>;
    using Faraday_t        = FaradayLevelTransformer<FKModel>;

    // E^{n+1/2} and B^{n+1/2}, the fields the particles are pushed with
    Electromag electromagHalf_{"EMHalf"};


public:
    using patch_t     = AMR_Types::patch_t;
    using level_t     = AMR_Types::level_t;
    using hierarchy_t = AMR_Types::hierarchy_t;

    // the updater only gives the boxes their particle selectors
    using Boxings_t = ParticleLevelBoxings<core::IonUpdater<Ions, Electromag, GridLayout>,
                                           GridLayout, AMR_Types>;


    explicit SolverFK(PHARE::initializer::PHAREDict const& /*dict*/)
        : ISolver<AMR_Types>{"FK"}
    {
    }

    ~SolverFK() override = default;


    std::string modelName() const override { return FKModel::model_name; }

    void fillMessengerInfo(std::unique_ptr<amr::IMessengerInfo> const& info) const override
    {
        auto& fkInfo = dynamic_cast<amr::HybridMessengerInfo&>(*info);

        fkInfo.ghostElectric.emplace_back(electromagHalf_.E.name());
        fkInfo.ghostMagnetic.emplace_back(electromagHalf_.B.name());

        // the messenger asks for the fields of a reflux, never done on one level
        fkInfo.refluxElectric  = electromagHalf_.E.name();
        fkInfo.fluxSumElectric = electromagHalf_.E.name();
    }

    void registerResources(IPhysicalModel_t& model) override
    {
        dynamic_cast<FKModel&>(model).resourcesManager->registerResources(electromagHalf_);
    }

    void allocate(IPhysicalModel_t& model, patch_t& patch, double const allocateTime) const override
    {
        dynamic_cast<FKModel&>(model).resourcesManager->allocate(electromagHalf_, patch,
                                                                 allocateTime);
    }

    void prepareStep(IPhysicalModel_t& /*model*/, level_t& /*level*/,
                     double const /*currentTime*/) override
    {
    }

    void resetFluxSum(IPhysicalModel_t& /*model*/, level_t& /*level*/) override {}

    void accumulateFluxSum(IPhysicalModel_t& /*model*/, level_t& /*level*/,
                           double const /*coef*/) override
    {
        throw std::runtime_error("SolverFK: refinement is not supported");
    }

    void reflux(IPhysicalModel_t& /*model*/, level_t& /*level*/, IMessenger& /*messenger*/,
                double const /*time*/) override
    {
        throw std::runtime_error("SolverFK: refinement is not supported");
    }

    double computeStableDt(IPhysicalModel_t& /*model*/, level_t& /*level*/,
                           CFLNumbers const& /*cflNumbers*/) override
    {
        throw std::runtime_error("SolverFK: adaptive time stepping is not supported");
    }

    void advanceLevel(hierarchy_t const& hierarchy, int const levelNumber, IPhysicalModel_t& model,
                      IMessenger& fromCoarserMessenger, double const currentTime,
                      double const newTime) override;

    void onRegrid() override { boxings_.clear(); }


    NO_DISCARD auto getCompileTimeResourcesViewList()
    {
        return std::forward_as_tuple(electromagHalf_);
    }

    NO_DISCARD auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(electromagHalf_);
    }


private:
    Boxings_t boxings_;
};



template<typename FKModel, typename AMR_Types>
void SolverFK<FKModel, AMR_Types>::advanceLevel(hierarchy_t const& hierarchy, int const levelNumber,
                                                IPhysicalModel_t& level_model,
                                                IMessenger& fromCoarserMessenger,
                                                double const currentTime, double const newTime)
{
    PHARE_LOG_SCOPE(1, "SolverFK::advanceLevel");

    if (levelNumber != 0)
        throw std::runtime_error("SolverFK: refinement is not supported");

    auto& model     = dynamic_cast<FKModel&>(level_model);
    auto& messenger = dynamic_cast<Messenger&>(fromCoarserMessenger);
    auto& level     = boxings_.setup_level(hierarchy, levelNumber);
    auto& rm        = *model.resourcesManager;
    auto& E         = model.state.electromag.E;
    auto& B         = model.state.electromag.B;
    auto& J         = model.state.J;
    auto const dt   = newTime - currentTime;

    // E^{n-1/2} was built with this dt: by the level initializer from the input time step, or by
    // the previous step. A different dt would silently break the half step staggering.
    for (auto& patch : level)
        for (auto const time : rm.getTimes(E, *patch))
            if (std::abs(time - (currentTime - 0.5 * dt)) > 1e-6 * dt)
                throw std::runtime_error("SolverFK: E is not at t - dt/2, the time step changed");

    auto const halfTime = 0.5 * (currentTime + newTime);

    // 1. J^n
    depositFKCurrent(level, model, messenger, dt, /*from=*/1., /*to=*/0., currentTime);

    // 2. E^{n+1/2}
    for (auto& patch : rm.enumerate(level, B, J, E))
        core::AmpereMaxwell{amr::layoutFromPatch<GridLayout>(*patch), model.c2()}(B, J, E, dt);
    TimeSetter{level, model, halfTime}(E);
    messenger.fillElectricGhosts(E, level, halfTime);

    // 3. B^{n+1/2}, and the E^{n+1/2} copy the particles are pushed with
    auto const halfDt = 0.5 * dt;
    Faraday_t{level, model}(B, E, electromagHalf_.B, halfDt);
    for (auto& patch : rm.enumerate(level, E, electromagHalf_))
        electromagHalf_.E.copyData(E);
    TimeSetter{level, model, halfTime}(electromagHalf_.B, electromagHalf_.E);
    messenger.fillMagneticGhosts(electromagHalf_.B, level, halfTime);

    // 4. particles
    core::Interpolator<dimension, interp_order> interpolator;
    moveFKParticles(
        level, model, messenger, boxings_[levelNumber].patches, newTime,
        [&](auto const& patch, auto& pop) {
            auto const layout = amr::layoutFromPatch<GridLayout>(patch);
            core::HalfStepLeapfrog<dimension>{layout.meshSize(), dt, maxFKDisplacement}(
                pop.domainParticles(), electromagHalf_, pop.charge(), pop.mass(), interpolator,
                layout);
        },
        electromagHalf_);
    computeFKMoments(level, model, messenger, dt, newTime);

    // 5. B^{n+1}
    Faraday_t{level, model}(B, E, B, dt);
    TimeSetter{level, model, newTime}(B);
    messenger.fillMagneticGhosts(B, level, newTime);
}

} // namespace PHARE::solver


#endif
