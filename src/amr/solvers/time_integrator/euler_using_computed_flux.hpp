#ifndef PHARE_CORE_NUMERICS_TIME_INTEGRATOR_EULER_USING_COMPUTED_FLUX_HPP
#define PHARE_CORE_NUMERICS_TIME_INTEGRATOR_EULER_USING_COMPUTED_FLUX_HPP


#include "core/inner_boundary/inner_bc_context.hpp"
#include "amr/solvers/solver_mhd_field_evolvers.hpp"

namespace PHARE::solver
{
template<typename MHDModel>
class EulerUsingComputedFlux
{
    using level_t = MHDModel::level_t;
    // using Layout        = MHDModel::gridlayout_type;
    using Dispatchers_t = Dispatchers<MHDModel>;

    using FiniteVolumeEuler_t = Dispatchers_t::FiniteVolumeEuler_t;
    using Faraday_t           = Dispatchers_t::Faraday_t;
    using GridLayout          = MHDModel::gridlayout_type;

public:
    EulerUsingComputedFlux() {}

    // we provide dt here because we sometimes need it to be different from newTime-currentTime, for
    // example in the case of some rk integration methods
    void operator()(MHDModel& model, auto& state, auto& statenew, auto& E, auto& fluxes,
                    auto& sources, auto& bc, level_t& level, double const newTime, double const dt)
    {
        FiniteVolumeEuler_t{level, model}(state, statenew, fluxes, dt);
        finish_(model, state, statenew, E, sources, bc, level, newTime, dt);
    }

    // with the fluxes A + w B, formed face by face instead of stored
    void operator()(MHDModel& model, auto& state, auto& statenew, auto& E, auto& A, double const w,
                    auto& B, auto& sources, auto& bc, level_t& level, double const newTime,
                    double const dt)
    {
        FiniteVolumeEuler_t{level, model}(state, statenew, A, w, B, dt);
        finish_(model, state, statenew, E, sources, bc, level, newTime, dt);
    }

private:
    void finish_(MHDModel& model, auto& state, auto& statenew, auto& E, auto& sources, auto& bc,
                 level_t& level, double const newTime, double const dt)
    {
        TimeSetter{level, model, newTime}(state.rho, state.rhoV, state.Etot1);

        Faraday_t{level, model}(state.B1, E, statenew.B1, dt);

        applySources_(model, statenew, sources, level, dt);

        TimeSetter{level, model, newTime}(statenew.B1);

        model.updateExternalField(level, newTime);

        if (model.hasInnerBoundary())
            setSafeState_(model, statenew, level);

        bc.fillStateGhosts(statenew, level, newTime);

        if (model.hasInnerBoundary())
        {
            applyInnerBoundaryToMoments_(model, state, statenew, level, newTime, dt);
            bc.exchangeInnerBoundaryMoments(model, statenew, level, newTime);
        }
    }

public:
    void applyInnerBoundary(MHDModel& model, auto& state, auto& bc, level_t& level,
                            double const time)
    {
        if (!model.hasInnerBoundary())
            return;
        applyInnerBoundaryToMoments_(model, state, state, level, time, 0.);
        bc.exchangeInnerBoundaryMoments(model, state, level, time);
    }

private:
    void setSafeState_(MHDModel& model, auto& statenew, level_t& level)
    {
        auto& ibm = *model.innerBoundaryManager;
        amr::visitLevel<GridLayout>(
            level, *model.resourcesManager,
            [&](auto const& layout, auto&&, auto&&) {
                ibm.setSafeState(statenew.B1, layout);
                ibm.setSafeState(statenew.rho, layout);
                ibm.setSafeState(statenew.rhoV, layout);
                ibm.setSafeState(statenew.Etot1, layout);
            },
            ibm, statenew);
    }

    void applyInnerBoundaryToMoments_(MHDModel& model, auto& state, auto& statenew, level_t& level,
                                      double const newTime, double const dt)
    {
        using state_type = std::decay_t<decltype(statenew)>;
        auto& ibm        = *model.innerBoundaryManager;
        auto const& ext  = model.externalFieldManager.state();
        amr::visitLevel<GridLayout>(
            level, *model.resourcesManager,
            [&](auto const& layout, auto&&, auto&&) {
                ibm.applyToMoments(layout, core::InnerBCContext<state_type>{
                                               statenew, state, newTime, dt,
                                               ext.isEnabled() ? &ext.B0() : nullptr});
            },
            ibm, state, statenew, model.externalFieldManager.state());
    }

    void applySources_(MHDModel& model, auto& statenew, auto& sources, level_t& level,
                       double const dt)
    {
        auto& rm = *model.resourcesManager;
        for (auto& patch : rm.enumerate(level, statenew, sources))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);

            auto& Etot1    = statenew.Etot1;
            auto const& sE = sources.Etot_source;
            layout.evalOnBox(Etot1, [&](auto&... args) { Etot1(args...) += dt * sE(args...); });

            for (auto const c : {core::Component::X, core::Component::Y, core::Component::Z})
            {
                auto& B1c       = statenew.B1(c);
                auto const& sBc = sources.B1_source(c);
                layout.evalOnBox(B1c, [&](auto&... args) { B1c(args...) += dt * sBc(args...); });
            }
        }
    }
};


} // namespace PHARE::solver

#endif
