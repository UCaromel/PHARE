#ifndef PHARE_AMR_SOLVERS_TIME_INTEGRATOR_POINT_VALUE_APPROXIMATION_HPP
#define PHARE_AMR_SOLVERS_TIME_INTEGRATOR_POINT_VALUE_APPROXIMATION_HPP

#include "amr/solvers/solver_mhd_field_evolvers.hpp"
#include "core/numerics/point_values_handler/point_value_state.hpp"
#include "core/numerics/point_values_handler/troubled_cell_detector.hpp"

#include "initializer/data_provider.hpp"

#include <stdexcept>
#include <string>
#include <tuple>

namespace PHARE::solver
{
template<typename MHDModel>
class SecondOrderPointValueApproximation
{
    using Dispatchers_t = Dispatchers<MHDModel>;

public:
    explicit SecondOrderPointValueApproximation(PHARE::initializer::PHAREDict const& /*dict*/) {}

    NO_DISCARD auto getCompileTimeResourcesViewList() { return std::tuple<>{}; }
    NO_DISCARD auto getCompileTimeResourcesViewList() const { return std::tuple<>{}; }

    void fillMessengerInfo(auto& /*info*/) const {}

    auto& averageStateToPointValues(MHDModel& model, auto& state, auto& /*bc*/,
                                    typename MHDModel::level_t& level, double const time,
                                    double const gamma, bool const computeCurrent)
    {
        typename Dispatchers_t::ToPrimitiveConverter_t{level, model}(state, gamma);
        TimeSetter{level, model, time}(state.rho, state.V, state.P);

        if (computeCurrent)
        {
            typename Dispatchers_t::Ampere_t{level, model}(state.B, state.J);
            TimeSetter{level, model, time}(state.B, state.J);
        }
        return state;
    }

    void pointValueFluxesToAverages(MHDModel&, auto&, auto&, typename MHDModel::level_t&,
                                    double) const
    {
    }
};


template<typename MHDModel>
class FourthOrderPointValueApproximation
{
    using Dispatchers_t = Dispatchers<MHDModel>;
    using VecField      = typename MHDModel::vecfield_type;

public:
    explicit FourthOrderPointValueApproximation(PHARE::initializer::PHAREDict const& dict)
        : limiter_{core::ConversionLimiterInfo::FROM(dict)}
    {
        // The point-value Etot of the Hydro form is known on the ghost box shrunk by
        // hydroEnergyShrink. The reconstruction is its only reader, and reads that far.
        auto const& options = MHDModel::gridlayout_type::options;
        auto const needed   = options.field_options.reconstruction_nghosts
                            + core::ConversionLimiterInfo::hydroEnergyShrink;
        if (limiter_.limitsHydroOnly() && options.field_ghost_width < needed)
            throw std::runtime_error(
                "conversion limiter on the hydrodynamic variables: this build has "
                + std::to_string(options.field_ghost_width) + " ghost layers, it needs "
                + std::to_string(needed));
    }

    NO_DISCARD auto getCompileTimeResourcesViewList()
    {
        return std::forward_as_tuple(pointValues_);
    }

    NO_DISCARD auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(pointValues_);
    }

    // the messenger fills the ghosts of the troubled cells only if they are published here
    void fillMessengerInfo(auto& info) const
    {
        if (limiter_.enabled())
            info.troubledCells = pointValues_.troubled.name();
    }

    // The ghosts of state are filled. With the limiter, each patch flags its own troubled cells
    // and gets the flags of its ghost cells from the patches that own them, so that two patches
    // convert a shared cell or face the same way.
    auto& averageStateToPointValues(MHDModel& model, auto& state, auto& bc,
                                    typename MHDModel::level_t& level, double const time,
                                    double const gamma, bool const computeCurrent)
    {
        typename Dispatchers_t::PointValue_t pointValue{level, model, limiter_};

        if (limiter_.enabled())
        {
            pointValue.detectTroubledCells(pointValues_, state, gamma);
            bc.fillTroubledCellGhosts(pointValues_.troubled, level, time);
        }

        pointValue.toPointValues(pointValues_, state, time);

        if (computeCurrent)
        {
            typename Dispatchers_t::AmperePV_t{level, model}(state.B, pointValues_.B,
                                                             pointValues_.J);
            TimeSetter{level, model, time}(pointValues_.J);
        }

        typename Dispatchers_t::ToPrimitiveConverter_t{level, model}.pointValuesOnShrinkedGhostBox(
            pointValues_, gamma, core::point_value_conversion_shrink);

        // STUDY ONLY (exp/o4-ripples): troubled cells take P from the 2-point projection of B
        if (limiter_.enabled() && core::RippleKnobs::get().proj2)
        {
            using GridLayout = typename MHDModel::gridlayout_type;
            using Scalar     = typename GridLayout::Scalar;
            constexpr auto dim = GridLayout::dimension;
            auto& rm           = *model.resourcesManager;
            for (auto& patch : rm.enumerate(level, pointValues_))
            {
                auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
                auto& pv          = pointValues_;
                core::Point<std::uint32_t, dim> amount;
                for (std::size_t i = 0; i < dim; ++i)
                    amount[i] = core::point_value_conversion_shrink;
                layout.evalOnShrinkedGhostBox(pv.rho, amount, [&](auto&... args) mutable {
                    core::MeshIndex<dim> const index{args...};
                    if (!(pv.troubled(index) > 0.))
                        return;
                    auto const r  = pv.rho(index);
                    auto const bx = GridLayout::template project<Scalar::Bx, Scalar::rho, 2>(
                        pv.B(core::Component::X), index);
                    auto const by = GridLayout::template project<Scalar::By, Scalar::rho, 2>(
                        pv.B(core::Component::Y), index);
                    auto const bz = GridLayout::template project<Scalar::Bz, Scalar::rho, 2>(
                        pv.B(core::Component::Z), index);
                    pv.P(index) = core::eosEtotToP(
                        gamma, r, pv.rhoV(core::Component::X)(index) / r,
                        pv.rhoV(core::Component::Y)(index) / r,
                        pv.rhoV(core::Component::Z)(index) / r, bx, by, bz, pv.Etot(index));
                });
            }
        }
        TimeSetter{level, model, time}(pointValues_.V, pointValues_.P);
        return pointValues_;
    }

    void pointValueFluxesToAverages(MHDModel& model, auto& fluxes, auto& E,
                                    typename MHDModel::level_t& level, double const time)
    {
        typename Dispatchers_t::PointValue_t{level, model, limiter_}.fluxesToAverages(pointValues_,
                                                                                      fluxes, E);
        TimeSetter{level, model, time}(E);
    }

private:
    core::PointValueState<VecField> pointValues_{};
    core::ConversionLimiterInfo limiter_;
};

} // namespace PHARE::solver

#endif
