#ifndef PHARE_CORE_NUMERICS_TIME_INTEGRATOR_COMPUTE_FLUXES_AND_SOURCES_HPP
#define PHARE_CORE_NUMERICS_TIME_INTEGRATOR_COMPUTE_FLUXES_AND_SOURCES_HPP

#include "core/inner_boundary/inner_bc_context.hpp"
#include "core/inner_boundary/inner_boundary_defs.hpp"
#include "mpi/mpi_utils.hpp"

#include "amr/solvers/solver_mhd_field_evolvers.hpp"

#include "core/numerics/godunov_fluxes/godunov_utils.hpp"
#include "core/numerics/constrained_transport/upwind_constrained_transport_utils.hpp"

#include "initializer/data_provider.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace PHARE::solver
{
template<typename FVMethodStrategy, typename MHDModel>
class ComputeFluxesAndSources
{
    using level_t = MHDModel::level_t;
    // using Layout        = MHDModel::gridlayout_type;
    using Dispatchers_t = Dispatchers<MHDModel>;

    using Ampere_t = Dispatchers_t::Ampere_t;

    using FVMethod_t     = Dispatchers_t::template FVMethod_t<FVMethodStrategy>;
    using FVMethodInfo_t = FVMethod_t::info_type;

    template<typename T>
    using Rec = FVMethod_t::template Rec<T>;

    using ConstrainedTransport_t
        = Dispatchers_t::template ConstrainedTransport_t<Rec, FVMethod_t::uct_coefficients>;
    using ConstrainedTransportInfo_t = ConstrainedTransport_t::info_type;

    using NonIdealElectricField_t = Dispatchers_t::NonIdealElectricField_t;
    using NonIdealInfo_t          = NonIdealElectricField_t::info_type;

    using IsothermalMHDPressureTerm_t = Dispatchers_t::IsothermalMHDPressureTerm_t;

    using ToPrimitiveConverter_t = Dispatchers_t::ToPrimitiveConverter_t;
    using ExternalFieldSource_t  = Dispatchers_t::ExternalFieldSource_t;

    using VecField    = MHDModel::vecfield_type;
    using Equations_t = FVMethod_t::Equations_t;


public:
    ComputeFluxesAndSources(PHARE::initializer::PHAREDict const& dict)
        : fVMethodInfo_{FVMethodInfo_t::FROM(dict["fv_method"])}
        , nonIdealInfo_{NonIdealInfo_t::FROM(dict["fv_method"])}
        , constrainedTransportInfo_{ConstrainedTransportInfo_t::FROM(dict["constrained_transport"])}
        , te_in_E_{cppdict::get_value(dict, "fv_method/electron_pressure_in_E", true)
                       ? fVMethodInfo_.te
                       : 0.}
        , to_primitive_gamma_{dict["to_primitive"]["heat_capacity_ratio"]}
        , to_primitive_te_{dict["to_primitive"]["electron_temperature"]}
    {
        // eta/nu are duplicated into both info structs
        assert(nonIdealInfo_.eta == constrainedTransportInfo_.eta
               && nonIdealInfo_.nu == constrainedTransportInfo_.nu);
    }

    void operator()(MHDModel& model, auto& state, auto& fluxes, auto& sources, auto& bc,
                    level_t& level, double const newTime)
    {
        if (model.hasInnerBoundary() and poisonGuardEnabled_())
            checkInactiveIsNeverRead_(model, state, fluxes, level);
        ToPrimitiveConverter_t{level, model}(state, to_primitive_gamma_, to_primitive_te_,
                                             model.positivityFloors);
        TimeSetter{level, model, newTime}(state.rho, state.rhoV, state.Etot1, state.V, state.P);

        if (nonIdealInfo_.isNonIdeal)
        {
            Ampere_t{level, model}(state.B1, state.J);
            TimeSetter{level, model, newTime}(state.B1, state.J);
            NonIdealElectricField_t{level, model, nonIdealInfo_}(non_ideal_electric_state_, state);
            IsothermalMHDPressureTerm_t{level, model, fVMethodInfo_.te}(non_ideal_electric_state_,
                                                                        state);
        }

        FVMethod_t{level, model, fVMethodInfo_}(ct_, non_ideal_electric_state_, state, fluxes);
        TimeSetter{level, model, newTime}(state.rho, state.V, state.P, state.J);

        ConstrainedTransport_t{level, model,
                               constrainedTransportInfo_}(ct_, non_ideal_electric_state_, state);

        if (model.hasInnerBoundary())
        {
            bc.fillElectricPatchGhosts(state.E, level, newTime);
            applyInnerBoundaryToElectricField_(model, state, level, newTime);
        }

        bc.fillElectricGhosts(state.E, level, newTime);
        ExternalFieldSource_t{level, model}(state, sources);
    }

    void registerResources(MHDModel& model)
    {
        model.resourcesManager->registerResources(ct_);
        model.resourcesManager->registerResources(non_ideal_electric_state_);
    }

    void allocate(MHDModel& model, auto& patch, double const allocateTime) const
    {
        model.resourcesManager->allocate(ct_, patch, allocateTime);
        model.resourcesManager->allocate(non_ideal_electric_state_, patch, allocateTime);
    }

private:
    static bool poisonGuardEnabled_()
    {
        static bool const enabled = [] {
            auto const* flag = std::getenv("PHARE_IB_POISON_GUARD");
            return flag != nullptr and std::string_view{flag} == "1";
        }();
        return enabled;
    }

    void checkInactiveIsNeverRead_(MHDModel& model, auto& state, auto& fluxes, level_t& level)
    {
        using GridLayout   = MHDModel::gridlayout_type;
        constexpr auto dim = GridLayout::dimension;
        using core::Component;
        using index_type = core::MeshIndex<dim>;
        constexpr std::array components{Component::X, Component::Y, Component::Z};
        double const nan    = std::numeric_limits<double>::quiet_NaN();
        auto& ibm           = *model.innerBoundaryManager;
        auto& rm            = *model.resourcesManager;
        auto const inactive = core::toDouble(core::ElemStatus::Inactive);

        struct Saved
        {
            std::vector<index_type> cells;
            std::vector<double> cellValues;
            std::array<std::vector<index_type>, 3> faces;
            std::array<std::vector<double>, 3> faceValues;
        };
        std::vector<Saved> saved;

        ToPrimitiveConverter_t{level, model}(state, to_primitive_gamma_, to_primitive_te_,
                                             model.positivityFloors);
        for (auto& patch : rm.enumerate(level, state, ibm))
        {
            auto const layout  = amr::layoutFromPatch<GridLayout>(*patch);
            auto const& status = ibm.getMeshData();
            auto& sv           = saved.emplace_back();
            auto const& cells  = status.cellStatusField();
            layout.evalOnGhostBox(cells, [&](auto const&... args) {
                index_type const idx{args...};
                if (cells(idx) != inactive)
                    return;
                sv.cells.push_back(idx);
                for (auto const c : components)
                    sv.cellValues.push_back(state.rhoV(c)(idx));
                sv.cellValues.push_back(state.Etot1(idx));
                for (auto const c : components)
                    state.V(c)(idx) = nan;
                state.P(idx) = nan;
            });
            for (std::size_t ic = 0; ic < 3; ++ic)
            {
                auto& B           = state.B1(components[ic]);
                auto const& faces = status.getStatusFieldFromCentering(layout.centering(B));
                layout.evalOnGhostBox(B, [&](auto const&... args) {
                    index_type const idx{args...};
                    if (faces(idx) != inactive)
                        return;
                    sv.faces[ic].push_back(idx);
                    sv.faceValues[ic].push_back(B(idx));
                    B(idx) = nan;
                });
            }
        }

        if (nonIdealInfo_.isNonIdeal)
        {
            Ampere_t{level, model}(state.B1, state.J);
            NonIdealElectricField_t{level, model, nonIdealInfo_}(non_ideal_electric_state_, state);
        }
        FVMethod_t{level, model, fVMethodInfo_}(ct_, non_ideal_electric_state_, state, fluxes);
        ConstrainedTransport_t{level, model,
                               constrainedTransportInfo_}(ct_, non_ideal_electric_state_, state);

        std::size_t hits = 0;
        std::size_t ip   = 0;
        for (auto& patch : rm.enumerate(level, state, fluxes, ibm))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            auto const& md    = ibm.getMeshData();
            auto count        = [&](auto const& field) {
                auto const& status = md.getStatusFieldFromCentering(layout.centering(field));
                layout.evalOnBox(field, [&](auto const&... args) {
                    index_type const idx{args...};
                    auto const s = status(idx);
                    if ((s == core::toDouble(core::ElemStatus::Fluid)
                         or s == core::toDouble(core::ElemStatus::Cut))
                        and std::isnan(field(idx)))
                        ++hits;
                });
            };
            std::apply(
                [&](auto&... flux) {
                    (
                        [&](auto& f) {
                            if constexpr (requires { f.components(); })
                                std::apply([&](auto&... comp) { (count(comp), ...); },
                                           f.components());
                            else
                                count(f);
                        }(flux),
                        ...);
                },
                fluxes.getCompileTimeResourcesViewList());
            for (auto const c : components)
                count(state.E(c));

            auto const& sv = saved[ip++];
            std::size_t k  = 0;
            for (auto const& idx : sv.cells)
            {
                for (auto const c : components)
                    state.rhoV(c)(idx) = sv.cellValues[k++];
                state.Etot1(idx) = sv.cellValues[k++];
            }
            for (std::size_t ic = 0; ic < 3; ++ic)
                for (std::size_t m = 0; m < sv.faces[ic].size(); ++m)
                    state.B1(components[ic])(sv.faces[ic][m]) = sv.faceValues[ic][m];
        }

        if (mpi::any(hits > 0))
            throw std::runtime_error("inner boundary poison guard: an evolved flux or edge E read "
                                     "an Inactive element on level "
                                     + std::to_string(level.getLevelNumber()));
    }

    void applyInnerBoundaryToElectricField_(MHDModel& model, auto& state, level_t& level,
                                            double const newTime)
    {
        using state_type = std::decay_t<decltype(state)>;
        using GridLayout = MHDModel::gridlayout_type;
        auto& ibm        = *model.innerBoundaryManager;
        amr::visitLevel<GridLayout>(
            level, *model.resourcesManager,
            [&](auto const& layout, auto&&, auto&&) {
                ibm.applyBC(state.E, layout,
                            core::InnerBCContext<state_type>{state, state, newTime, 0.});
                auto const& meshData = ibm.getMeshData();
                for (auto const c : {core::Component::X, core::Component::Y, core::Component::Z})
                {
                    auto& Ec           = state.E(c);
                    auto const& status = meshData.getStatusFieldFromCentering(layout.centering(Ec));
                    layout.evalOnBox(Ec, [&](auto&... args) {
                        core::MeshIndex<GridLayout::dimension> const idx{args...};
                        if (status(idx) == core::toDouble(core::ElemStatus::Inactive))
                            Ec(idx) = 0.;
                    });
                }
            },
            ibm, state);
    }

    FVMethodInfo_t fVMethodInfo_;
    NonIdealInfo_t nonIdealInfo_;
    ConstrainedTransportInfo_t constrainedTransportInfo_;

    core::UpwindConstrainedTransportState<VecField> ct_{};
    // the pressure term of the isothermal electrons in E, for te > 0. As a gradient it changes no B
    // but where some edges lack it, so it is left out at the border of two levels in a run with
    // both models (#1654), and with a body, which sets E on its own edges
    double const te_in_E_;
    // the state also holds the isothermal electron pressure field (E_pressure) when te_in_E_ > 0
    core::NonIdealElectricFieldState<VecField> non_ideal_electric_state_{nonIdealInfo_.isNonIdeal,
                                                                         te_in_E_};
    double to_primitive_gamma_;
    double const to_primitive_te_;
};
} // namespace PHARE::solver

#endif
