#ifndef PHARE_AMR_SOLVERS_SOLVER_MHD_FIELD_EVOLVERS_HPP
#define PHARE_AMR_SOLVERS_SOLVER_MHD_FIELD_EVOLVERS_HPP


#include "core/inner_boundary/inner_boundary_defs.hpp"
#include "core/numerics/time_integrator_utils.hpp"
#include "core/numerics/finite_volume_euler/finite_volume_euler.hpp"
#include "core/numerics/constrained_transport/non_ideal_electric_field.hpp"
#include "core/numerics/constrained_transport/upwind_constrained_transport.hpp"
#include "core/numerics/pressure_term/pressure_term_mhd.hpp"
#include "core/numerics/primite_conservative_converter/to_primitive_converter.hpp"

#include "amr/resources_manager/amr_utils.hpp"

#include "solver_field_evolvers.hpp"

#include <iostream>

namespace PHARE::solver
{


template<typename Model>
class ToPrimitiveTransformer
{
    using GridLayout = Model::gridlayout_type;
    using level_t    = Model::amr_types::level_t;
    using core_type  = core::ToPrimitiveConverter<GridLayout>;

public:
    explicit ToPrimitiveTransformer(level_t& level, auto& model)
        : level{level}
        , model{model}
    {
    }

    void operator()(auto& state, double const gamma, double const te,
                    core::PositivityFloors const& floors = {})
    {
        auto& rm = *model.resourcesManager;
        core::ClipCounts counts;
        for (auto& patch : rm.enumerate(level, state))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            counts += core_type{layout}(gamma, te, state.rho, state.rhoV, state.B1, state.Etot1,
                                        state.V, state.P, floors);
        }
        if (counts.density + counts.pressure > 0)
            std::cout << "PHARE_CLIPS level=" << level.getLevelNumber()
                      << " density=" << counts.density << " pressure=" << counts.pressure << "\n";
    }

    level_t& level;
    Model& model;
};
template<typename Model>
ToPrimitiveTransformer(typename Model::amr_types::level_t&, Model&)
    -> ToPrimitiveTransformer<Model>;




template<typename Model, typename FVMethod>
class FVMethodTransformer
{
    using GridLayout = Model::gridlayout_type;
    using level_t    = Model::amr_types::level_t;
    using core_type  = FVMethod;

public:
    using info_type   = core_type::Info_t;
    using Equations_t = core_type::Equations_t;

    template<typename T>
    using Rec = core_type::template Rec<T>;

    constexpr static auto uct_coefficients = core_type::uct_coefficients;

    explicit FVMethodTransformer(level_t& level, auto& model, info_type const& info)
        : level{level}
        , model{model}
        , info{info}
    {
    }


    void operator()(auto& ct_state, auto& non_ideal_electric_state, auto& state, auto& fluxes)
    {
        auto& rm = *model.resourcesManager;
        if (model.hasInnerBoundary())
        {
            auto& ibm = *model.innerBoundaryManager;
            for (auto& patch : rm.enumerate(level, ct_state, non_ideal_electric_state, state,
                                            fluxes, model.externalFieldManager.state(), ibm))
            {
                auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
                core_type finite_volume_method{info, layout};
                model.externalFieldManager.state().visitB0([&](auto const& B0) {
                    finite_volume_method(ct_state, non_ideal_electric_state, state, B0, fluxes);
                    finite_volume_method.degrade_fluxes_near_inner_boundary(
                        ct_state, non_ideal_electric_state, ibm.getMeshData(), state, B0, fluxes,
                        ibm.nearBodyScheme(layout));
                });
            }
            return;
        }
        for (auto& patch : rm.enumerate(level, ct_state, non_ideal_electric_state, state, fluxes,
                                        model.externalFieldManager.state()))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core_type finite_volume_method{info, layout};
            model.externalFieldManager.state().visitB0([&](auto const& B0) {
                finite_volume_method(ct_state, non_ideal_electric_state, state, B0, fluxes);
            });
        }
    }

    level_t& level;
    Model& model;
    info_type const& info;
};



template<typename Model>
class FiniteVolumeEulerTransformer
{
    using GridLayout = Model::gridlayout_type;
    using level_t    = Model::amr_types::level_t;
    using core_type  = core::FiniteVolumeEuler<GridLayout>;

public:
    explicit FiniteVolumeEulerTransformer(level_t& level, auto& model)
        : level{level}
        , model{model}
    {
    }

    void operator()(Model::state_type& state, Model::state_type& statenew, auto& fluxes,
                    double const dt)
    {
        auto& rm = *model.resourcesManager;
        if (model.hasInnerBoundary())
        {
            auto& ibm = *model.innerBoundaryManager;
            for (auto& patch : rm.enumerate(level, state, statenew, fluxes, ibm))
            {
                auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
                core_type{layout}(state, statenew, fluxes, dt, evolvedCells_(ibm));
            }
            return;
        }
        for (auto& patch : rm.enumerate(level, state, statenew, fluxes))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core_type{layout}(state, statenew, fluxes, dt);
        }
    }

    // with the fluxes A + w B, see core::FiniteVolumeEuler
    void operator()(Model::state_type& state, Model::state_type& statenew, auto& A, double const w,
                    auto& B, double const dt)
    {
        auto& rm = *model.resourcesManager;
        if (model.hasInnerBoundary())
        {
            auto& ibm = *model.innerBoundaryManager;
            for (auto& patch : rm.enumerate(level, state, statenew, A, B, ibm))
            {
                auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
                core_type{layout}(state, statenew, A, w, B, dt, evolvedCells_(ibm));
            }
            return;
        }
        for (auto& patch : rm.enumerate(level, state, statenew, A, B))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core_type{layout}(state, statenew, A, w, B, dt);
        }
    }

private:
    static auto evolvedCells_(auto const& ibm)
    {
        return [&cellStatus = ibm.getMeshData().cellStatusField()](auto const& first) {
            double const* status  = &cellStatus(first);
            double const ghost    = core::toDouble(core::ElemStatus::Ghost);
            double const inactive = core::toDouble(core::ElemStatus::Inactive);
            return [status, ghost, inactive](std::uint32_t const k) {
                return (status[k] != ghost) & (status[k] != inactive);
            };
        };
    }

public:
    level_t& level;
    Model& model;
};
template<typename Model>
FiniteVolumeEulerTransformer(typename Model::amr_types::level_t&, Model&)
    -> FiniteVolumeEulerTransformer<Model>;




template<typename Model>
class NonIdealElectricFieldTransformer
{
    using GridLayout = Model::gridlayout_type;
    using level_t    = Model::amr_types::level_t;
    using core_type  = core::NonIdealElectricField<GridLayout>;

public:
    using info_type = core_type::Info_t;

    explicit NonIdealElectricFieldTransformer(level_t& level, Model& model, info_type const& info)
        : level{level}
        , model{model}
        , info{info}
    {
    }

    void operator()(auto& non_ideal_electric_state, auto& mhd_state)
    {
        auto& rm = *model.resourcesManager;
        for (auto& patch : rm.enumerate(level, non_ideal_electric_state, mhd_state,
                                        model.externalFieldManager.state()))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            model.externalFieldManager.state().visitB0([&](auto const& B0) {
                core_type{info, layout}(non_ideal_electric_state, mhd_state, B0);
            });
        }
    }

    level_t& level;
    Model& model;
    info_type const& info;
};




template<typename Model>
class IsothermalMHDPressureTermTransformer
{
    using GridLayout = Model::gridlayout_type;
    using level_t    = Model::amr_types::level_t;
    using core_type  = core::IsothermalMHDPressureTerm<GridLayout>;

public:
    explicit IsothermalMHDPressureTermTransformer(level_t& level, Model& model, double const te)
        : level{level}
        , model{model}
        , te{te}
    {
    }

    void operator()(auto& non_ideal_electric_state, auto& mhd_state)
    {
        if (!non_ideal_electric_state.hasPressureTerm())
            return;

        auto& rm = *model.resourcesManager;
        for (auto& patch : rm.enumerate(level, non_ideal_electric_state, mhd_state))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core_type{te}(layout, mhd_state.rho, non_ideal_electric_state.E_pressure());
        }
    }

    level_t& level;
    Model& model;
    double const te;
};




template<typename GridLayout, typename Model, template<typename> typename Reconstruction,
         auto UCTCoefs>
class ConstrainedTransportTransformer
{
    using level_t   = Model::amr_types::level_t;
    using core_type = core::UpwindConstrainedTransport<GridLayout, Reconstruction, UCTCoefs>;

public:
    using info_type = core_type::Info_t;

    explicit ConstrainedTransportTransformer(level_t& level, auto& model, info_type const& info)
        : level{level}
        , model{model}
        , info{info}
    {
    }

    void operator()(auto& ct_state, auto& non_ideal_electric_state, auto& mhd_state)
    {
        auto& rm = *model.resourcesManager;
        if (model.hasInnerBoundary())
        {
            auto& ibm = *model.innerBoundaryManager;
            for (auto& patch : rm.enumerate(level, ct_state, non_ideal_electric_state, mhd_state,
                                            model.externalFieldManager.state(), ibm))
            {
                auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
                core_type constrained_transport_{info, layout};
                model.externalFieldManager.state().visitB0([&](auto const& B0) {
                    constrained_transport_(ct_state, non_ideal_electric_state, mhd_state, B0);
                    constrained_transport_.degrade_E_near_inner_boundary(
                        ct_state, non_ideal_electric_state, mhd_state, B0, ibm.getMeshData(),
                        ibm.nearBodyScheme(layout));
                });
            }
            return;
        }
        for (auto& patch : rm.enumerate(level, ct_state, non_ideal_electric_state, mhd_state,
                                        model.externalFieldManager.state()))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core_type constrained_transport_{info, layout};
            model.externalFieldManager.state().visitB0([&](auto const& B0) {
                constrained_transport_(ct_state, non_ideal_electric_state, mhd_state, B0);
            });
        }
    }


    level_t& level;
    Model& model;
    info_type const info;
};




template<typename Model>
class ExternalFieldSourceTransformer
{
    using GridLayout = Model::gridlayout_type;
    using level_t    = Model::amr_types::level_t;

public:
    explicit ExternalFieldSourceTransformer(level_t& level, Model& model)
        : level{level}
        , model{model}
    {
    }

    void operator()(Model::state_type& state, auto& sources)
    {
        auto& rm       = *model.resourcesManager;
        auto& external = model.externalFieldManager.state();

        for (auto& patch : rm.enumerate(level, state, sources, external))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            external.visitDB0dt([&](auto const& dB0dt) {
                for (auto const c : {core::Component::X, core::Component::Y, core::Component::Z})
                {
                    auto& s        = sources.B1_source(c);
                    auto const& dc = dB0dt(c);
                    layout.evalOnBox(s, [&](auto&... args) { s(args...) = -dc(args...); });
                }

                layout.evalOnBox(sources.Etot_source, [&](auto&... args) {
                    sources.Etot_source(args...) = -dotOnCellCenter_(dB0dt, state.B1, {args...});
                });
            });
        }
    }

private:
    static auto dotOnCellCenter_(auto const& A, auto const& B,
                                 core::MeshIndex<GridLayout::dimension> index)
    {
        using Scalar = core::MHDQuantity::Scalar;

        auto const ax
            = GridLayout::template project<Scalar::Bx, Scalar::rho>(A(core::Component::X), index);
        auto const ay
            = GridLayout::template project<Scalar::By, Scalar::rho>(A(core::Component::Y), index);
        auto const az
            = GridLayout::template project<Scalar::Bz, Scalar::rho>(A(core::Component::Z), index);
        auto const bx
            = GridLayout::template project<Scalar::Bx, Scalar::rho>(B(core::Component::X), index);
        auto const by
            = GridLayout::template project<Scalar::By, Scalar::rho>(B(core::Component::Y), index);
        auto const bz
            = GridLayout::template project<Scalar::Bz, Scalar::rho>(B(core::Component::Z), index);

        return ax * bx + ay * by + az * bz;
    }

    level_t& level;
    Model& model;
};




template<typename Model>
class RKUtilsTransformer
{
    using GridLayout = Model::gridlayout_type;
    using level_t    = Model::amr_types::level_t;
    using core_type  = core::RKUtils<GridLayout>;

public:
    void operator()(Model::state_type& res, auto... pairs)
    {
        auto& rm = *model.resourcesManager;
        for (auto& patch : rm.enumerate(level, res, pairs.state...))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core_type{layout}(res, pairs...);
        }
    }


    level_t& level;
    Model& model;
};


template<typename Model>
struct Dispatchers : FieldEvolverDispatchers<Model>
{
    using GridLayout = Model::gridlayout_type;

    // Ampere_t and Faraday_t inherited from FieldEvolverDispatchers<Model>

    using ToPrimitiveConverter_t = ToPrimitiveTransformer<Model>;

    template<typename FVMethodStrategy>
    using FVMethod_t = FVMethodTransformer<Model, FVMethodStrategy>;

    using FiniteVolumeEuler_t = FiniteVolumeEulerTransformer<Model>;

    using NonIdealElectricField_t = NonIdealElectricFieldTransformer<Model>;

    using ExternalFieldSource_t = ExternalFieldSourceTransformer<Model>;
    using IsothermalMHDPressureTerm_t = IsothermalMHDPressureTermTransformer<Model>;

    template<template<typename> typename Reconstruction, auto UCTCoefs>
    using ConstrainedTransport_t
        = ConstrainedTransportTransformer<GridLayout, Model, Reconstruction, UCTCoefs>;

    using RKUtils_t = RKUtilsTransformer<Model>;
};



}; // namespace PHARE::solver

#endif // PHARE_AMR_SOLVERS_SOLVER_MHD_FIELD_EVOLVERS_HPP
