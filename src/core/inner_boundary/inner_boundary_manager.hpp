#ifndef PHARE_CORE_INNER_BOUNDARY_INNER_BOUNDARY_MANAGER_HPP
#define PHARE_CORE_INNER_BOUNDARY_INNER_BOUNDARY_MANAGER_HPP

#include "initializer/data_provider.hpp"
#include "initializer/dict_utils.hpp"

#include "core/data/field/field_traits.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/data/vecfield/vecfield.hpp"
#include "core/inner_boundary/inner_bc_context.hpp"
#include "core/inner_boundary/inner_boundary_condition_factory.hpp"
#include "core/inner_boundary/inner_boundary_defs.hpp"
#include "core/inner_boundary/inner_boundary_factory.hpp"
#include "core/inner_boundary/inner_boundary_geometry.hpp"
#include "core/inner_boundary/inner_boundary_mesh_classifier.hpp"
#include "core/inner_boundary/inner_boundary_mesh_data.hpp"
#include "core/inner_boundary/sphere_inner_boundary.hpp"
#include "core/models/external_field_updater_defs.hpp"
#include "core/numerics/primite_conservative_converter/mhd_conversion.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace PHARE::core
{

template<typename PhysicalQuantityT, IsField FieldT, typename GridLayoutT, typename PhysicalStateT>
class InnerBoundaryManager
{
public:
    static constexpr std::size_t dimension = GridLayoutT::dimension;

    using vecfield_type   = VecField<FieldT, PhysicalQuantityT>;
    using scalar_qty      = PhysicalQuantityT::Scalar;
    using vector_qty      = PhysicalQuantityT::Vector;
    using geometry_type   = InnerBoundaryGeometry<dimension>;
    using mesh_data_type  = InnerBoundaryMeshData<dimension, PhysicalQuantityT>;
    using classifier_type = InnerBoundaryMeshClassifier<dimension, GridLayoutT, PhysicalQuantityT>;
    using context_type    = InnerBCContext<PhysicalStateT>;
    using scalar_bc_type  = FieldInnerBoundaryCondition<FieldT, GridLayoutT, PhysicalStateT>;
    using vector_bc_type  = FieldInnerBoundaryCondition<vecfield_type, GridLayoutT, PhysicalStateT>;
    using scalar_bc_map_type = std::unordered_map<scalar_qty, std::unique_ptr<scalar_bc_type>>;
    using vector_bc_map_type = std::unordered_map<vector_qty, std::unique_ptr<vector_bc_type>>;
    using factory_type
        = InnerBoundaryConditionFactory<PhysicalQuantityT, FieldT, GridLayoutT, PhysicalStateT>;

    InnerBoundaryManager() = delete;

    struct SafeStateValues
    {
        double density{1.};
        double pressure{1.};
        std::array<double, 3> velocity{0., 0., 0.};
        std::array<double, 3> B1{0., 0., 0.};
    };

    InnerBoundaryManager(std::unique_ptr<geometry_type> geometry,
                         InnerBoundaryConditionType conditionType,
                         std::vector<scalar_qty> const& scalarQuantities,
                         std::vector<vector_qty> const& vectorQuantities, double gamma, double te,
                         FixedStateValues const& fixedState, SafeStateValues const& safe = {},
                         ElectricFieldCondition electricField = ElectricFieldCondition::Zero,
                         ParallelVelocity parallelVelocity    = ParallelVelocity::ZeroGradient)
        : geometry_{std::move(geometry)}
        , meshData_{geometry_->name()}
        , gamma_{gamma}
        , te_{te}
    {
        factory_type::create(conditionType, scalarQuantities, vectorQuantities, scalarBCs_,
                             vectorBCs_, gamma_, te_, fixedState, electricField, parallelVelocity);
        buildSafeState_(safe);
        needsMomentExchange_ = computeNeedsMomentExchange_();
    }

    NO_DISCARD bool needsMomentExchange() const { return needsMomentExchange_; }

    NO_DISCARD bool needsMomentExchange(scalar_qty const qty) const
    {
        if (qty == scalar_qty::Etot1)
            return etot1Partial_();
        return partial_(scalarBCs_, qty);
    }

    NO_DISCARD bool needsMomentExchange(vector_qty const qty) const
    {
        return partial_(vectorBCs_, qty);
    }

    void markUncomputedMoments(GridLayoutT const& layout, PhysicalStateT& state,
                               std::vector<double>& saved)
    {
        forEachUncomputedMoment_(layout, state, [&](auto& field, auto& ghost) {
            auto& value = field(ghost.index);
            saved.push_back(value);
            value = std::numeric_limits<double>::quiet_NaN();
        });
        forEachGhostRegionInactive_(layout, state, [&](auto& value) {
            saved.push_back(value);
            value = std::numeric_limits<double>::quiet_NaN();
        });
    }

    std::size_t restoreUncomputedMoments(GridLayoutT const& layout, PhysicalStateT& state,
                                         std::vector<double> const& saved)
    {
        std::size_t stale = 0;
        for (auto& ghosts : meshData_.ghostElemsData)
            for (auto& ghost : ghosts)
                ghost.stale = false;

        std::size_t k = 0;
        forEachUncomputedMoment_(layout, state, [&](auto& field, auto& ghost) {
            auto& value = field(ghost.index);
            if (std::isnan(value))
            {
                value       = saved[k];
                ghost.stale = true;
                ++stale;
            }
            ++k;
        });
        forEachGhostRegionInactive_(layout, state, [&](auto& value) {
            if (std::isnan(value))
                value = saved[k];
            ++k;
        });
        return stale;
    }

    static std::unique_ptr<InnerBoundaryManager>
    create(initializer::PHAREDict const& dict, std::vector<scalar_qty> const& scalarQuantities,
           std::vector<vector_qty> const& vectorQuantities, double gamma, double te)
    {
        if (!dict.contains("inner_boundary"))
            return nullptr;

        auto geometry = InnerBoundaryFactory<dimension>::create(dict);
        if (!geometry)
            return nullptr;

        auto const& ibDict  = dict["inner_boundary"];
        auto const typeName = ibDict["condition_type"].template to<std::string>();
        auto const condType = getInnerBoundaryConditionTypeFromString(typeName);

        if (condType == InnerBoundaryConditionType::FixedDensity)
        {
            if (!ibDict.contains("density"))
                throw std::runtime_error("inner_boundary: fixed-density requires density");
            if (ibDict.contains("pressure"))
                throw std::runtime_error("inner_boundary: fixed-density does not take pressure");
        }
        else if (!ibDict.contains("density") || !ibDict.contains("pressure"))
            throw std::runtime_error("inner_boundary: " + typeName
                                     + " requires density and pressure");
        FixedStateValues const fixedState{
            ibDict["density"].template to<double>(),
            ibDict.contains("pressure") ? ibDict["pressure"].template to<double>() : 0.0};

        SafeStateValues safe{};
        if (ibDict.contains("inactive_safe_state"))
        {
            auto const& ss = ibDict["inactive_safe_state"];
            safe.density   = cppdict::get_value(ss, "density", 1.0);
            safe.pressure  = cppdict::get_value(ss, "pressure", 1.0);
            safe.velocity  = {cppdict::get_value(ss, "velocity/x", 0.0),
                              cppdict::get_value(ss, "velocity/y", 0.0),
                              cppdict::get_value(ss, "velocity/z", 0.0)};
            safe.B1 = {cppdict::get_value(ss, "B1/x", 0.0), cppdict::get_value(ss, "B1/y", 0.0),
                       cppdict::get_value(ss, "B1/z", 0.0)};
        }

        auto const electricField = getElectricFieldConditionFromString(
            ibDict.contains("electric_field") ? ibDict["electric_field"].template to<std::string>()
                                              : std::string{"zero"});

        auto const parallelVelocity = getParallelVelocityFromString(
            ibDict.contains("parallel_velocity")
                ? ibDict["parallel_velocity"].template to<std::string>()
                : std::string{"zero-gradient"});

        return std::make_unique<InnerBoundaryManager>(
            std::move(geometry), condType, scalarQuantities, vectorQuantities, gamma, te,
            fixedState, safe, electricField, parallelVelocity);
    }

    void checkDipoleCoreBelowGhosts(initializer::PHAREDict const& dict,
                                    std::array<double, dimension> const& dx0,
                                    std::size_t const nLevels, int const ratio = 2) const
    {
        if (!dict.contains("external_field"))
            return;
        auto const& ef = dict["external_field"];
        if (static_cast<ExternalFieldUpdaterType>(ef["type"].template to<int>())
            != ExternalFieldUpdaterType::Dipole)
            return;
        auto const* sphere = dynamic_cast<SphereInnerBoundary<dimension> const*>(geometry_.get());
        if (!sphere)
            return;

        auto const position     = initializer::parseDimXYZType<double, dimension>(ef, "position");
        double const coreRadius = ef["radius"].template to<double>();

        std::array<double, dimension> dx = dx0;
        for (std::size_t level = 0; level < nLevels; ++level)
        {
            double const closest = closestGhostSupportNode_(*sphere, position, dx);
            if (coreRadius > closest - 1e-12)
            {
                std::ostringstream msg;
                msg << "inner_boundary: the dipole radius " << coreRadius
                    << " reaches the inner-boundary ghosts on level " << level << " (dx " << dx[0]
                    << "), whose closest support node is at distance " << closest
                    << " from the dipole: B0 would be uniform there";
                throw std::runtime_error(msg.str());
            }
            for (auto& d : dx)
                d /= ratio;
        }
    }

    NO_DISCARD NearBodyScheme nearBodyScheme(GridLayoutT const& layout) const
    {
        return classifier_type::withDefaults(*geometry_, layout).params().scheme;
    }

    void classify(GridLayoutT const& layout)
    {
        auto classifier = classifier_type::withDefaults(*geometry_, layout);
        classifier(layout, meshData_);
    }

    void applyBC(FieldT& field, GridLayoutT const& layout, context_type const& ctx)
    {
        auto it = scalarBCs_.find(field.physicalQuantity());
        if (it == scalarBCs_.end())
            return;
        it->second->apply(field, layout, meshData_, ctx);
    }

    void applyBC(vecfield_type& vecfield, GridLayoutT const& layout, context_type const& ctx)
    {
        auto it = vectorBCs_.find(vecfield.physicalQuantity());
        if (it == vectorBCs_.end())
            return;
        it->second->apply(vecfield, layout, meshData_, ctx);
    }

    NO_DISCARD FieldInnerBoundaryConditionType vectorBCType(vector_qty const qty) const
    {
        auto it = vectorBCs_.find(qty);
        return it == vectorBCs_.end() ? FieldInnerBoundaryConditionType::None
                                      : it->second->getType();
    }

    void applyToMoments(GridLayoutT const& layout, context_type const& ctx)
    {
        auto& state = ctx.statenew;
        std::array<std::pair<int, std::function<void()>>, 3> tasks{{
            scalarTask_(state.rho, layout, ctx),
            vectorTask_(state.rhoV, layout, ctx),
            scalarTask_(state.Etot1, layout, ctx),
        }};

        std::stable_sort(tasks.begin(), tasks.end(),
                         [](auto const& a, auto const& b) { return a.first < b.first; });

        for (auto const& [prio, run] : tasks)
            if (run)
                run();
    }

    void setSafeState(FieldT& field, GridLayoutT const& layout,
                      ElemStatus status = ElemStatus::Inactive)
    {
        auto it = safeScalars_.find(field.physicalQuantity());
        if (it == safeScalars_.end())
            throw std::runtime_error(
                "InnerBoundaryManager::setSafeState: no safe value for this scalar quantity");

        double const value   = it->second;
        auto const centering = layout.centering(field.physicalQuantity());
        auto& statusField    = meshData_.getStatusFieldFromCentering(centering);
        layout.evalOnGhostBox(field, [&](auto&... args) {
            auto const idx = MeshIndex<dimension>{args...};
            if (statusField(idx) == toDouble(status))
                field(idx) = value;
        });
    }

    void setSafeState(vecfield_type& vecfield, GridLayoutT const& layout,
                      ElemStatus status = ElemStatus::Inactive)
    {
        auto it = safeVectors_.find(vecfield.physicalQuantity());
        if (it == safeVectors_.end())
            throw std::runtime_error(
                "InnerBoundaryManager::setSafeState: no safe value for this vector quantity");

        auto const& values = it->second;
        auto comps         = vecfield.components();
        for_N<3>([&](auto ci) {
            constexpr auto c     = ci();
            auto& comp           = std::get<c>(comps);
            auto const centering = layout.centering(comp.physicalQuantity());
            auto& statusField    = meshData_.getStatusFieldFromCentering(centering);
            layout.evalOnGhostBox(comp, [&](auto&... args) {
                auto const idx = MeshIndex<dimension>{args...};
                if (statusField(idx) == toDouble(status))
                    comp(idx) = values[c];
            });
        });
    }

    NO_DISCARD mesh_data_type& getMeshData() { return meshData_; }

    NO_DISCARD mesh_data_type const& getMeshData() const { return meshData_; }

    NO_DISCARD geometry_type const& getGeometry() const { return *geometry_; }

    NO_DISCARD bool isUsable() const { return meshData_.isUsable(); }

    NO_DISCARD bool isSettable() const { return meshData_.isSettable(); }

    NO_DISCARD auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(meshData_);
    }

    NO_DISCARD auto getCompileTimeResourcesViewList() { return std::forward_as_tuple(meshData_); }

private:
    template<typename Fn>
    void forEachUncomputedMoment_(GridLayoutT const& layout, PhysicalStateT& state, Fn&& fn)
    {
        auto visit = [&](auto& field) {
            auto& ghosts = meshData_.getGhostDataFromCentering(layout.centering(field));
            for (auto& ghost : ghosts)
                if (!ghost.mirrorIsInterpolable)
                    fn(field, ghost);
        };

        if (partial_(scalarBCs_, scalar_qty::rho))
            visit(state.rho);
        if (partial_(vectorBCs_, vector_qty::rhoV))
            for (auto const c : {Component::X, Component::Y, Component::Z})
                visit(state.rhoV(c));
        if (etot1Partial_())
            visit(state.Etot1);
    }

    template<typename Fn>
    void forEachGhostRegionInactive_(GridLayoutT const& layout, PhysicalStateT& state, Fn&& fn)
    {
        auto visit = [&](auto& field) {
            auto const& status = meshData_.getStatusFieldFromCentering(layout.centering(field));
            layout.evalOnGhostBox(field, [&](auto... args) {
                MeshIndex<dimension> const idx{args...};
                for (std::size_t d = 0; d < dimension; ++d)
                {
                    auto const dir = static_cast<Direction>(d);
                    if (idx[d] < layout.physicalStartIndex(field, dir)
                        or idx[d] > layout.physicalEndIndex(field, dir))
                    {
                        if (status(idx) == toDouble(ElemStatus::Inactive))
                            fn(field(idx));
                        return;
                    }
                }
            });
        };

        if (partial_(scalarBCs_, scalar_qty::rho))
            visit(state.rho);
        if (partial_(vectorBCs_, vector_qty::rhoV))
            for (auto const c : {Component::X, Component::Y, Component::Z})
                visit(state.rhoV(c));
        if (etot1Partial_())
            visit(state.Etot1);
    }

    double closestGhostSupportNode_(SphereInnerBoundary<dimension> const& sphere,
                                    std::array<double, dimension> const& position,
                                    std::array<double, dimension> const& dx) const
    {
        int const pad = 16;
        Point<int, dimension> lower, upper;
        std::array<std::uint32_t, dimension> nbrCells{};
        Point<double, dimension> origin;
        for (std::size_t d = 0; d < dimension; ++d)
        {
            lower[d] = static_cast<int>(std::floor((sphere.center()[d] - sphere.radius()) / dx[d]))
                       - pad;
            upper[d]
                = static_cast<int>(std::ceil((sphere.center()[d] + sphere.radius()) / dx[d])) + pad;
            nbrCells[d] = static_cast<std::uint32_t>(upper[d] - lower[d] + 1);
            origin[d]   = lower[d] * dx[d];
        }
        GridLayoutT const layout{dx, nbrCells, origin, Box<int, dimension>{lower, upper}};

        using field_type = mesh_data_type::field_type;
        mesh_data_type meshData{"dipole_core_check"};
        NdArrayVector<dimension, double> phiStorage{layout.allocSize(scalar_qty::NodeCentered)};
        field_type phi{meshData.signedDistanceAtNodes.name(), scalar_qty::NodeCentered,
                       phiStorage.data(), phiStorage.shape()};
        meshData.signedDistanceAtNodes.setBuffer(&phi);
        std::vector<NdArrayVector<dimension, double>> statusStorage;
        std::vector<field_type> statusViews;
        statusStorage.reserve(mesh_data_type::num_elem_types);
        statusViews.reserve(mesh_data_type::num_elem_types);
        for (std::size_t i = 0; i < mesh_data_type::num_elem_types; ++i)
        {
            auto const qty = mesh_data_type::scalarFromCentering(mesh_data_type::idxToCentering(i));
            statusStorage.emplace_back(layout.allocSize(qty));
            statusViews.emplace_back(meshData.elemStatus[i].name(), qty,
                                     statusStorage.back().data(), statusStorage.back().shape());
            meshData.elemStatus[i].setBuffer(&statusViews.back());
        }
        typename GhostElemPack<dimension>::ghost_elem_array_type ghosts{}, degraded{};
        meshData.ghostElemsData._data    = &ghosts;
        meshData.degradedElemsData._data = &degraded;

        classifier_type::withDefaults(sphere, layout)(layout, meshData);

        double closest = std::numeric_limits<double>::max();
        for (std::size_t i = 0; i < mesh_data_type::num_elem_types; ++i)
        {
            auto const centering = mesh_data_type::idxToCentering(i);
            auto const& status   = meshData.elemStatus[i];
            layout.evalOnGhostBox(status, [&](auto... args) {
                MeshIndex<dimension> const local{args...};
                auto const s = status(local);
                if (s != toDouble(ElemStatus::Ghost) && s != toDouble(ElemStatus::Cut))
                    return;
                Point<int, dimension> amr;
                for (std::size_t d = 0; d < dimension; ++d)
                    amr[d] = static_cast<int>(local[d]) + layout.AMRBox().lower[d]
                             - static_cast<int>(
                                 layout.physicalStartIndex(status, static_cast<Direction>(d)));
                for (std::size_t corner = 0; corner < (std::size_t{1} << dimension); ++corner)
                {
                    double squared = 0.;
                    bool valid     = true;
                    for (std::size_t d = 0; d < dimension; ++d)
                    {
                        int const shift = static_cast<int>((corner >> d) & 1u);
                        if (shift == 1 && centering[d] == QtyCentering::primal)
                            valid = false;
                        double const x = (amr[d] + shift) * dx[d] - position[d];
                        squared += x * x;
                    }
                    if (valid)
                        closest = std::min(closest, std::sqrt(squared));
                }
            });
        }
        return closest;
    }

    bool etot1Partial_() const
    {
        return partial_(scalarBCs_, scalar_qty::Etot1) or partial_(vectorBCs_, vector_qty::rhoV);
    }

    static bool partial_(auto const& map, auto const qty)
    {
        auto it = map.find(qty);
        return it != map.end() and !it->second->fillsNonInterpolableGhosts();
    }

    bool computeNeedsMomentExchange_() const
    {
        return partial_(scalarBCs_, scalar_qty::rho) or etot1Partial_()
               or partial_(vectorBCs_, vector_qty::rhoV);
    }

    std::pair<int, std::function<void()>> scalarTask_(FieldT& field, GridLayoutT const& layout,
                                                      context_type const& ctx)
    {
        auto it = scalarBCs_.find(field.physicalQuantity());
        if (it == scalarBCs_.end())
            return {0, {}};
        auto* bc = it->second.get();
        return {bc->priority(),
                [this, bc, &field, &layout, &ctx]() { bc->apply(field, layout, meshData_, ctx); }};
    }

    std::pair<int, std::function<void()>>
    vectorTask_(vecfield_type& vecfield, GridLayoutT const& layout, context_type const& ctx)
    {
        auto it = vectorBCs_.find(vecfield.physicalQuantity());
        if (it == vectorBCs_.end())
            return {0, {}};
        auto* bc = it->second.get();
        return {bc->priority(), [this, bc, &vecfield, &layout, &ctx]() {
                    bc->apply(vecfield, layout, meshData_, ctx);
                }};
    }

    void buildSafeState_(SafeStateValues const& s)
    {
        using Scalar = scalar_qty;
        using Vector = vector_qty;

        safeScalars_[Scalar::rho] = s.density;
        safeScalars_[Scalar::P]   = s.pressure;

        safeScalars_[Scalar::Etot1]
            = eosPToEtot1(gamma_, te_, s.density, s.velocity[0], s.velocity[1], s.velocity[2],
                          s.B1[0], s.B1[1], s.B1[2], s.pressure);

        safeVectors_[Vector::V] = s.velocity;
        safeVectors_[Vector::rhoV]
            = {s.density * s.velocity[0], s.density * s.velocity[1], s.density * s.velocity[2]};
        safeVectors_[Vector::B1] = s.B1;
    }

    std::unique_ptr<geometry_type> geometry_;
    mesh_data_type meshData_;
    double gamma_;
    double te_;
    scalar_bc_map_type scalarBCs_;
    vector_bc_map_type vectorBCs_;
    bool needsMomentExchange_ = false;
    std::unordered_map<scalar_qty, double> safeScalars_;
    std::unordered_map<vector_qty, std::array<double, 3>> safeVectors_;
};

} // namespace PHARE::core

#endif
