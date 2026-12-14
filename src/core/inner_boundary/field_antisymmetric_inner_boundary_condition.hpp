#ifndef PHARE_CORE_INNER_BOUNDARY_FIELD_ANTISYMMETRIC_INNER_BOUNDARY_CONDITION_HPP
#define PHARE_CORE_INNER_BOUNDARY_FIELD_ANTISYMMETRIC_INNER_BOUNDARY_CONDITION_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/inner_boundary/field_inner_boundary_condition.hpp"

#include <array>
#include <cmath>
#include <cstddef>

namespace PHARE::core
{
template<typename VecFieldT, typename GridLayoutT, typename PhysicalStateT>
class FieldAntisymmetricInnerBoundaryCondition
    : public FieldInnerBoundaryCondition<VecFieldT, GridLayoutT, PhysicalStateT>
{
public:
    using Super = FieldInnerBoundaryCondition<VecFieldT, GridLayoutT, PhysicalStateT>;

    using inner_boundary_mesh_data_type = Super::inner_boundary_mesh_data_type;
    using ghost_elem_data_type          = Super::ghost_elem_data_type;
    using interpolator_type             = Super::interpolator_type;
    using context_type                  = Super::context_type;
    using physical_quantity_type        = Super::physical_quantity_type;

    static constexpr std::size_t dimension = Super::dimension;
    static_assert(!Super::is_scalar);

    FieldAntisymmetricInnerBoundaryCondition() = default;

    FieldInnerBoundaryConditionType getType() const override
    {
        return FieldInnerBoundaryConditionType::Antisymmetric;
    }

    bool fillsNonInterpolableGhosts() const override { return true; }

    static bool mirrorStencilAvailable(GridLayoutT const& layout,
                                       Point<double, dimension> const& point)
    {
        for (auto const qty :
             physical_quantity_type::componentsQuantities(physical_quantity_type::Vector::E))
            if (!interpolator_type::pointIsInterpolable(layout, point, GridLayoutT::centering(qty)))
                return false;
        return true;
    }

    void apply(VecFieldT& vec, GridLayoutT const& layout,
               inner_boundary_mesh_data_type const& boundaryMeshData, context_type const&) override
    {
        constexpr std::array components{Component::X, Component::Y, Component::Z};

        for (auto const c : components)
        {
            auto& field   = vec(c);
            auto const ic = static_cast<std::size_t>(c);
            auto const& ghostElems
                = boundaryMeshData.getGhostDataFromCentering(GridLayoutT::centering(field));

            for (ghost_elem_data_type const& ghost : ghostElems)
            {
                if (!mirrorStencilAvailable(layout, ghost.mirrorPoint))
                {
                    field(ghost.index) = 0.;
                    continue;
                }

                std::array<double, 3> m{};
                for (auto const other : components)
                    m[static_cast<std::size_t>(other)]
                        = this->interpolator_(layout, vec(other), ghost.mirrorPoint);

                if (!std::isfinite(m[0]) || !std::isfinite(m[1]) || !std::isfinite(m[2]))
                {
                    field(ghost.index) = 0.;
                    continue;
                }

                std::array<double, 3> n{};
                for (std::size_t d = 0; d < dimension; ++d)
                    n[d] = ghost.normal[d];
                double const mn = m[0] * n[0] + m[1] * n[1] + m[2] * n[2];

                field(ghost.index) = 2. * mn * n[ic] - m[ic];
            }
        }
    }
};

} // namespace PHARE::core

#endif
