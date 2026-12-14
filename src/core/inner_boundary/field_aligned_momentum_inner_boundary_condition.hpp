#ifndef PHARE_CORE_INNER_BOUNDARY_FIELD_ALIGNED_MOMENTUM_INNER_BOUNDARY_CONDITION_HPP
#define PHARE_CORE_INNER_BOUNDARY_FIELD_ALIGNED_MOMENTUM_INNER_BOUNDARY_CONDITION_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/inner_boundary/field_inner_boundary_condition.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace PHARE::core
{
enum class ParallelVelocity { ZeroGradient, FluxTube, ZeroNormal };

template<typename VecFieldT, typename GridLayoutT, typename PhysicalStateT>
class FieldAlignedMomentumInnerBoundaryCondition
    : public FieldInnerBoundaryCondition<VecFieldT, GridLayoutT, PhysicalStateT>
{
public:
    using Super = FieldInnerBoundaryCondition<VecFieldT, GridLayoutT, PhysicalStateT>;

    using field_type                    = Super::field_type;
    using physical_quantity_type        = Super::physical_quantity_type;
    using inner_boundary_mesh_data_type = Super::inner_boundary_mesh_data_type;
    using ghost_elem_data_type          = Super::ghost_elem_data_type;
    using interpolator_type             = Super::interpolator_type;
    using context_type                  = Super::context_type;
    using b0_type                       = InnerBCB0<PhysicalStateT>::type;

    static constexpr std::size_t dimension = Super::dimension;
    static_assert(!Super::is_scalar);

    static constexpr int momentum_priority = 5;
    static constexpr double field_floor    = 1e-12;
    static constexpr double normal_floor   = 1e-6;

    explicit FieldAlignedMomentumInnerBoundaryCondition(ParallelVelocity parallelVelocity
                                                        = ParallelVelocity::ZeroGradient)
        : parallelVelocity_{parallelVelocity}
    {
    }

    FieldInnerBoundaryConditionType getType() const override
    {
        return FieldInnerBoundaryConditionType::FieldAligned;
    }

    int priority() const override { return momentum_priority; }

    static Point<double, dimension> fieldSamplePoint(GridLayoutT const& layout,
                                                     Point<double, dimension> const& ghost,
                                                     Point<double, dimension> const& mirror)
    {
        Point<double, dimension> surface;
        for (std::size_t d = 0; d < dimension; ++d)
            surface[d] = 0.5 * (ghost[d] + mirror[d]);
        return allBInterpolable_(layout, surface) ? surface : mirror;
    }

    void apply(VecFieldT& rhoV, GridLayoutT const& layout,
               inner_boundary_mesh_data_type const& boundaryMeshData,
               context_type const& ctx) override
    {
        auto const& rho = ctx.statenew.rho;
        auto const& B1  = ctx.statenew.B1;
        auto& rhoVx     = rhoV(Component::X);

        auto const& ghostElems
            = boundaryMeshData.getGhostDataFromCentering(GridLayoutT::centering(rhoVx));

        for (ghost_elem_data_type const& ghost : ghostElems)
        {
            if (!ghost.mirrorIsInterpolable)
                continue;

            double const rhoM = this->interpolator_(layout, rho, ghost.mirrorPoint);
            if (!std::isfinite(rhoM) || rhoM <= 0.)
                continue;

            std::array<double, 3> v{};
            for (auto const c : {Component::X, Component::Y, Component::Z})
                v[static_cast<std::size_t>(c)]
                    = this->interpolator_(layout, rhoV(c), ghost.mirrorPoint) / rhoM;

            std::array<double, 3> B{};
            bool fromB0         = false;
            double parallelGain = 1.;
            if constexpr (!std::is_void_v<b0_type>)
                if (ctx.B0)
                {
                    auto const ghostPos
                        = layout.fieldNodeCoordinates(rhoVx, layout.localToAMR(ghost.index));
                    auto const sample = fieldSamplePoint(layout, ghostPos, ghost.mirrorPoint);
                    B                 = b0At_(layout, *ctx.B0, sample);
                    fromB0            = true;
                    if (parallelVelocity_ == ParallelVelocity::FluxTube
                        and allBInterpolable_(layout, ghostPos))
                    {
                        double const atMirror = norm_(b0At_(layout, *ctx.B0, ghost.mirrorPoint));
                        double const atGhost  = norm_(b0At_(layout, *ctx.B0, ghostPos));
                        if (atMirror > field_floor and std::isfinite(atGhost))
                            parallelGain = atGhost / atMirror;
                    }
                }
            if (!fromB0)
                for (auto const c : {Component::X, Component::Y, Component::Z})
                    B[static_cast<std::size_t>(c)]
                        = this->interpolator_(layout, B1(c), ghost.mirrorPoint);

            double const normB = std::sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);

            std::array<double, 3> vGhost{};
            if (normB > field_floor)
            {
                std::array<double, 3> const b{B[0] / normB, B[1] / normB, B[2] / normB};
                double const vb = v[0] * b[0] + v[1] * b[1] + v[2] * b[2];
                double bn       = 0.;
                for (std::size_t d = 0; d < dimension; ++d)
                    bn += b[d] * ghost.normal[d];
                bool const noSlip = parallelVelocity_ == ParallelVelocity::ZeroNormal
                                    and std::abs(bn) > normal_floor;
                for (std::size_t c = 0; c < 3; ++c)
                    vGhost[c] = noSlip ? -v[c] : (1. + parallelGain) * vb * b[c] - v[c];
            }
            else
            {
                std::array<double, 3> n{};
                for (std::size_t d = 0; d < dimension; ++d)
                    n[d] = ghost.normal[d];
                double const vn = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
                for (std::size_t c = 0; c < 3; ++c)
                    vGhost[c] = v[c] - 2. * vn * n[c];
            }

            double const rhoG = rho(ghost.index);
            for (auto const c : {Component::X, Component::Y, Component::Z})
                rhoV(c)(ghost.index) = rhoG * vGhost[static_cast<std::size_t>(c)];
        }
    }

private:
    static bool allBInterpolable_(GridLayoutT const& layout, Point<double, dimension> const& point)
    {
        for (auto const qty : physical_quantity_type::B1())
            if (!interpolator_type::pointIsInterpolable(layout, point, GridLayoutT::centering(qty)))
                return false;
        return true;
    }

    std::array<double, 3> b0At_(GridLayoutT const& layout, auto const& B0,
                                Point<double, dimension> const& point)
    {
        std::array<double, 3> B{};
        for (auto const c : {Component::X, Component::Y, Component::Z})
            B[static_cast<std::size_t>(c)] = this->interpolator_(layout, B0(c), point);
        return B;
    }

    static double norm_(std::array<double, 3> const& B)
    {
        return std::sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
    }

    ParallelVelocity parallelVelocity_;
};

} // namespace PHARE::core

#endif
