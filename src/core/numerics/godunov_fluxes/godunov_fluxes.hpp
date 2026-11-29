#ifndef PHARE_CORE_NUMERICS_GODUNOV_FLUXES_HPP
#define PHARE_CORE_NUMERICS_GODUNOV_FLUXES_HPP

#include "core/numerics/ohm/ohm.hpp"
#include "core/utilities/types.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/point/point.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/data/vecfield/vecfield_component.hpp"
#include "core/numerics/godunov_fluxes/godunov_utils.hpp"
#include "core/numerics/reconstructions/reconstructor.hpp"
#include "core/numerics/point_values_handler/hs_probe.hpp"

#include "initializer/data_provider.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>
#include <tuple>
#include <cstddef>
#include <cstdint>

namespace PHARE::core
{
template<size_t dim>
constexpr auto getDirections()
{
    if constexpr (dim == 1)
    {
        return std::make_tuple(Direction::X);
    }
    else if constexpr (dim == 2)
    {
        return std::make_tuple(Direction::X, Direction::Y);
    }
    else if constexpr (dim == 3)
    {
        return std::make_tuple(Direction::X, Direction::Y, Direction::Z);
    }
}

template<auto direction, size_t dim>
auto getGrow(int const nghosts)
{
    Point<std::uint32_t, dim> p{};

    auto dir = static_cast<size_t>(direction);

    for (size_t i = 0; i < dim; ++i)
        if (i != dir)
            p[i] = nghosts;

    return p;
}

struct GodunovInfo : public OhmInfo
{
    double const gamma;

    GodunovInfo static FROM(initializer::PHAREDict const& dict)
    {
        return {{OhmInfo::FROM(dict)}, dict["heat_capacity_ratio"].template to<double>()};
    }
};


template<typename GridLayout, template<typename> typename Reconstruction, typename RiemannSolver,
         typename Equations>
class Godunov : public GodunovInfo
{
    using Super                     = GodunovInfo;
    using Reconstruction_t          = Reconstruction<GridLayout>;
    using Reconstructor_t           = Reconstructor<Reconstruction_t>;
    using RiemannSolver_t           = RiemannSolver;
    constexpr static auto dimension = GridLayout::dimension;
    using Scalar                    = GridLayout::Scalar;
    constexpr static std::size_t projectionOrder = Reconstructor_t::pointValues ? 4 : 2;

public:
    using Info_t      = Super;
    using Equations_t = Equations;

    template<typename T>
    using Rec = Reconstruction<T>;

    constexpr static auto Hall = Equations::hall;

    static_assert(GridLayout::options.field_ghost_width >= Reconstruction_t::nghosts + 1,
                  "MHD ghost width too small for the reconstruction stencil plus ampere's layer");

    explicit Godunov(GodunovInfo const& info, GridLayout const& layout)
        : Super{info}
        , layout_{layout}
        , is_resistive_{info.isResistive()}
        , is_hyper_resistive_{info.isHyperResistive()}
        , equations_{gamma}
        , riemann_{gamma, Hall && !info.isHyperResistive()}
    {
    }

    template<typename State, typename Fluxes>
    void operator()(auto& ct_state, auto const& dissipative_electric_state, State& state,
                    Fluxes& fluxes)
    {
        constexpr auto directions = getDirections<dimension>();

        constexpr auto num_directions = std::tuple_size_v<std::decay_t<decltype(directions)>>;

        for_N<num_directions>([&](auto i) {
            constexpr Direction direction = std::get<i>(directions);

            layout_.evalOnBiggerBox(
                fluxes.template expose_centering<direction>(),
                getGrow<direction, dimension>(Reconstruction_t::nghosts), [&](auto&... indices) {
                    auto&& [uL, uR]
                        = Reconstructor_t::template reconstruct<direction>(state, {indices...});
                    auto&& u = std::forward_as_tuple(uL, uR);

                    if constexpr (Hall)
                    {
                        auto const& [jL, jR] = Reconstructor_t::template center_reconstruct<
                            direction, Scalar::Jx, Scalar::Jy, Scalar::Jz, Scalar::rho>(
                            state.J, {indices...});

                        auto const& j = std::forward_as_tuple(jL, jR);

                        auto const& [fL, fR] = for_N<2, for_N_R_mode::make_tuple>([&](auto i) {
                            return equations_.template compute<direction>(std::get<i>(u),
                                                                          std::get<i>(j));
                        });

                        fluxes.template get_dir<direction>({indices...})
                            = riemann_.template solve<direction>(
                                uL, uR, fL, fR, jL, jR, layout_.inverseMeshSize(direction));

                        ct_state.template save<direction>(riemann_.vt, riemann_.jt, riemann_.rhot,
                                                          riemann_.uct_coefs, {indices...});
                    }
                    else
                    {
                        auto const& [fL, fR] = for_N<2, for_N_R_mode::make_tuple>([&](auto i) {
                            return equations_.template compute<direction>(std::get<i>(u));
                        });

                        if (hsProbe.report)
                        {
                            auto const where = hsAMR(layout_, {indices...});
                            auto const d     = static_cast<int>(direction);
                            hsProbe.faceP.see(std::min(uL.P, uR.P), where, -1, d);
                            hsProbe.faceRho.see(std::min(uL.rho, uR.rho), where, -1, d);
                        }

                        // magnetic part of the rhoV and Etot fluxes of one side:
                        // {B^2 vn - (v.B) Bn, B^2/2 n - Bn B, B^2/2}
                        auto const magPart = [&](auto const& u) {
                            constexpr auto n = static_cast<std::size_t>(direction);
                            auto const b2    = u.B.x * u.B.x + u.B.y * u.B.y + u.B.z * u.B.z;
                            auto const vb    = u.V.x * u.B.x + u.V.y * u.B.y + u.V.z * u.B.z;
                            auto const vn    = n == 0 ? u.V.x : n == 1 ? u.V.y : u.V.z;
                            auto const bn    = n == 0 ? u.B.x : n == 1 ? u.B.y : u.B.z;
                            std::array<double, 5> m{b2 * vn - vb * bn, -bn * u.B.x, -bn * u.B.y,
                                                    -bn * u.B.z, 0.5 * b2};
                            m[1 + n] += 0.5 * b2;
                            return m;
                        };
                        auto const mL = magPart(uL);
                        auto const mR = magPart(uR);

                        fluxes.template get_dir<direction>({indices...})
                            = riemann_.template solve<direction>(uL, uR, fL, fR);

                        if constexpr (requires { state.hsMag; })
                        {
                            auto const S = 2. * riemann_.uct_coefs[2];
                            auto M       = state.hsMag.template get_dir<direction>({indices...});
                            M.P          = 0.5 * (mL[0] + mR[0]) - 0.5 * S * (mR[4] - mL[4]);
                            M.V.x        = 0.5 * (mL[1] + mR[1]);
                            M.V.y        = 0.5 * (mL[2] + mR[2]);
                            M.V.z        = 0.5 * (mL[3] + mR[3]);
                        }

                        ct_state.template save<direction>(riemann_.vt, riemann_.uct_coefs,
                                                          {indices...});
                    }
                });

            if (is_resistive_ || is_hyper_resistive_)
            {
                auto const dissipative = [&](auto&... indices) {
                    auto F              = fluxes.template get_dir<direction>({indices...});
                    auto const [Et, Bt] = transverse_on_face_<direction>(
                        dissipative_electric_state.E(), state.B, {indices...});
                    equations_.template dissipative_contributions<direction>(Et, Bt, F.B, F.Etot());
                };

                // point-value fluxes are averaged over their face afterwards, which reads one
                // more face on each transverse side
                if constexpr (Reconstructor_t::pointValues)
                    layout_.evalOnBiggerBox(fluxes.template expose_centering<direction>(),
                                            getGrow<direction, dimension>(1), dissipative);
                else
                    layout_.evalOnBox(fluxes.template expose_centering<direction>(), dissipative);
            }
        });
    }

    bool isResistive() const { return is_resistive_; }
    bool isHyperResistive() const { return is_hyper_resistive_; }

private:
    template<auto direction>
    auto transverse_on_face_(auto const& E, auto const& B, MeshIndex<dimension> idx) const
    {
        auto constexpr nan = std::numeric_limits<double>::quiet_NaN();

        auto const& Ex = E(Component::X);
        auto const& Ey = E(Component::Y);
        auto const& Ez = E(Component::Z);
        auto const& Bx = B(Component::X);
        auto const& By = B(Component::Y);
        auto const& Bz = B(Component::Z);

        if constexpr (direction == Direction::X)
            return std::make_pair(
                PerIndexVector<double>{
                    nan,
                    GridLayout::template project<Scalar::Ey, Scalar::Bx, projectionOrder>(Ey, idx),
                    GridLayout::template project<Scalar::Ez, Scalar::Bx, projectionOrder>(Ez, idx)},
                PerIndexVector<double>{
                    nan,
                    GridLayout::template project<Scalar::By, Scalar::Bx, projectionOrder>(By, idx),
                    GridLayout::template project<Scalar::Bz, Scalar::Bx, projectionOrder>(Bz,
                                                                                          idx)});
        else if constexpr (direction == Direction::Y)
            return std::make_pair(
                PerIndexVector<double>{
                    GridLayout::template project<Scalar::Ex, Scalar::By, projectionOrder>(Ex, idx),
                    nan,
                    GridLayout::template project<Scalar::Ez, Scalar::By, projectionOrder>(Ez, idx)},
                PerIndexVector<double>{
                    GridLayout::template project<Scalar::Bx, Scalar::By, projectionOrder>(Bx, idx),
                    nan,
                    GridLayout::template project<Scalar::Bz, Scalar::By, projectionOrder>(Bz,
                                                                                          idx)});
        else
            return std::make_pair(
                PerIndexVector<double>{
                    GridLayout::template project<Scalar::Ex, Scalar::Bz, projectionOrder>(Ex, idx),
                    GridLayout::template project<Scalar::Ey, Scalar::Bz, projectionOrder>(Ey, idx),
                    nan},
                PerIndexVector<double>{
                    GridLayout::template project<Scalar::Bx, Scalar::Bz, projectionOrder>(Bx, idx),
                    GridLayout::template project<Scalar::By, Scalar::Bz, projectionOrder>(By, idx),
                    nan});
    }

    GridLayout layout_;
    bool const is_resistive_;
    bool const is_hyper_resistive_;
    Equations equations_;
    RiemannSolver_t riemann_;
};

} // namespace PHARE::core

#endif
