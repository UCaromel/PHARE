#ifndef PHARE_UPWIND_CONSTRAINED_TRANSPORT_HPP
#define PHARE_UPWIND_CONSTRAINED_TRANSPORT_HPP

#include "core/utilities/point/point.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/data/vecfield/vecfield_component.hpp"
#include "core/numerics/ohm/ohm.hpp"
#include "core/numerics/constrained_transport/dissipative_electric_field.hpp"
#include "core/utilities/index/index.hpp"
#include "core/numerics/reconstructions/reconstructor.hpp"
#include "core/numerics/reconstructions/fallback_study.hpp"

#include <cmath>
#include <stdexcept>

namespace PHARE::core
{
// one extra layer along the axis of the given electric field component, none across it
template<std::size_t dimension>
Point<std::uint32_t, dimension> grownAlongOwnAxis(Component const component)
{
    Point<std::uint32_t, dimension> amount;
    for (std::size_t i = 0; i < dimension; ++i)
        amount[i] = (i == static_cast<std::size_t>(component)) ? 1u : 0u;
    return amount;
}


using UpwindConstrainedTransportInfo = OhmInfo;

template<typename GridLayout, template<typename> typename Reconstruction, bool Hall>
class UpwindConstrainedTransport : UpwindConstrainedTransportInfo
{
    using Super                       = UpwindConstrainedTransportInfo;
    using Reconstruction_t            = Reconstruction<GridLayout>;
    constexpr static auto dimension   = GridLayout::dimension;
    constexpr static bool pointValues = Reconstruction_t::pointValues;
    using Super::hyper_mode;

public:
    using Info_t = Super;

    UpwindConstrainedTransport(UpwindConstrainedTransportInfo const& info, GridLayout const& layout)
        : Super{info}
        , layout_{layout}
        , is_dissipative_{info.isResistive() || info.isHyperResistive()}
    {
        if constexpr (pointValues)
            if (info.isHyperResistive())
                throw std::runtime_error(
                    "fourth-order MHD does not support hyper-resistivity (nu > 0)");
    }

    // E is passed separately from mhd_state: a fourth-order run evaluates the EMF from point
    // values and writes it into the cell-average state's E.
    void operator()(auto& ct_state, auto const& dissipative_electric_state, auto& mhd_state,
                    auto& E) const
    {
        auto const& B = mhd_state.B;

        auto& Ex = E(Component::X);
        auto& Ey = E(Component::Y);
        auto& Ez = E(Component::Z);

        // The point-value EMF is averaged along each component's own axis afterwards, which reads
        // one more layer there than the cell-average update needs.
        auto const eval = [&](auto const component, auto& Ec, auto&& fn) {
            if constexpr (pointValues)
                layout_.evalOnBiggerBox(Ec, grownAlongOwnAxis<dimension>(component), fn);
            else
                layout_.evalOnBox(Ec, fn);
        };

        eval(Component::X, Ex, [&](auto&... args) { ExEq_(ct_state, Ex, B, {args...}); });
        eval(Component::Y, Ey, [&](auto&... args) { EyEq_(ct_state, Ey, B, {args...}); });
        eval(Component::Z, Ez, [&](auto&... args) { EzEq_(ct_state, Ez, B, {args...}, mhd_state); });

        if (is_dissipative_)
        {
            auto const& Ediss = dissipative_electric_state.E();
            for (auto c : {Component::X, Component::Y, Component::Z})
                eval(c, E(c), [&](auto&... args) { E(c)(args...) += Ediss(c)(args...); });
        }
    }

private:
    void ExEq_(auto& ct_state, auto& Ex, auto const& B, MeshIndex<dimension> idx) const
    {
        if constexpr (dimension == 2)
        {
            auto [BzL, BzR]
                = Reconstruction_t::template reconstruct<Direction::Y>(B(Component::Z), idx);

            auto FL = BzL * ct_state.vt_y(Component::Y)(idx)
                      - B(Component::Y)(idx) * ct_state.vt_y(Component::Z)(idx);
            auto FR = BzR * ct_state.vt_y(Component::Y)(idx)
                      - B(Component::Y)(idx) * ct_state.vt_y(Component::Z)(idx);

            Ex(idx) = -(ct_state.aL_y(idx) * FL + ct_state.aR_y(idx) * FR)
                      + (ct_state.dR_y(idx) * BzR - ct_state.dL_y(idx) * BzL);

            if constexpr (Hall)
            {
                auto invRho  = 1.0 / ct_state.template getRhot<Direction::Y>()(idx);
                auto JxB_x_L = ct_state.template getJt<Direction::Y>()(Component::Y)(idx)*BzL
                               - ct_state.template getJt<Direction::Y>()(Component::Z)(idx)*B(
                                   Component::Y)(idx);
                auto JxB_x_R = ct_state.template getJt<Direction::Y>()(Component::Y)(idx)*BzR
                               - ct_state.template getJt<Direction::Y>()(Component::Z)(idx)*B(
                                   Component::Y)(idx);

                auto HallL = -JxB_x_L * invRho;
                auto HallR = -JxB_x_R * invRho;

                auto F_Bz_y = ct_state.aL_y(idx) * HallL + ct_state.aR_y(idx) * HallR;

                Ex(idx) += -F_Bz_y;
            }
        }
        else if constexpr (dimension == 3)
        {
            auto aS = 0.5
                      * (ct_state.aL_y(idx)
                         + ct_state.aL_y(layout_.template previous<Direction::Z>(idx)));
            auto aN = 0.5
                      * (ct_state.aR_y(idx)
                         + ct_state.aR_y(layout_.template previous<Direction::Z>(idx)));
            auto aB = 0.5
                      * (ct_state.aL_z(idx)
                         + ct_state.aL_z(layout_.template previous<Direction::Y>(idx)));
            auto aT = 0.5
                      * (ct_state.aR_z(idx)
                         + ct_state.aR_z(layout_.template previous<Direction::Y>(idx)));
            auto dS = 0.5
                      * (ct_state.dL_y(idx)
                         + ct_state.dL_y(layout_.template previous<Direction::Z>(idx)));
            auto dN = 0.5
                      * (ct_state.dR_y(idx)
                         + ct_state.dR_y(layout_.template previous<Direction::Z>(idx)));
            auto dB = 0.5
                      * (ct_state.dL_z(idx)
                         + ct_state.dL_z(layout_.template previous<Direction::Y>(idx)));
            auto dT = 0.5
                      * (ct_state.dR_z(idx)
                         + ct_state.dR_z(layout_.template previous<Direction::Y>(idx)));

            auto [vyS, vyN] = Reconstruction_t::template reconstruct<Direction::Y>(
                ct_state.vt_z(Component::Y), idx);
            auto [vzB, vzT] = Reconstruction_t::template reconstruct<Direction::Z>(
                ct_state.vt_y(Component::Z), idx);

            auto [BzS, BzN]
                = Reconstruction_t::template reconstruct<Direction::Y>(B(Component::Z), idx);
            auto [ByB, ByT]
                = Reconstruction_t::template reconstruct<Direction::Z>(B(Component::Y), idx);

            Ex(idx) = (aB * vzB * ByB + aT * vzT * ByT) - (aS * vyS * BzS + aN * vyN * BzN)
                      - (dT * ByT - dB * ByB) + (dN * BzN - dS * BzS);

            if constexpr (Hall)
            {
                auto [jyS, jyN] = Reconstruction_t::template reconstruct<Direction::Y>(
                    ct_state.template getJt<Direction::Z>()(Component::Y), idx);
                auto [jzB, jzT] = Reconstruction_t::template reconstruct<Direction::Z>(
                    ct_state.template getJt<Direction::Y>()(Component::Z), idx);

                auto [rhoS, rhoN] = Reconstruction_t::template reconstruct<Direction::Y>(
                    ct_state.template getRhot<Direction::Z>(), idx);
                auto [rhoB, rhoT] = Reconstruction_t::template reconstruct<Direction::Z>(
                    ct_state.template getRhot<Direction::Y>(), idx);

                Ex(idx) += -(aB * jzB * ByB / rhoB + aT * jzT * ByT / rhoT)
                           + (aS * jyS * BzS / rhoS + aN * jyN * BzN / rhoN);
            }
        }
    }

    void EyEq_(auto& ct_state, auto& Ey, auto const& B, MeshIndex<dimension> idx) const
    {
        if constexpr (dimension <= 2)
        {
            auto [BzL, BzR]
                = Reconstruction_t::template reconstruct<Direction::X>(B(Component::Z), idx);

            auto FL = BzL * ct_state.vt_x(Component::X)(idx)
                      - B(Component::X)(idx) * ct_state.vt_x(Component::Z)(idx);
            auto FR = BzR * ct_state.vt_x(Component::X)(idx)
                      - B(Component::X)(idx) * ct_state.vt_x(Component::Z)(idx);

            Ey(idx) = (ct_state.aL_x(idx) * FL + ct_state.aR_x(idx) * FR)
                      - (ct_state.dR_x(idx) * BzR - ct_state.dL_x(idx) * BzL);

            if constexpr (Hall)
            {
                auto invRho  = 1.0 / ct_state.template getRhot<Direction::X>()(idx);
                auto JxB_y_L = ct_state.template getJt<Direction::X>()(Component::Z)(idx)*B(
                                   Component::X)(idx)
                               - ct_state.template getJt<Direction::X>()(Component::X)(idx)*BzL;
                auto JxB_y_R = ct_state.template getJt<Direction::X>()(Component::Z)(idx)*B(
                                   Component::X)(idx)
                               - ct_state.template getJt<Direction::X>()(Component::X)(idx)*BzR;

                auto HallL = JxB_y_L * invRho;
                auto HallR = JxB_y_R * invRho;

                auto F_Bz_x = ct_state.aL_x(idx) * HallL + ct_state.aR_x(idx) * HallR;

                Ey(idx) += F_Bz_x;
            }
        }
        else if constexpr (dimension == 3)
        {
            auto aW = 0.5
                      * (ct_state.aL_x(idx)
                         + ct_state.aL_x(layout_.template previous<Direction::Z>(idx)));
            auto aE = 0.5
                      * (ct_state.aR_x(idx)
                         + ct_state.aR_x(layout_.template previous<Direction::Z>(idx)));
            auto aB = 0.5
                      * (ct_state.aL_z(idx)
                         + ct_state.aL_z(layout_.template previous<Direction::X>(idx)));
            auto aT = 0.5
                      * (ct_state.aR_z(idx)
                         + ct_state.aR_z(layout_.template previous<Direction::X>(idx)));
            auto dW = 0.5
                      * (ct_state.dL_x(idx)
                         + ct_state.dL_x(layout_.template previous<Direction::Z>(idx)));
            auto dE = 0.5
                      * (ct_state.dR_x(idx)
                         + ct_state.dR_x(layout_.template previous<Direction::Z>(idx)));
            auto dB = 0.5
                      * (ct_state.dL_z(idx)
                         + ct_state.dL_z(layout_.template previous<Direction::X>(idx)));
            auto dT = 0.5
                      * (ct_state.dR_z(idx)
                         + ct_state.dR_z(layout_.template previous<Direction::X>(idx)));

            auto [vxW, vxE] = Reconstruction_t::template reconstruct<Direction::X>(
                ct_state.vt_z(Component::X), idx);
            auto [vzB, vzT] = Reconstruction_t::template reconstruct<Direction::Z>(
                ct_state.vt_x(Component::Z), idx);
            auto [BzW, BzE]
                = Reconstruction_t::template reconstruct<Direction::X>(B(Component::Z), idx);
            auto [BxB, BxT]
                = Reconstruction_t::template reconstruct<Direction::Z>(B(Component::X), idx);

            Ey(idx) = (aW * vxW * BzW + aE * vxE * BzE) - (aB * vzB * BxB + aT * vzT * BxT)
                      - (dE * BzE - dW * BzW) + (dT * BxT - dB * BxB);

            if constexpr (Hall)
            {
                auto [jxW, jxE] = Reconstruction_t::template reconstruct<Direction::X>(
                    ct_state.template getJt<Direction::Z>()(Component::X), idx);
                auto [jzB, jzT] = Reconstruction_t::template reconstruct<Direction::Z>(
                    ct_state.template getJt<Direction::X>()(Component::Z), idx);
                auto [rhoW, rhoE] = Reconstruction_t::template reconstruct<Direction::X>(
                    ct_state.template getRhot<Direction::Z>(), idx);
                auto [rhoB, rhoT] = Reconstruction_t::template reconstruct<Direction::Z>(
                    ct_state.template getRhot<Direction::X>(), idx);
                Ey(idx) += -(aW * jxW * BzW / rhoW + aE * jxE * BzE / rhoE)
                           + (aB * jzB * BxB / rhoB + aT * jzT * BxT / rhoT);
            }
        }
    }

    // STUDY ONLY (exp/o4-fallback): reconstruction along dir, to the edge, of a quantity on the
    // faces normal to faceDir; SSI betas = mean of the two cells of the face, van Leer where the
    // min ROM_dir of those cells is 0
    template<auto dir, auto faceDir>
    static auto fbRec_(auto const& S, auto const& F, MeshIndex<dimension> const& idx)
    {
        using Rc        = Reconstructor<Reconstruction_t>;
        auto const& fk  = FallbackKnobs::get();
        auto const side = [&](MeshIndex<dimension> const& f, bool const left) {
            auto const c0 = GridLayout::template previous<faceDir>(f);
            auto const st = Rc::template st5_<dir>([&](auto const& i) { return F(i); }, f);
            if (fk.emf)
            {
                auto const& rf = [&]() -> auto const& {
                    if constexpr (dir == Direction::X)
                        return S.rungX;
                    else
                        return S.rungY;
                }();
                auto const rung = std::max(rf(c0), rf(f));
                if (rung > 1.5)
                    return st[2];
                if (rung > 0.5)
                {
                    auto const h = vanLeerHalfSlope(st[1], st[2], st[3]);
                    return left ? st[2] + h : st[2] - h;
                }
            }
            if (fk.rom() && !fk.hydroMode
                && std::min(Rc::template romOf_<dir>(S, c0), Rc::template romOf_<dir>(S, f)) < 0.5)
            {
                auto const h = vanLeerHalfSlope(st[1], st[2], st[3]);
                return left ? st[2] + h : st[2] - h;
            }
            if constexpr (requires { Reconstruction_t::leftFaceShared(0., 0., 0., 0., 0., {}); })
                if (fk.ssiUct && fk.ssiMode > 0) // STUDY ONLY (exp/o4-ssi100): leader / min-weight
                {
                    auto const v0 = Rc::template ssiVarBetas_<dir>(S, c0);
                    auto const v1 = Rc::template ssiVarBetas_<dir>(S, f);
                    std::array<std::array<double, 3>, 8> va;
                    for (std::size_t v = 0; v < 8; ++v)
                        for (std::size_t k = 0; k < 3; ++k)
                            va[v][k] = 0.5 * (v0[v][k] + v1[v][k]); // unused stay -1
                    std::array<double, 3> w;
                    int lead;
                    double sum;
                    bool const okW = left ? Rc::ssiCombine_(va, 1. / 16., 5. / 8., 5. / 16.,
                                                            fk.ssiMode, w, lead, sum)
                                          : Rc::ssiCombine_(va, 5. / 16., 5. / 8., 1. / 16.,
                                                            fk.ssiMode, w, lead, sum);
                    if (okW)
                        return left ? Reconstruction_t::rightFaceW(st[0], st[1], st[2], st[3],
                                                                   st[4], w)
                                    : Reconstruction_t::leftFaceW(st[0], st[1], st[2], st[3],
                                                                  st[4], w);
                    auto const r = Reconstruction_t::template reconstruct<dir>(F, idx);
                    return left ? r.first : r.second;
                }
                if (fk.ssiUct)
                {
                    auto const b0 = Rc::template ssiBetas_<dir>(S, c0);
                    auto const b1 = Rc::template ssiBetas_<dir>(S, f);
                    std::array<double, 3> const b{0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1]),
                                                  0.5 * (b0[2] + b1[2])};
                    return left ? Reconstruction_t::rightFaceShared(st[0], st[1], st[2], st[3],
                                                                    st[4], b)
                                : Reconstruction_t::leftFaceShared(st[0], st[1], st[2], st[3],
                                                                   st[4], b);
                }
            auto const r = Reconstruction_t::template reconstruct<dir>(F, idx);
            return left ? r.first : r.second;
        };
        return std::make_pair(side(GridLayout::template previous<dir>(idx), true),
                              side(idx, false));
    }

    void EzEq_(auto& ct_state, auto& Ez, auto const& B, MeshIndex<dimension> idx,
               auto const& S) const
    {
        if constexpr (dimension == 1)
        {
            auto [ByL, ByR]
                = Reconstruction_t::template reconstruct<Direction::X>(B(Component::Y), idx);

            auto FL = ByL * ct_state.vt_x(Component::X)(idx)
                      - B(Component::X)(idx) * ct_state.vt_x(Component::Y)(idx);
            auto FR = ByR * ct_state.vt_x(Component::X)(idx)
                      - B(Component::X)(idx) * ct_state.vt_x(Component::Y)(idx);

            Ez(idx) = -(ct_state.aL_x(idx) * FL + ct_state.aR_x(idx) * FR)
                      + (ct_state.dR_x(idx) * ByR - ct_state.dL_x(idx) * ByL);

            if constexpr (Hall)
            {
                auto invRho  = 1.0 / ct_state.template getRhot<Direction::X>()(idx);
                auto JxB_z_L = ct_state.template getJt<Direction::X>()(Component::X)(idx)*ByL
                               - ct_state.template getJt<Direction::X>()(Component::Y)(idx)*B(
                                   Component::X)(idx);
                auto JxB_z_R = ct_state.template getJt<Direction::X>()(Component::X)(idx)*ByR
                               - ct_state.template getJt<Direction::X>()(Component::Y)(idx)*B(
                                   Component::X)(idx);

                auto HallL = -JxB_z_L * invRho;
                auto HallR = -JxB_z_R * invRho;

                auto F_By_x = ct_state.aL_x(idx) * HallL + ct_state.aR_x(idx) * HallR;

                Ez(idx) += -F_By_x;
            }
        }
        else if constexpr (dimension >= 2)
        {
            // STUDY ONLY: fallback path when a knob asks for it, plain reconstruction otherwise
            auto const rec_ = [&]<auto dir, auto faceDir>(auto const& F, auto const& i) {
                if constexpr (dimension == 2 && requires { S.romX; })
                    if (FallbackKnobs::get().ssiUct || FallbackKnobs::get().rom()
                        || FallbackKnobs::get().emf)
                        return fbRec_<dir, faceDir>(S, F, i);
                return Reconstruction_t::template reconstruct<dir>(F, i);
            };
            auto aW = 0.5
                      * (ct_state.aL_x(idx)
                         + ct_state.aL_x(layout_.template previous<Direction::Y>(idx)));
            auto aE = 0.5
                      * (ct_state.aR_x(idx)
                         + ct_state.aR_x(layout_.template previous<Direction::Y>(idx)));
            auto aS = 0.5
                      * (ct_state.aL_y(idx)
                         + ct_state.aL_y(layout_.template previous<Direction::X>(idx)));
            auto aN = 0.5
                      * (ct_state.aR_y(idx)
                         + ct_state.aR_y(layout_.template previous<Direction::X>(idx)));
            auto dW = 0.5
                      * (ct_state.dL_x(idx)
                         + ct_state.dL_x(layout_.template previous<Direction::Y>(idx)));
            auto dE = 0.5
                      * (ct_state.dR_x(idx)
                         + ct_state.dR_x(layout_.template previous<Direction::Y>(idx)));
            auto dS = 0.5
                      * (ct_state.dL_y(idx)
                         + ct_state.dL_y(layout_.template previous<Direction::X>(idx)));
            auto dN = 0.5
                      * (ct_state.dR_y(idx)
                         + ct_state.dR_y(layout_.template previous<Direction::X>(idx)));

            auto [vyS, vyN] = rec_.template operator()<Direction::Y, Direction::X>(ct_state.vt_x(Component::Y), idx);
            auto [vxW, vxE] = rec_.template operator()<Direction::X, Direction::Y>(ct_state.vt_y(Component::X), idx);

            auto [BxS, BxN]
                = rec_.template operator()<Direction::Y, Direction::X>(B(Component::X), idx);
            auto [ByW, ByE]
                = rec_.template operator()<Direction::X, Direction::Y>(B(Component::Y), idx);

            Ez(idx) = -(aW * vxW * ByW + aE * vxE * ByE) + (aS * vyS * BxS + aN * vyN * BxN)
                      + (dE * ByE - dW * ByW) - (dN * BxN - dS * BxS);

            if constexpr (Hall)
            {
                auto [jyS, jyN] = rec_.template operator()<Direction::Y, Direction::X>(ct_state.template getJt<Direction::X>()(Component::Y), idx);
                auto [jxW, jxE] = rec_.template operator()<Direction::X, Direction::Y>(ct_state.template getJt<Direction::Y>()(Component::X), idx);

                auto [rhoS, rhoN] = rec_.template operator()<Direction::Y, Direction::X>(ct_state.template getRhot<Direction::X>(), idx);
                auto [rhoW, rhoE] = rec_.template operator()<Direction::X, Direction::Y>(ct_state.template getRhot<Direction::Y>(), idx);

                Ez(idx) += (aW * jxW * ByW / rhoW + aE * jxE * ByE / rhoE)
                           - (aS * jyS * BxS / rhoS + aN * jyN * BxN / rhoN);
            }
        }
    }

    GridLayout layout_;
    bool const is_dissipative_;
};
} // namespace PHARE::core

#endif
