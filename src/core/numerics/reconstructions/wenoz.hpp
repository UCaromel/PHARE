#ifndef CORE_NUMERICS_RECONSTRUCTION_WENOZ_HPP
#define CORE_NUMERICS_RECONSTRUCTION_WENOZ_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/utilities/index/index.hpp"
#include "core/numerics/point_values_handler/troubled_cell_detector.hpp"
#include "core/numerics/reconstructions/fallback_study.hpp"
#include <array>
#include <cmath>
#include <utility>

namespace PHARE::core
{
template<typename GridLayout, typename SlopeLimiter = void, bool PointValues = false>
class WENOZReconstruction
{
public:
    static constexpr auto nghosts     = 3;
    static constexpr bool pointValues = PointValues;
    // the recentering in center_reconstruct must be as accurate as the reconstruction
    static constexpr std::size_t projectionOrder = PointValues ? 4 : 2;

    using GridLayout_t = GridLayout;

    template<auto direction, typename Field>
    static auto reconstruct(Field const& F, MeshIndex<Field::dimension> index)
    {
        auto u_3
            = F(GridLayout::template previous<direction>(GridLayout::template previous<direction>(
                GridLayout::template previous<direction>(index))));
        auto u_2 = F(GridLayout::template previous<direction>(
            GridLayout::template previous<direction>(index)));
        auto u_1 = F(GridLayout::template previous<direction>(index));
        auto u   = F(index);
        auto u1  = F(GridLayout::template next<direction>(index));
        auto u2
            = F(GridLayout::template next<direction>(GridLayout::template next<direction>(index)));

        return std::make_pair(recons_wenoz_L_(u_3, u_2, u_1, u, u1),
                              recons_wenoz_R_(u_2, u_1, u, u1, u2));
    }

    // STUDY ONLY (exp/o4-ripples): per side, the cell-average coefficients in place of the
    // point-value ones (avgL: the cell before the face, avgR: the cell after it).
    template<auto direction, typename Field>
    static auto reconstruct(Field const& F, MeshIndex<Field::dimension> index, bool const avgL,
                            bool const avgR)
    {
        using Avg = WENOZReconstruction<GridLayout, SlopeLimiter, false>;
        auto pv   = reconstruct<direction>(F, index);
        if ((avgL || avgR) && RippleKnobs::get().minmodFallback)
        {
            auto const m2 = F(GridLayout::template previous<direction>(
                GridLayout::template previous<direction>(index)));
            auto const m1 = F(GridLayout::template previous<direction>(index));
            auto const u0 = F(index);
            auto const p1 = F(GridLayout::template next<direction>(index));
            if (avgL)
                pv.first = m1 + 0.5 * minmod_(u0 - m1, m1 - m2);
            if (avgR)
                pv.second = u0 - 0.5 * minmod_(p1 - u0, u0 - m1);
            return pv;
        }
        if (avgL || avgR)
        {
            auto const av = Avg::template reconstruct<direction>(F, index);
            if (avgL)
                pv.first = av.first;
            if (avgR)
                pv.second = av.second;
        }
        return pv;
    }

    template<auto direction, auto src, auto dst, typename Field>
    static auto center_reconstruct(Field const& U, MeshIndex<Field::dimension> index,
                                   bool const avgL, bool const avgR)
    {
        using Avg = WENOZReconstruction<GridLayout, SlopeLimiter, false>;
        auto pv   = center_reconstruct<direction, src, dst>(U, index);
        if (avgL || avgR)
        {
            // same fourth-order projection of the face field, average coefficients along the sweep
            auto const P = [&](auto const& idx) {
                if (RippleKnobs::get().proj2)
                    return GridLayout::template project<src, dst, 2>(U, idx);
                return GridLayout::template project<src, dst, projectionOrder>(U, idx);
            };
            auto const p1 = GridLayout::template previous<direction>(index);
            auto const p2 = GridLayout::template previous<direction>(p1);
            auto const p3 = GridLayout::template previous<direction>(p2);
            auto const n1 = GridLayout::template next<direction>(index);
            auto const n2 = GridLayout::template next<direction>(n1);
            if (RippleKnobs::get().minmodFallback)
            {
                if (avgL)
                    pv.first = P(p1) + 0.5 * minmod_(P(index) - P(p1), P(p1) - P(p2));
                if (avgR)
                    pv.second = P(index) - 0.5 * minmod_(P(n1) - P(index), P(index) - P(p1));
                return pv;
            }
            if (avgL)
                pv.first = Avg::left(P(p3), P(p2), P(p1), P(index), P(n1));
            if (avgR)
                pv.second = Avg::right(P(p2), P(p1), P(index), P(n1), P(n2));
        }
        return pv;
    }

    // STUDY ONLY (exp/o4-fallback): shared smoothness indicators (PHARE_FB_SSI)
    using Betas = std::array<double, 3>;

    static Betas compute_IS(double const ull, double const ul, double const u, double const ur,
                            double const urr)
    {
        return {(13. / 12.) * (ull - 2. * ul + u) * (ull - 2. * ul + u)
                    + (1. / 4.) * (ull - 4. * ul + 3. * u) * (ull - 4. * ul + 3. * u),
                (13. / 12.) * (ul - 2. * u + ur) * (ul - 2. * u + ur)
                    + (1. / 4.) * (ul - ur) * (ul - ur),
                (13. / 12.) * (u - 2. * ur + urr) * (u - 2. * ur + urr)
                    + (1. / 4.) * (3. * u - 4. * ur + urr) * (3. * u - 4. * ur + urr)};
    }

    // value at the left (resp. right) face of the cell whose 5-cell stencil is given, with the
    // given betas in place of the stencil's own
    static double leftFaceShared(double const ull, double const ul, double const u, double const ur,
                                 double const urr, Betas const& b)
    {
        if constexpr (PointValues)
        {
            auto const [w0, w1, w2] = weights_(b, 5. / 16., 5. / 8., 1. / 16.);
            return w0 * ((3. / 8.) * u + (6. / 8.) * ul - (1. / 8.) * ull)
                   + w1 * (-(1. / 8.) * ur + (6. / 8.) * u + (3. / 8.) * ul)
                   + w2 * ((3. / 8.) * urr - (10. / 8.) * ur + (15. / 8.) * u);
        }
        else
        {
            auto const [w0, w1, w2] = weights_(b, 3. / 10., 3. / 5., 1. / 10.);
            return w0 * ((1. / 3.) * u + (5. / 6.) * ul - (1. / 6.) * ull)
                   + w1 * (-(1. / 6.) * ur + (5. / 6.) * u + (1. / 3.) * ul)
                   + w2 * ((1. / 3.) * urr - (7. / 6.) * ur + (11. / 6.) * u);
        }
    }

    // STUDY ONLY (exp/o4-ssi100): the same face values with given weights (point values only)
    static double leftFaceW(double const ull, double const ul, double const u, double const ur,
                            double const urr, Betas const& w)
    {
        return w[0] * ((3. / 8.) * u + (6. / 8.) * ul - (1. / 8.) * ull)
               + w[1] * (-(1. / 8.) * ur + (6. / 8.) * u + (3. / 8.) * ul)
               + w[2] * ((3. / 8.) * urr - (10. / 8.) * ur + (15. / 8.) * u);
    }
    static double rightFaceW(double const ull, double const ul, double const u, double const ur,
                             double const urr, Betas const& w)
    {
        return w[0] * ((3. / 8.) * ull - (10. / 8.) * ul + (15. / 8.) * u)
               + w[1] * (-(1. / 8.) * ul + (6. / 8.) * u + (3. / 8.) * ur)
               + w[2] * ((3. / 8.) * u + (6. / 8.) * ur - (1. / 8.) * urr);
    }

    static double rightFaceShared(double const ull, double const ul, double const u,
                                  double const ur, double const urr, Betas const& b)
    {
        if constexpr (PointValues)
        {
            auto const [w0, w1, w2] = weights_(b, 1. / 16., 5. / 8., 5. / 16.);
            return w0 * ((3. / 8.) * ull - (10. / 8.) * ul + (15. / 8.) * u)
                   + w1 * (-(1. / 8.) * ul + (6. / 8.) * u + (3. / 8.) * ur)
                   + w2 * ((3. / 8.) * u + (6. / 8.) * ur - (1. / 8.) * urr);
        }
        else
        {
            auto const [w0, w1, w2] = weights_(b, 1. / 10., 3. / 5., 3. / 10.);
            return w0 * ((1. / 3.) * ull - (7. / 6.) * ul + (11. / 6.) * u)
                   + w1 * (-(1. / 6.) * ul + (5. / 6.) * u + (1. / 3.) * ur)
                   + w2 * ((1. / 3.) * u + (5. / 6.) * ur - (1. / 6.) * urr);
        }
    }

    static auto weights_(Betas const& b, double const d0, double const d1, double const d2)
    {
        static constexpr auto eps = 1.e-40;
        auto const tau5           = std::abs(b[0] - b[2]);
        // STUDY ONLY (exp/o4-ssi100): PHARE_SSI_ZP, WENO-Z exponent (1 = feat/mhd-ssi default)
        auto const zp = FallbackKnobs::get().ssiZp;
        auto const z  = [&](double const bk) {
            auto const r = tau5 / (bk + eps);
            return zp == 1 ? r : std::pow(r, zp);
        };
        auto const a0 = d0 * (1. + z(b[0]));
        auto const a1 = d1 * (1. + z(b[1]));
        auto const a2 = d2 * (1. + z(b[2]));
        auto const sum            = a0 + a1 + a2;
        return std::array<double, 3>{a0 / sum, a1 / sum, a2 / sum};
    }

    static double minmod_(double const a, double const b)
    {
        return a * b <= 0. ? 0. : (std::abs(a) < std::abs(b) ? a : b);
    }

    static auto left(auto const a, auto const b, auto const c, auto const d, auto const e)
    {
        return recons_wenoz_L_(a, b, c, d, e);
    }
    static auto right(auto const a, auto const b, auto const c, auto const d, auto const e)
    {
        return recons_wenoz_R_(a, b, c, d, e);
    }

    template<auto direction, auto src, auto dst, typename Field>
    static auto center_reconstruct(Field const& U, MeshIndex<Field::dimension> index)
    {
        auto u_3 = GridLayout::template project<src, dst, projectionOrder>(
            U, GridLayout::template previous<direction>(GridLayout::template previous<direction>(
                   GridLayout::template previous<direction>(index))));
        auto u_2 = GridLayout::template project<src, dst, projectionOrder>(
            U, GridLayout::template previous<direction>(
                   GridLayout::template previous<direction>(index)));
        auto u_1 = GridLayout::template project<src, dst, projectionOrder>(
            U, GridLayout::template previous<direction>(index));
        auto u  = GridLayout::template project<src, dst, projectionOrder>(U, index);
        auto u1 = GridLayout::template project<src, dst, projectionOrder>(
            U, GridLayout::template next<direction>(index));
        auto u2 = GridLayout::template project<src, dst, projectionOrder>(
            U, GridLayout::template next<direction>(GridLayout::template next<direction>(index)));

        return std::make_pair(recons_wenoz_L_(u_3, u_2, u_1, u, u1),
                              recons_wenoz_R_(u_2, u_1, u, u1, u2));
    }

private:
    static auto recons_wenoz_L_(auto const ull, auto const ul, auto const u, auto const ur,
                                auto const urr)
    {
        if constexpr (PointValues)
        {
            if (RippleKnobs::get().avgRecAll) // STUDY ONLY: average coefficients everywhere, CT too
                return WENOZReconstruction<GridLayout, SlopeLimiter, false>::left(ull, ul, u, ur,
                                                                                  urr);
            static constexpr auto dL0  = 1. / 16.;
            static constexpr auto dL1  = 5. / 8.;
            static constexpr auto dL2  = 5. / 16.;
            auto const [wL0, wL1, wL2] = compute_wenoz_weights(ull, ul, u, ur, urr, dL0, dL1, dL2);
            return wL0 * ((3. / 8.) * ull - (10. / 8.) * ul + (15. / 8.) * u)
                   + wL1 * (-(1. / 8.) * ul + (6. / 8.) * u + (3. / 8.) * ur)
                   + wL2 * ((3. / 8.) * u + (6. / 8.) * ur - (1. / 8.) * urr);
        }
        else
        {
            static constexpr auto dL0  = 1. / 10.;
            static constexpr auto dL1  = 3. / 5.;
            static constexpr auto dL2  = 3. / 10.;
            auto const [wL0, wL1, wL2] = compute_wenoz_weights(ull, ul, u, ur, urr, dL0, dL1, dL2);
            return wL0 * ((1. / 3.) * ull - (7. / 6.) * ul + (11. / 6.) * u)
                   + wL1 * (-(1. / 6.) * ul + (5. / 6.) * u + (1. / 3.) * ur)
                   + wL2 * ((1. / 3.) * u + (5. / 6.) * ur - (1. / 6.) * urr);
        }
    }

    static auto recons_wenoz_R_(auto const ull, auto const ul, auto const u, auto const ur,
                                auto const urr)
    {
        if constexpr (PointValues)
        {
            if (RippleKnobs::get().avgRecAll)
                return WENOZReconstruction<GridLayout, SlopeLimiter, false>::right(ull, ul, u, ur,
                                                                                   urr);
            static constexpr auto dR0  = 5. / 16.;
            static constexpr auto dR1  = 5. / 8.;
            static constexpr auto dR2  = 1. / 16.;
            auto const [wR0, wR1, wR2] = compute_wenoz_weights(ull, ul, u, ur, urr, dR0, dR1, dR2);
            return wR0 * ((3. / 8.) * u + (6. / 8.) * ul - (1. / 8.) * ull)
                   + wR1 * (-(1. / 8.) * ur + (6. / 8.) * u + (3. / 8.) * ul)
                   + wR2 * ((3. / 8.) * urr - (10. / 8.) * ur + (15. / 8.) * u);
        }
        else
        {
            static constexpr auto dR0  = 3. / 10.;
            static constexpr auto dR1  = 3. / 5.;
            static constexpr auto dR2  = 1. / 10.;
            auto const [wR0, wR1, wR2] = compute_wenoz_weights(ull, ul, u, ur, urr, dR0, dR1, dR2);
            return wR0 * ((1. / 3.) * u + (5. / 6.) * ul - (1. / 6.) * ull)
                   + wR1 * (-(1. / 6.) * ur + (5. / 6.) * u + (1. / 3.) * ul)
                   + wR2 * ((1. / 3.) * urr - (7. / 6.) * ur + (11. / 6.) * u);
        }
    }

    static auto compute_wenoz_weights(auto const ull, auto const ul, auto const u, auto const ur,
                                      auto const urr, auto const d0, auto const d1, auto const d2)
    {
        static constexpr auto eps = 1.e-40;

        auto const beta0 = (13. / 12.) * (ull - 2. * ul + u) * (ull - 2. * ul + u)
                           + (1. / 4.) * (ull - 4. * ul + 3. * u) * (ull - 4. * ul + 3. * u);
        auto const beta1 = (13. / 12.) * (ul - 2. * u + ur) * (ul - 2. * u + ur)
                           + (1. / 4.) * (ul - ur) * (ul - ur);
        auto const beta2 = (13. / 12.) * (u - 2. * ur + urr) * (u - 2. * ur + urr)
                           + (1. / 4.) * (3. * u - 4. * ur + urr) * (3. * u - 4. * ur + urr);

        auto const tau5 = std::abs(beta0 - beta2);

        auto const alpha0 = d0 * (1. + tau5 / (beta0 + eps));
        auto const alpha1 = d1 * (1. + tau5 / (beta1 + eps));
        auto const alpha2 = d2 * (1. + tau5 / (beta2 + eps));

        auto const sum_alpha = alpha0 + alpha1 + alpha2;

        return std::make_tuple(alpha0 / sum_alpha, alpha1 / sum_alpha, alpha2 / sum_alpha);
    }
};

} // namespace PHARE::core

#endif
