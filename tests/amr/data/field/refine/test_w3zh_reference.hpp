#ifndef PHARE_TEST_W3ZH_REFERENCE_HPP
#define PHARE_TEST_W3ZH_REFERENCE_HPP

#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/utilities/point/point.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>

// The children the w3z_h rule must give, written out from its definition without the kernel or the
// rule type: what the kernel tests compare against, for a mesh size of their choice per direction.
// `u` is a callable Point<int, dim> (coarse index) -> double.
namespace PHARE::test::w3zh
{
// slope of the row (um, u0, up) of coarse mesh size h, for the length l
inline double slope(double um, double u0, double up, double h, double l)
{
    double const L = u0 - um, R = up - u0;
    double const betaL = L * L, betaR = R * R;
    double const tau    = std::abs(betaL - betaR);
    double const eps    = (h / l) * (h / l);
    double const alphaL = 0.5 * (1. + std::pow(tau / (betaL + eps), 2));
    double const alphaR = 0.5 * (1. + std::pow(tau / (betaR + eps), 2));
    return (alphaL * L + alphaR * R) / (alphaL + alphaR);
}

// Product mode at fine index f: for each coarse node around f in the primal directions (one node
// where f sits on it, two where it sits between), the unlimited tensor product of the dual rows
// (-sigma/8, 1, sigma/8) plus sigma_d (s_d - c_d) / 4 per dual direction; the mean over the nodes.
template<std::size_t dim, typename CoarseFn>
double productChild(CoarseFn const& u, core::Point<int, dim> const& f,
                    std::array<core::QtyCentering, dim> const& centering,
                    std::array<double, dim> const& h, double l)
{
    using Point_t = core::Point<int, dim>;

    Point_t I;
    std::array<double, dim> sigma{};
    std::array<bool, dim> between{};
    std::size_t nNodes = 1;
    for (std::size_t d = 0; d < dim; ++d)
    {
        bool const odd = f[d] & 1;
        I[d]           = (f[d] - odd) / 2;
        if (centering[d] == core::QtyCentering::dual)
            sigma[d] = odd ? 1. : -1.;
        else if (odd)
        {
            between[d] = true;
            nNodes *= 2;
        }
    }

    std::size_t nOffsets = 1;
    for (std::size_t d = 0; d < dim; ++d)
        nOffsets *= 3;

    double sum = 0.;
    for (std::size_t node = 0, bit = 0; node < nNodes; ++node, bit = 0)
    {
        Point_t J{I};
        for (std::size_t d = 0; d < dim; ++d)
            if (between[d])
                J[d] += static_cast<int>((node >> bit++) & 1u);

        for (std::size_t o = 0; o < nOffsets; ++o)
        {
            Point_t at{J};
            double weight    = 1.;
            std::size_t rest = o;
            for (std::size_t d = 0; d < dim; ++d, rest /= 3)
            {
                int const k = static_cast<int>(rest % 3) - 1;
                if (k == 0)
                    continue;
                weight *= centering[d] == core::QtyCentering::dual ? k * sigma[d] / 8. : 0.;
                at[d] += k;
            }
            if (weight != 0.)
                sum += weight * u(at);
        }

        for (std::size_t d = 0; d < dim; ++d)
        {
            if (centering[d] != core::QtyCentering::dual)
                continue;
            Point_t m{J}, p{J};
            m[d] -= 1;
            p[d] += 1;
            double const c = (u(p) - u(m)) / 2.;
            sum += sigma[d] * (slope(u(m), u(J), u(p), h[d], l) - c) / 4.;
        }
    }
    return sum / static_cast<double>(nNodes);
}

// The value at p after refining the first nRefined directions of `order`, one after the other:
// p is a fine index along those and a coarse one along the others. The last refinement, along d,
// reads the three neighbours one coarse cell of d apart, hence h[d].
template<std::size_t dim, typename CoarseFn>
double sweepValue(CoarseFn const& u, core::Point<int, dim> const& p,
                  std::array<std::size_t, dim> const& order, std::size_t nRefined,
                  std::array<core::QtyCentering, dim> const& centering,
                  std::array<double, dim> const& h, double l)
{
    if (nRefined == 0)
        return u(p);

    std::size_t const d = order[nRefined - 1];
    bool const odd      = p[d] & 1;
    auto const at       = [&](int k) {
        core::Point<int, dim> q{p};
        q[d] = (p[d] - odd) / 2 + k;
        return sweepValue(u, q, order, nRefined - 1, centering, h, l);
    };

    if (centering[d] == core::QtyCentering::primal)
        return odd ? 0.5 * (at(0) + at(1)) : at(0);

    double const u0 = at(0);
    return u0 + (odd ? 1. : -1.) * slope(at(-1), u0, at(1), h[d], l) / 4.;
}

// Sweeps mode at fine index f: the mean over every order of the directions.
template<std::size_t dim, typename CoarseFn>
double sweepsChild(CoarseFn const& u, core::Point<int, dim> const& f,
                   std::array<core::QtyCentering, dim> const& centering,
                   std::array<double, dim> const& h, double l)
{
    std::array<std::size_t, dim> order{};
    std::iota(order.begin(), order.end(), std::size_t{0});
    double sum          = 0.;
    std::size_t nOrders = 0;
    do
    {
        sum += sweepValue(u, f, order, dim, centering, h, l);
        ++nOrders;
    } while (std::next_permutation(order.begin(), order.end()));
    return sum / static_cast<double>(nOrders);
}

// the mesh sizes of the directions shifted by one: what a kernel mixing directions up would use
template<std::size_t dim>
std::array<double, dim> rotated(std::array<double, dim> const& h)
{
    std::array<double, dim> r{};
    for (std::size_t d = 0; d < dim; ++d)
        r[d] = h[(d + 1) % dim];
    return r;
}

} // namespace PHARE::test::w3zh

#endif
