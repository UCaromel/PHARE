#ifndef PHARE_CORE_NUMERICS_KRYLOV_CONJUGATE_GRADIENT_HPP
#define PHARE_CORE_NUMERICS_KRYLOV_CONJUGATE_GRADIENT_HPP

#include "core/numerics/krylov/weighted_dot.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>


namespace PHARE::core
{
/**
 * @brief conjugateGradient solves A x = b from x = 0, A symmetric and positive on the space of b:
 * for a periodic Laplacian, b must have a zero mean. Stops at the tolerance, relative to |b|, or
 * after maxIterations, or when only the kernel of A is left, which is not an error: a few
 * iterations may be all the caller wants. Throws when b or A p is not finite. Two reductions per
 * iteration.
 */
inline KrylovReport conjugateGradient(auto&& apply, WeightedDot& dot, std::vector<double> const& b,
                                      std::vector<double>& x, double const tolerance,
                                      std::size_t const maxIterations)
{
    KrylovReport report;
    x.assign(b.size(), 0.);

    auto r           = b;
    auto rr          = dot(r, r);
    auto const normB = std::sqrt(rr);
    if (!std::isfinite(normB))
        throw std::runtime_error("conjugateGradient: the right hand side is not finite");
    report.converged = normB == 0.;

    auto p = r;
    std::vector<double> Ap(b.size());
    while (!report.converged and report.iterations < maxIterations)
    {
        apply(p, Ap);
        ++report.applications;
        ++report.iterations;

        auto const pAp = dot(p, Ap);
        if (!std::isfinite(pAp))
            throw std::runtime_error("conjugateGradient: the operator gave a value not finite");
        if (pAp <= 0.) // b was round-off, in the kernel of A
            break;
        auto const alpha = rr / pAp;
        axpy(alpha, p, x);
        axpy(-alpha, Ap, r);

        auto const newRr = dot(r, r);
        auto const ratio = newRr / rr;
        rr               = newRr;
        report.residual  = std::sqrt(rr) / normB;
        report.converged = report.residual <= tolerance;
        for (std::size_t i = 0; i < p.size(); ++i)
            p[i] = r[i] + ratio * p[i];
    }
    return report;
}

} // namespace PHARE::core

#endif
