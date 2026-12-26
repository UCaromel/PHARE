#ifndef PHARE_CORE_NUMERICS_KRYLOV_GMRES_HPP
#define PHARE_CORE_NUMERICS_KRYLOV_GMRES_HPP

#include "core/numerics/krylov/weighted_dot.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>


namespace PHARE::core
{
/**
 * @brief Gmres solves A x = b by restarted GMRES. The operator is a function apply(x, y) setting
 * y = A x. x holds the first guess on entry.
 *
 * Orthogonalization: two classical Gram-Schmidt passes, each with its products reduced together,
 * so two reductions per iteration. The norm of the new vector comes with the second one.
 *
 * Converged when the residual is below tolerance |b|, in the norm of the WeightedDot. This
 * residual is the one GMRES carries along, not recomputed from x at the end.
 */
class Gmres
{
    using Vector = std::vector<double>;

public:
    Gmres(std::size_t const restart, std::size_t const maxIterations)
        : restart_{restart}
        , maxIterations_{maxIterations}
        , hessenberg_((restart + 1) * restart)
        , cos_(restart)
        , sin_(restart)
        , rhs_(restart + 1)
    {
        if (restart == 0)
            throw std::runtime_error("Gmres: restart must be positive");
    }


    KrylovReport solve(auto&& apply, WeightedDot& dot, Vector const& b, Vector& x,
                       double const tolerance)
    {
        KrylovReport report;
        auto const n = b.size();

        auto const normB = std::sqrt(dot(b, b));
        if (normB == 0.)
        {
            x.assign(n, 0.);
            report.converged = true;
            return report;
        }

        while (true)
        {
            // residual of the current x, first vector of the basis
            auto& v0 = vector_(0, n);
            apply(x, v0);
            ++report.applications;
            for (std::size_t i = 0; i < n; ++i)
                v0[i] = b[i] - v0[i];
            auto const beta = std::sqrt(dot(v0, v0));
            if (!std::isfinite(beta))
                throw std::runtime_error("Gmres: the residual is not finite");

            report.residual  = beta / normB;
            report.converged = report.residual <= tolerance;
            if (report.converged or report.iterations >= maxIterations_)
                return report;

            scale_(v0, 1. / beta);
            rhs_.assign(restart_ + 1, 0.);
            rhs_[0] = beta;

            std::size_t k = 0;
            while (k < restart_ and report.iterations < maxIterations_ and !report.converged)
            {
                auto& w = vector_(k + 1, n);
                apply(basis_[k], w);
                ++report.applications;
                ++report.iterations;

                auto const norm = orthogonalize_(dot, k, w);
                rotate_(k, norm);
                ++k;

                report.residual  = std::abs(rhs_[k]) / normB;
                report.converged = report.residual <= tolerance;
                if (!report.converged and norm > 0.)
                    scale_(w, 1. / norm);
            }
            update_(k, x);
            if (report.converged)
                return report;
        }
    }

    std::size_t bytes() const
    {
        std::size_t nbr = 0;
        for (auto const& v : basis_)
            nbr += v.capacity();
        return nbr * sizeof(double);
    }


private:
    Vector& vector_(std::size_t const i, std::size_t const n)
    {
        while (basis_.size() <= i)
            basis_.emplace_back();
        basis_[i].resize(n);
        return basis_[i];
    }

    static void scale_(Vector& v, double const a)
    {
        for (auto& e : v)
            e *= a;
    }

    double& h_(std::size_t const i, std::size_t const j)
    {
        return hessenberg_[j * (restart_ + 1) + i];
    }

    // w -= its projection on basis 0..k, coefficients in column k. Returns the norm of what is left
    double orthogonalize_(WeightedDot& dot, std::size_t const k, Vector& w)
    {
        for (std::size_t j = 0; j <= k; ++j)
            h_(j, k) = 0.;

        double norm2 = 0.;
        for (int pass = 0; pass < 2; ++pass)
        {
            products_.resize(k + 2);
            for (std::size_t j = 0; j <= k; ++j)
                products_[j] = dot.local(basis_[j], w);
            products_[k + 1] = dot.local(w, w);
            dot.sumOverRanks(products_);

            norm2 = products_[k + 1];
            for (std::size_t j = 0; j <= k; ++j)
            {
                axpy(-products_[j], basis_[j], w);
                h_(j, k) += products_[j];
                norm2 -= products_[j] * products_[j];
            }
        }
        // the second pass removes next to nothing, unless w was in the span of the basis
        if (norm2 <= 1e-2 * products_[k + 1])
            norm2 = dot(w, w);
        return std::sqrt(norm2);
    }

    // Givens rotations: column k becomes upper triangular
    void rotate_(std::size_t const k, double const norm)
    {
        for (std::size_t j = 0; j < k; ++j)
        {
            auto const a = h_(j, k), b = h_(j + 1, k);
            h_(j, k)     = cos_[j] * a + sin_[j] * b;
            h_(j + 1, k) = cos_[j] * b - sin_[j] * a;
        }
        auto const r = std::hypot(h_(k, k), norm);
        if (r == 0.)
            throw std::runtime_error("Gmres: singular operator");
        cos_[k]     = h_(k, k) / r;
        sin_[k]     = norm / r;
        h_(k, k)    = r;
        rhs_[k + 1] = -sin_[k] * rhs_[k];
        rhs_[k] *= cos_[k];
    }

    // x += basis y, with y the solution of the triangular system of size k
    void update_(std::size_t const k, Vector& x)
    {
        Vector y(k);
        for (std::size_t i = k; i-- > 0;)
        {
            y[i] = rhs_[i];
            for (std::size_t j = i + 1; j < k; ++j)
                y[i] -= h_(i, j) * y[j];
            y[i] /= h_(i, i);
        }
        for (std::size_t j = 0; j < k; ++j)
            axpy(y[j], basis_[j], x);
    }


    std::size_t restart_, maxIterations_;
    std::vector<Vector> basis_;
    Vector hessenberg_; // by column
    Vector cos_, sin_, rhs_, products_;
};

} // namespace PHARE::core

#endif
