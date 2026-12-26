#ifndef PHARE_CORE_NUMERICS_KRYLOV_WEIGHTED_DOT_HPP
#define PHARE_CORE_NUMERICS_KRYLOV_WEIGHTED_DOT_HPP

#include <cstddef>
#include <functional>
#include <span>
#include <utility>
#include <vector>


namespace PHARE::core
{
/**
 * @brief WeightedDot is the scalar product of the Krylov solvers, on vectors distributed over the
 * ranks: sum_i w_i x_i y_i, summed over the ranks by `reduce`. An unknown stored several times
 * (nodes shared by patches) weighs one over its number of copies, and so counts once.
 *
 * reductions() counts the calls to `reduce`: products needed at the same time are reduced together.
 */
class WeightedDot
{
public:
    using Vector = std::vector<double>;
    using Reduce = std::function<void(std::span<double>)>;

    explicit WeightedDot(
        Vector weights = {}, Reduce reduce = [](std::span<double>) {})
        : weights_{std::move(weights)}
        , reduce_{std::move(reduce)}
    {
    }

    double operator()(Vector const& x, Vector const& y)
    {
        double product = local(x, y);
        sumOverRanks({&product, 1});
        return product;
    }

    // of this rank only, to be reduced by the caller with others
    double local(Vector const& x, Vector const& y) const
    {
        double sum = 0.;
        for (std::size_t i = 0; i < weights_.size(); ++i)
            sum += weights_[i] * x[i] * y[i];
        return sum;
    }

    void sumOverRanks(std::span<double> values)
    {
        reduce_(values);
        ++reductions_;
    }

    std::size_t size() const { return weights_.size(); }
    std::size_t reductions() const { return reductions_; }

private:
    Vector weights_;
    Reduce reduce_;
    std::size_t reductions_ = 0;
};


struct KrylovReport
{
    std::size_t iterations   = 0;
    std::size_t applications = 0; // of the operator
    double residual          = 0; // estimate, relative to the right hand side
    bool converged           = false;
};


// y += a x. One multiply-add per element: the copies of a shared unknown keep identical bits,
// whether the compiler puts them in a vector loop or in its scalar tail
inline void axpy(double const a, std::vector<double> const& x, std::vector<double>& y)
{
    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] += a * x[i];
}

} // namespace PHARE::core

#endif
