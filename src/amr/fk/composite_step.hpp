#ifndef PHARE_AMR_FK_COMPOSITE_STEP_HPP
#define PHARE_AMR_FK_COMPOSITE_STEP_HPP

#include "core/numerics/krylov/gmres.hpp"
#include "core/numerics/krylov/weighted_dot.hpp"

#include "amr/fk/composite_fill.hpp"
#include "amr/fk/composite_levels.hpp"
#include "amr/fk/composite_operator.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace PHARE::amr::fk
{
/** What the particles do in a step of the fields, on the work arrays E and J of CompositeStep. All
 * empty: vacuum. */
struct Plasma
{
    // J = Jhat, and the mass matrices, both with the particles rotating in half.B
    std::function<void()> deposit;
    // J = transpose(F) M F E
    std::function<void()> response;

    explicit operator bool() const { return static_cast<bool>(deposit); }
};


struct FieldStep
{
    double dt, c2;
    double tolerance, firstTolerance; // of the solve that gives E, and of the one that gives half.B
    bool rotateInHalfStepB = true;
};


/**
 * @brief CompositeStep advances E and B on all the levels together, with one time step: the fields
 * part of the step of SolverEcsim (see there), solved over all the levels at once.
 *
 * E and B are the arrays of the patches, as in CompositeFill. After a step, or complete(), they
 * have a value everywhere, ghosts included: the coarse samples a finer level covers hold its
 * averages.
 *
 * Total energy is that of the unknowns, with their volumes (CompositeOperator::energies).
 */
template<std::size_t dim>
class CompositeStep
{
public:
    using Operator = CompositeOperator<dim>;
    using Views    = Operator::Views;
    using Vector   = Operator::Vector;
    using Reduce   = core::WeightedDot::Reduce;

    struct Fields
    {
        Views E, B;
    };

    struct Iterations
    {
        std::size_t first = 0, second = 0;
    };


    /** half: E' and the B at half step, as the particles read them, before F. widths: of the fill
     * of B, for them */
    CompositeStep(CompositeLevels<dim> const& levels, Operator op, Fields half, Reduce reduce,
                  FillWidths const widths = {})
        : levels_{levels}
        , operator_{std::move(op)}
        , half_{std::move(half)}
        , dot_{operator_.weights(), std::move(reduce)}
        , particlesB_{levels, Quantity::magnetic, widths}
        , allE_{levels, Quantity::electric, {.strip = FillWidths::everywhere}}
        , allB_{levels,
                Quantity::magnetic,
                {.strip = FillWidths::everywhere},
                /*rebuildBorderB=*/false}
    {
    }


    // from values of E on the unknowns, and of B on the faces that are advanced
    void complete(Fields const& f)
    {
        allE_.fill(f.E);
        allB_.fill(f.B);
    }


    Iterations operator()(Fields const& f, FieldStep const& step, Plasma const& plasma,
                          core::Gmres& gmres)
    {
        Iterations iterations;
        auto const massCoef = 0.5 * step.dt * step.c2;
        operator_.toVector(f.E, oldE_);
        eHalf_ = oldE_;
        operator_.addCurlB(oldE_, f.B, massCoef, source_);

        if (plasma)
        {
            copyB_(f.B);
            particlesB_.fill(half_.B);
            if (step.rotateInHalfStepB)
            {
                plasma.deposit();
                iterations.first = solve_(step, step.firstTolerance, plasma, gmres);
                operator_.fillE(eHalf_, half_.E);
                operator_.faraday(f.B, half_.E, half_.B, 0.5 * step.dt);
                particlesB_.fill(half_.B);
            }
            plasma.deposit();
        }
        iterations.second = solve_(step, step.tolerance, plasma, gmres);

        operator_.fillE(eHalf_, half_.E);
        operator_.faraday(f.B, half_.E, f.B, step.dt);
        for (std::size_t n = 0; n < oldE_.size(); ++n)
            oldE_[n] = 2. * eHalf_[n] - oldE_[n];
        operator_.toViews(oldE_, f.E);
        complete(f);
        return iterations;
    }


    std::array<double, 2> energies(Fields const& f) const { return operator_.energies(f.E, f.B); }

    std::size_t reductions() const { return dot_.reductions(); }

    // of the solves, and of all that is done once per step
    ExchangeCount solveCount() const { return operator_.count(); }
    ExchangeCount stepCount() const
    {
        ExchangeCount count;
        for (auto const* fill : {&particlesB_, &allE_, &allB_})
            count += fill->count();
        return count;
    }


private:
    // from the first guess in eHalf_, and leaves the solution there
    std::size_t solve_(FieldStep const& step, double const tolerance, Plasma const& plasma,
                       core::Gmres& gmres)
    {
        auto const massCoef = 0.5 * step.dt * step.c2;
        auto const curlCoef = 0.5 * step.dt * massCoef;
        if (plasma)
            operator_.addDeposit(source_, -massCoef, rhs_);
        else
            rhs_ = source_;

        auto const report = gmres.solve(
            [&](Vector const& in, Vector& out) {
                operator_.apply(in, out, curlCoef, massCoef, plasma.response);
            },
            dot_, rhs_, eHalf_, tolerance);

        if (!report.converged)
            throw std::runtime_error("CompositeStep: no convergence in "
                                     + std::to_string(report.iterations) + " iterations, residual "
                                     + std::to_string(report.residual / tolerance)
                                     + " times the tolerance");
        return report.iterations;
    }

    void copyB_(Views const& B) const
    {
        forEachArray(levels_, Quantity::magnetic, [&](auto l, auto i, auto c) {
            auto const& from = B[l][i][c];
            std::copy_n(from.data, from.box.size(), half_.B[l][i][c].data);
        });
    }


    CompositeLevels<dim> const& levels_;
    Operator operator_;
    Fields half_;
    core::WeightedDot dot_;
    CompositeFill<dim> particlesB_, allE_, allB_;
    Vector oldE_, eHalf_, source_, rhs_; // source_: the right hand side without Jhat
};

} // namespace PHARE::amr::fk

#endif
