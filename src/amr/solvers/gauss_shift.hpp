#ifndef PHARE_AMR_SOLVERS_GAUSS_SHIFT_HPP
#define PHARE_AMR_SOLVERS_GAUSS_SHIFT_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/data/vecfield/vecfield_component.hpp"
#include "core/errors.hpp"
#include "core/models/quantities/hybrid_quantities.hpp"
#include "core/numerics/ecsim/ecsim_filter.hpp"
#include "core/numerics/ecsim/ecsim_interpolator.hpp"
#include "core/numerics/krylov/conjugate_gradient.hpp"
#include "core/numerics/pusher/half_step_leapfrog.hpp"

#include "amr/resources_manager/amr_utils.hpp"
#include "amr/solvers/fk_particles.hpp"
#include "amr/solvers/level_vector.hpp"
#include "amr/solvers/solver_field_evolvers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>


namespace PHARE::solver
{
/**
 * @brief GaussShift moves the electrons slightly at the end of an ECsim step, which does not
 * conserve charge on the grid, so that Gauss's law comes back. At t^{n+1}, with rho the charge at
 * x^{n+1} = x^{n+3/2} - (dt/2) v^{n+1}:
 *
 *     r = div E / c^2 - F rho                the residual, F the filter of the solver
 *     - laplacian(psi) = r - mean(r)
 *     d = grad(psi) / rho_e                  on the E nodes, rho_e the charge of the electrons
 *     x += d gathered at x^{n+1}             for the electrons: every population of charge < 0
 *
 * which changes rho by r at first order. Velocities do not change, nor does the energy. One pass
 * leaves the part of r a particle shape and F cannot follow, more passes reduce it. The mean of r
 * is the charge of the whole periodic domain, constant: no shift can change it.
 *
 * One level, periodic. Over several levels CompositeGauss does the sums and the solve, on the
 * fields of this class, between depositOnPatches() and displaceElectrons().
 */
template<typename FKModel>
class GaussShift
{
    using GridLayout                = FKModel::gridlayout_type;
    using VecField                  = FKModel::vecfield_type;
    using Field                     = FKModel::field_type;
    using level_t                   = FKModel::level_t;
    using Vector                    = std::vector<double>;
    static constexpr auto dimension = FKModel::dimension;

public:
    // in cells of the level, just below maxFKDisplacement
    static constexpr double largestShift = maxFKDisplacement * (1. - 1e-6);

    struct Counters
    {
        std::size_t iterations = 0, exchanges = 0, reductions = 0;
        std::size_t limited = 0; // electrons, on this rank
    };

    using Filter = core::EcsimFilter<GridLayout>;

    // iterations of the conjugate gradient are per pass
    GaussShift(std::size_t const passes, std::size_t const iterations, Filter const& filter,
               GhostPoison const poison)
        : passes_{passes}
        , iterations_{iterations}
        , filter_{filter}
        , poison_{poison}
    {
    }


    void fillMessengerInfo(amr::HybridMessengerInfo& info) const
    {
        info.sumBorderNodeFields.emplace_back(charge_.name());
        info.sumBorderNodeFields.emplace_back(electronCharge_.name());
        info.ghostNodeFields.emplace_back(psi_.name());
        info.ghostElectric.emplace_back(displacement_.name());
    }

    // after a change of the patches
    void reset() { dot_.reset(); }

    Counters const& counters() const { return counters_; }


    void operator()(level_t& level, FKModel& model, auto& messenger, auto const& patchBoxings,
                    double const dt, double const time)
    {
        auto& rm = *model.resourcesManager;
        LevelVector<GridLayout, std::decay_t<decltype(rm)>, level_t> const vectors{rm, level};

        if (passes_ > 0 and !dot_)
        {
            dot_ = vectors.scalarProduct(
                charge_, [&](auto& f) { messenger.fillNodeBorders(f, level, time); });
            ones_.assign(dot_->size(), 1.);
            nbrNodes_ = (*dot_)(ones_, ones_);
        }

        for (std::size_t pass = 0; pass < passes_; ++pass)
        {
            auto const reductionsBefore = dot_->reductions();

            depositCharge_(level, model, messenger, dt, time);
            residual_(level, model);
            solve_(vectors, level, model, messenger, time);
            displacementFromPsi_(level, model, messenger, time);
            moveElectrons_(level, model, messenger, patchBoxings, dt, time);

            counters_.reductions += dot_->reductions() - reductionsBefore + 1;
        }
    }


    std::size_t passes() const { return passes_; }
    std::size_t iterations() const { return iterations_; }

    auto& charge() { return charge_; }
    auto& electronCharge() { return electronCharge_; }
    auto& psi() { return psi_; }
    auto& displacement() { return displacement_; }


    /** charge() and electronCharge(): what the particles of each patch give at x^{n+1}, not summed
     * on the borders. The first must then go through the transpose of F */
    void depositOnPatches(level_t& level, FKModel& model, double const dt)
    {
        auto& rm = *model.resourcesManager;
        for (auto& patch : rm.enumerate(level, charge_, electronCharge_))
        {
            std::fill_n(charge_.data(), charge_.size(), 0.);
            std::fill_n(electronCharge_.data(), electronCharge_.size(), 0.);
        }

        core::EcsimInterpolator<dimension, FKModel::interp_order> interpolator;
        forEachFKPopulation(
            level, model, "GaussShift::charge",
            [&](auto const& patch, auto const& pop) {
                auto const layout = amr::layoutFromPatch<GridLayout>(patch);
                core::HalfStepLeapfrog<dimension> const leapfrog{layout.meshSize(), dt,
                                                                 maxFKDisplacement};
                for (auto const& particle : pop.domainParticles())
                {
                    auto const atIntegerTime = leapfrog.drifted(particle, -0.5 * dt);
                    interpolator.locate(atIntegerTime, layout);
                    interpolator.depositCharge(charge_, atIntegerTime, pop.charge());
                    if (pop.charge() < 0)
                        interpolator.depositCharge(electronCharge_, atIntegerTime, pop.charge());
                }
            },
            charge_, electronCharge_);
    }

    // transpose(F) of charge(), on the patches
    void filterCharge(level_t& level, FKModel& model)
    {
        auto& rm = *model.resourcesManager;
        if (filter_.active())
            for (auto& patch : rm.enumerate(level, charge_))
                filter_.transpose(amr::layoutFromPatch<GridLayout>(*patch), charge_);
    }


    /** By displacement(), set on the patch. Next to a dense plasma, the noise of its charge would
     * throw the few electrons around over more than a cell, which nothing downstream allows: along
     * each direction they stop just before. Neither the energy nor the velocities depend on the
     * shift, only more of the residual is left there. NaN and infinity still stop the run */
    void displaceElectrons(auto const& patch, auto& pop, double const dt)
    {
        if (pop.charge() >= 0)
            return;
        auto const layout = amr::layoutFromPatch<GridLayout>(patch);
        core::HalfStepLeapfrog<dimension> const leapfrog{layout.meshSize(), dt, maxFKDisplacement};
        core::EcsimInterpolator<dimension, FKModel::interp_order> interpolator;
        auto const meshSize = layout.meshSize();

        auto& particles = pop.domainParticles();
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            interpolator.locate(leapfrog.drifted(particles[i], -0.5 * dt), layout);
            auto d         = interpolator.template gatherE<GridLayout>(displacement_);
            bool isLimited = false;
            for (std::size_t c = 0; c < dimension; ++c)
                if (std::isfinite(d[c]) and std::abs(d[c]) / meshSize[c] >= maxFKDisplacement)
                {
                    d[c]      = std::copysign(largestShift * meshSize[c], d[c]);
                    isLimited = true;
                }
            counters_.limited += isLimited;
            leapfrog.displace(particles, i, d);
        }
    }


    //  ResourcesUser interface
    bool isUsable() const
    {
        return charge_.isUsable() and electronCharge_.isUsable() and psi_.isUsable()
               and displacement_.isUsable();
    }
    bool isSettable() const
    {
        return charge_.isSettable() and electronCharge_.isSettable() and psi_.isSettable()
               and displacement_.isSettable();
    }
    auto getCompileTimeResourcesViewList()
    {
        return std::forward_as_tuple(charge_, electronCharge_, psi_, displacement_);
    }
    auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(charge_, electronCharge_, psi_, displacement_);
    }


private:
    using Scalar = core::HybridQuantity::Scalar;

    // of all populations, filtered, and of the electrons, at x^{n+1}
    void depositCharge_(level_t& level, FKModel& model, auto& messenger, double const dt,
                        double const time)
    {
        depositOnPatches(level, model, dt);
        filterCharge(level, model);

        TimeSetter{level, model, time}(charge_, electronCharge_);
        messenger.fillNodeBorders(charge_, level, time);
        messenger.fillNodeBorders(electronCharge_, level, time);
        counters_.exchanges += 2;
    }

    // rhs_ = div E / c^2 - charge_
    void residual_(level_t& level, FKModel& model)
    {
        auto& rm      = *model.resourcesManager;
        auto& E       = model.state.electromag.E;
        auto const c2 = model.c2();

        rhs_.clear();
        for (auto& patch : rm.enumerate(level, E, charge_))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            layout.evalOnBox(charge_, [&](auto const... ijk) {
                double r = -charge_(ijk...);
                for (std::size_t d = 0; d < dimension; ++d)
                {
                    // E_d is dual along d: its node i is right of the primal node i
                    auto const scale = layout.inverseMeshSize(static_cast<core::Direction>(d)) / c2;
                    r += scale * (E[d](ijk...) - at_(E[d], d, -1, ijk...));
                }
                rhs_.push_back(r);
            });
        }
    }

    void solve_(auto const& vectors, level_t& level, FKModel& model, auto& messenger,
                double const time)
    {
        auto& rm        = *model.resourcesManager;
        auto const mean = (*dot_)(rhs_, ones_) / nbrNodes_;
        for (auto& r : rhs_)
            r -= mean;

        TimeSetter{level, model, time}(psi_);
        auto const minusLaplacian = [&](Vector const& in, Vector& out) {
            vectors.toFields(in, psi_);
            messenger.fillNodeGhosts(psi_, level, time);
            ++counters_.exchanges;
            poison_(level, model, psi_, /*claimed=*/1);

            std::size_t i = 0;
            for (auto& patch : rm.enumerate(level, psi_))
            {
                auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
                layout.evalOnBox(psi_, [&](auto const... ijk) {
                    double sum = 0.;
                    for (std::size_t d = 0; d < dimension; ++d)
                    {
                        auto const inv = layout.inverseMeshSize(static_cast<core::Direction>(d));
                        auto const neighbors = at_(psi_, d, 1, ijk...) + at_(psi_, d, -1, ijk...);
                        sum += inv * inv * (2. * psi_(ijk...) - neighbors);
                    }
                    out[i++] = sum;
                });
            }
        };
        auto const report
            = core::conjugateGradient(minusLaplacian, *dot_, rhs_, psiVector_, 1e-13, iterations_);
        counters_.iterations += report.iterations;
        vectors.toFields(psiVector_, psi_);
    }

    // where there are next to no electrons the shift is divided by a floor instead
    void displacementFromPsi_(level_t& level, FKModel& model, auto& messenger, double const time)
    {
        auto& rm = *model.resourcesManager;

        double largest = 0.;
        for (auto& patch : rm.enumerate(level, electronCharge_))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            layout.evalOnBox(electronCharge_, [&](auto const... ijk) {
                largest = std::max(largest, std::abs(electronCharge_(ijk...)));
            });
        }
        auto const floor = 1e-3 * maxOverRanks(largest);

        for (auto& patch : rm.enumerate(level, psi_, electronCharge_, displacement_))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            for (std::size_t c = 0; c < 3; ++c)
            {
                auto& Dc = displacement_[c];
                layout.evalOnBox(Dc, [&](auto const... ijk) {
                    Dc(ijk...) = 0.;
                    if (c >= dimension)
                        return;
                    auto const here = 0.5 * electronCharge_(ijk...);
                    auto const rhoE = here + 0.5 * at_(electronCharge_, c, 1, ijk...);
                    auto const grad = layout.inverseMeshSize(static_cast<core::Direction>(c))
                                      * (at_(psi_, c, 1, ijk...) - psi_(ijk...));
                    Dc(ijk...) = grad / (std::abs(rhoE) > floor ? rhoE : -floor);
                });
            }
        }
        TimeSetter{level, model, time}(displacement_);
        messenger.fillElectricGhosts(displacement_, level, time);
        ++counters_.exchanges;
        poison_(level, model, displacement_, /*claimed=*/Filter::particleReach);
    }

    void moveElectrons_(level_t& level, FKModel& model, auto& messenger, auto const& patchBoxings,
                        double const dt, double const time)
    {
        moveFKParticles(
            level, model, messenger, patchBoxings, time,
            [&](auto const& patch, auto& pop) { displaceElectrons(patch, pop, dt); },
            displacement_);
        ++counters_.exchanges;
    }

    // field at the node `shift` further along direction d
    static double at_(auto const& field, std::size_t const d, int const shift, auto const... ijk)
    {
        std::array<std::uint32_t, dimension> node{static_cast<std::uint32_t>(ijk)...};
        node[d] += shift;
        return field(node);
    }


    std::size_t passes_, iterations_;
    Filter filter_;
    GhostPoison poison_;

    Field charge_{"ecsim_charge", Scalar::rho};
    Field electronCharge_{"ecsim_electron_charge", Scalar::rho};
    Field psi_{"ecsim_psi", Scalar::rho};
    VecField displacement_{"ecsim_displacement", core::HybridQuantity::Vector::E};

    std::optional<core::WeightedDot> dot_;
    double nbrNodes_ = 0;
    Vector ones_, rhs_, psiVector_;
    Counters counters_;
};

} // namespace PHARE::solver

#endif
