#ifndef PHARE_AMR_SOLVERS_TIME_INTEGRATOR_POINT_VALUE_APPROXIMATION_HPP
#define PHARE_AMR_SOLVERS_TIME_INTEGRATOR_POINT_VALUE_APPROXIMATION_HPP

#include "amr/solvers/solver_mhd_field_evolvers.hpp"
#include "core/numerics/point_values_handler/point_value_state.hpp"
#include "core/numerics/point_values_handler/troubled_cell_detector.hpp"
#include "core/numerics/reconstructions/fallback_study.hpp"

#include <cstdio>

#include "initializer/data_provider.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <tuple>

namespace PHARE::solver
{
template<typename MHDModel>
class SecondOrderPointValueApproximation
{
    using Dispatchers_t = Dispatchers<MHDModel>;

public:
    explicit SecondOrderPointValueApproximation(PHARE::initializer::PHAREDict const& /*dict*/) {}

    NO_DISCARD auto getCompileTimeResourcesViewList() { return std::tuple<>{}; }
    NO_DISCARD auto getCompileTimeResourcesViewList() const { return std::tuple<>{}; }

    void fillMessengerInfo(auto& /*info*/) const {}

    auto& averageStateToPointValues(MHDModel& model, auto& state, auto& /*bc*/,
                                    typename MHDModel::level_t& level, double const time,
                                    double const gamma, bool const computeCurrent)
    {
        typename Dispatchers_t::ToPrimitiveConverter_t{level, model}(state, gamma);
        TimeSetter{level, model, time}(state.rho, state.V, state.P);

        if (computeCurrent)
        {
            typename Dispatchers_t::Ampere_t{level, model}(state.B, state.J);
            TimeSetter{level, model, time}(state.B, state.J);
        }
        return state;
    }

    void pointValueFluxesToAverages(MHDModel&, auto&, auto&, typename MHDModel::level_t&,
                                    double) const
    {
    }
};


template<typename MHDModel>
class FourthOrderPointValueApproximation
{
    using Dispatchers_t = Dispatchers<MHDModel>;
    using VecField      = typename MHDModel::vecfield_type;

public:
    explicit FourthOrderPointValueApproximation(PHARE::initializer::PHAREDict const& dict)
        : limiter_{core::ConversionLimiterInfo::FROM(dict)}
    {
        // The point-value Etot of the Hydro form is known on the ghost box shrunk by
        // hydroEnergyShrink. The reconstruction is its only reader, and reads that far.
        auto const& options = MHDModel::gridlayout_type::options;
        auto const needed   = options.field_options.reconstruction_nghosts
                            + core::ConversionLimiterInfo::hydroEnergyShrink;
        if (limiter_.limitsHydroOnly() && options.field_ghost_width < needed)
            throw std::runtime_error(
                "conversion limiter on the hydrodynamic variables: this build has "
                + std::to_string(options.field_ghost_width) + " ghost layers, it needs "
                + std::to_string(needed));
    }

    NO_DISCARD auto getCompileTimeResourcesViewList()
    {
        return std::forward_as_tuple(pointValues_);
    }

    NO_DISCARD auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(pointValues_);
    }

    // the messenger fills the ghosts of the troubled cells only if they are published here
    void fillMessengerInfo(auto& info) const
    {
        if (limiter_.enabled())
            info.troubledCells = pointValues_.troubled.name();
    }

    // The ghosts of state are filled. With the limiter, each patch flags its own troubled cells
    // and gets the flags of its ghost cells from the patches that own them, so that two patches
    // convert a shared cell or face the same way.
    auto& averageStateToPointValues(MHDModel& model, auto& state, auto& bc,
                                    typename MHDModel::level_t& level, double const time,
                                    double const gamma, bool const computeCurrent)
    {
        typename Dispatchers_t::PointValue_t pointValue{level, model, limiter_};

        auto const& fk = core::FallbackKnobs::get();
        core::SsiProbe::time = time; // STUDY ONLY (exp/o4-ssi100)
        ++core::SsiProbe::stage;
        if (fk.report) // counts of the previous stage (face rungs) and of this one (ROM, cells)
        {
            using C = core::FallbackCounters;
            std::fprintf(stderr, "FBREPORT t=%.6e cells=%ld flagged=%ld rom=%ld cellpos=%ld r1=%ld r2=%ld r3=%ld ssifix=%ld\n", time,
                         C::cells.exchange(0), C::flagged.exchange(0),
                         C::romCells.exchange(0), C::cellPos.exchange(0), C::faceRung1.exchange(0),
                         C::faceRung2.exchange(0), C::faceRung3.exchange(0), C::ssiFix.exchange(0));
            if (fk.ssiMode > 0) // STUDY ONLY (exp/o4-ssi100)
                std::fprintf(stderr,
                             "SSIMODE t=%.6e faces=%ld lead=%ld,%ld,%ld,%ld,%ld conflict=%ld "
                             "msum=%ld,%ld,%ld,%ld,%ld\n",
                             time, C::modeFaces.exchange(0), C::lead[0].exchange(0),
                             C::lead[1].exchange(0), C::lead[2].exchange(0), C::lead[3].exchange(0),
                             C::lead[4].exchange(0), C::conflict.exchange(0), C::msum[0].exchange(0),
                             C::msum[1].exchange(0), C::msum[2].exchange(0), C::msum[3].exchange(0),
                             C::msum[4].exchange(0));
        }
        if ((fk.any || fk.cellPos || fk.nodetect) && !limiter_.enabled())
            throw std::runtime_error("PHARE_FB_*: needs a conversion_limiter (use PHARE_FB_NODETECT=1)");

        if (limiter_.enabled())
        {
            pointValue.detectTroubledCells(pointValues_, state, gamma);
            fallbackPrepare_(model, state, level); // STUDY ONLY
            bc.fillTroubledCellGhosts(pointValues_.troubled, level, time);
        }

        pointValue.toPointValues(pointValues_, state, time);

        if (fk.cellPos) // STUDY ONLY: a posteriori cell check, one more conversion
        {
            typename Dispatchers_t::ToPrimitiveConverter_t{level, model}
                .pointValuesOnShrinkedGhostBox(pointValues_, gamma,
                                               core::point_value_conversion_shrink);
            fallbackCellCheck_(model, level);
            pointValue.toPointValues(pointValues_, state, time);
        }

        if (fk.pos == 3 || fk.faceAvg > 0) // STUDY ONLY: average P from the hydrodynamic energy, not from averaged B
            fallbackAvgPressure_(model, state, level, gamma);

        if (computeCurrent)
        {
            typename Dispatchers_t::AmperePV_t{level, model}(state.B, pointValues_.B,
                                                             pointValues_.J);
            TimeSetter{level, model, time}(pointValues_.J);
        }

        typename Dispatchers_t::ToPrimitiveConverter_t{level, model}.pointValuesOnShrinkedGhostBox(
            pointValues_, gamma, core::point_value_conversion_shrink);

        // STUDY ONLY (exp/o4-ripples): troubled cells take P from the 2-point projection of B
        if (limiter_.enabled() && core::RippleKnobs::get().proj2)
        {
            using GridLayout = typename MHDModel::gridlayout_type;
            using Scalar     = typename GridLayout::Scalar;
            constexpr auto dim = GridLayout::dimension;
            auto& rm           = *model.resourcesManager;
            for (auto& patch : rm.enumerate(level, pointValues_))
            {
                auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
                auto& pv          = pointValues_;
                core::Point<std::uint32_t, dim> amount;
                for (std::size_t i = 0; i < dim; ++i)
                    amount[i] = core::point_value_conversion_shrink;
                layout.evalOnShrinkedGhostBox(pv.rho, amount, [&](auto&... args) mutable {
                    core::MeshIndex<dim> const index{args...};
                    if (!(pv.troubled(index) > 0.))
                        return;
                    auto const r  = pv.rho(index);
                    auto const bx = GridLayout::template project<Scalar::Bx, Scalar::rho, 2>(
                        pv.B(core::Component::X), index);
                    auto const by = GridLayout::template project<Scalar::By, Scalar::rho, 2>(
                        pv.B(core::Component::Y), index);
                    auto const bz = GridLayout::template project<Scalar::Bz, Scalar::rho, 2>(
                        pv.B(core::Component::Z), index);
                    pv.P(index) = core::eosEtotToP(
                        gamma, r, pv.rhoV(core::Component::X)(index) / r,
                        pv.rhoV(core::Component::Y)(index) / r,
                        pv.rhoV(core::Component::Z)(index) / r, bx, by, bz, pv.Etot(index));
                });
            }
        }
        TimeSetter{level, model, time}(pointValues_.V, pointValues_.P);
        drProbe_(model, level, time); // STUDY ONLY (exp/o4-amr-dr07), PHARE_DR_PROBE=1
        return pointValues_;
    }

    void pointValueFluxesToAverages(MHDModel& model, auto& fluxes, auto& E,
                                    typename MHDModel::level_t& level, double const time)
    {
        typename Dispatchers_t::PointValue_t{level, model, limiter_}.fluxesToAverages(pointValues_,
                                                                                      fluxes, E);
        TimeSetter{level, model, time}(E);
    }

private:
    // STUDY ONLY (exp/o4-amr-dr07): per level and stage, on the patch interiors: cells, troubled cells,
    // min point-value rho and P (the solver's own, limited conversion), and on level 0 the flags at
    // the cells where the unlimited AMR rotor first went bad (report_rotorfig part 2: AMR (57,57),
    // (53,59) and their mirrors (42,42), (46,40)) and the number of flags in the 5x5 box around each.
    void drProbe_(MHDModel& model, typename MHDModel::level_t& level, double const time)
    {
        static bool const on = [] {
            auto const* e = std::getenv("PHARE_DR_PROBE");
            return e && std::string{e} == "1";
        }();
        if (!on)
            return;
        using GridLayout   = typename MHDModel::gridlayout_type;
        constexpr auto dim = GridLayout::dimension;
        if constexpr (dim == 2)
        {
            static constexpr int watch[4][2] = {{57, 57}, {53, 59}, {42, 42}, {46, 40}};
            long cells = 0, flagged = 0;
            double minP = 1e300, minRho = 1e300;
            int wFlag[4] = {-1, -1, -1, -1}, wBox[4] = {-1, -1, -1, -1};
            int minPi = -1, minPj = -1;
            int const ln = level.getLevelNumber();
            auto& rm     = *model.resourcesManager;
            auto& pv     = pointValues_;
            for (auto& patch : rm.enumerate(level, pointValues_))
            {
                auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
                auto const lo0 = layout.physicalStartIndex(pv.rho, core::Direction::X);
                auto const lo1 = layout.physicalStartIndex(pv.rho, core::Direction::Y);
                auto const amr = layout.AMRBox();
                layout.evalOnBox(pv.rho, [&](auto&... args) mutable {
                    core::MeshIndex<dim> const idx{args...};
                    ++cells;
                    flagged += limiter_.enabled() && pv.troubled(idx) > 0.;
                    if (static_cast<double>(pv.P(idx)) < minP) // exp/o4-ssi100: where
                    {
                        minPi = static_cast<int>(idx[0]) - static_cast<int>(lo0) + amr.lower[0];
                        minPj = static_cast<int>(idx[1]) - static_cast<int>(lo1) + amr.lower[1];
                    }
                    minP   = std::min(minP, static_cast<double>(pv.P(idx)));
                    minRho = std::min(minRho, static_cast<double>(pv.rho(idx)));
                    if (ln != 0)
                        return;
                    int const a0 = static_cast<int>(idx[0]) - static_cast<int>(lo0) + amr.lower[0];
                    int const a1 = static_cast<int>(idx[1]) - static_cast<int>(lo1) + amr.lower[1];
                    for (int w = 0; w < 4; ++w)
                        if (a0 == watch[w][0] && a1 == watch[w][1])
                        {
                            wFlag[w] = limiter_.enabled() ? (pv.troubled(idx) > 0. ? 1 : 0) : 0;
                            int n    = 0;
                            for (int di = -2; di <= 2; ++di)
                                for (int dj = -2; dj <= 2; ++dj)
                                    n += limiter_.enabled()
                                         && pv.troubled(static_cast<std::uint32_t>(
                                                            static_cast<int>(idx[0]) + di),
                                                        static_cast<std::uint32_t>(
                                                            static_cast<int>(idx[1]) + dj))
                                                > 0.;
                            wBox[w] = n;
                        }
                });
            }
            std::fprintf(stderr,
                         "DRPROBE t=%.8e L=%d cells=%ld flagged=%ld minPpv=%.6e minRhopv=%.6e "
                         "w=%d,%d,%d,%d box=%d,%d,%d,%d minPat=%d,%d\n",
                         time, ln, cells, flagged, minP, minRho, wFlag[0], wFlag[1], wFlag[2],
                         wFlag[3], wBox[0], wBox[1], wBox[2], wBox[3], minPi, minPj);
        }
    }

    // STUDY ONLY (exp/o4-fallback): flags off (NODETECT), averages kept for the ladder,
    // reconstruction order map from the pressure of the averages (held in pointValues_.P now)
    void fallbackPrepare_(MHDModel& model, auto& state, typename MHDModel::level_t& level)
    {
        using GridLayout   = typename MHDModel::gridlayout_type;
        constexpr auto dim = GridLayout::dimension;
        auto const& fk     = core::FallbackKnobs::get();
        auto& rm           = *model.resourcesManager;
        auto& pv           = pointValues_;
        for (auto& patch : rm.enumerate(level, pointValues_, state))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            if (fk.nodetect)
                layout.evalOnGhostBox(pv.troubled,
                                      [&](auto&... args) mutable { pv.troubled(args...) = 0.; });
            if (fk.report)
            {
                long nf = 0, nc = 0;
                layout.evalOnBox(pv.troubled, [&](auto&... args) mutable {
                    nf += pv.troubled(args...) > 0.;
                    ++nc;
                });
                core::FallbackCounters::flagged += nf;
                core::FallbackCounters::cells += nc;
            }
            if (fk.pos >= 2 || fk.faceAvg > 0 || fk.ssiAvg)
            {
                pv.avgRho.copyData(state.rho);
                pv.avgP.copyData(pv.P);
                for (auto c : {core::Component::X, core::Component::Y, core::Component::Z})
                {
                    pv.avgV(c).copyData(pv.V(c));
                    pv.avgB(c).copyData(state.B(c));
                }
            }
            for (auto* f : {&pv.romX, &pv.romY, &pv.romZ, &pv.rungX, &pv.rungY, &pv.rungZ})
                layout.evalOnGhostBox(*f, [&](auto&... args) mutable {
                    (*f)(args...) = (f == &pv.rungX || f == &pv.rungY || f == &pv.rungZ) ? 0. : 1.;
                });
            if (fk.rom())
            {
                core::Point<std::uint32_t, dim> one;
                for (std::size_t i = 0; i < dim; ++i)
                    one[i] = 1;
                long n = 0;
                layout.evalOnShrinkedGhostBox(pv.P, one, [&](auto&... args) mutable {
                    core::MeshIndex<dim> const index{args...};
                    bool any = false;
                    core::for_N<dim>([&](auto d) {
                        constexpr auto dd = decltype(d)::value;
                        auto const s
                            = std::abs(core::detail::shifted<dd>(pv.P, index, +1)
                                       - core::detail::shifted<dd>(pv.P, index, -1))
                              / std::abs(pv.P(index));
                        auto& rom = dd == 0 ? pv.romX : (dd == 1 ? pv.romY : pv.romZ);
                        rom(index) = s > fk.romEta ? 0. : 1.;
                        any |= s > fk.romEta;
                    });
                    n += any;
                });
                core::FallbackCounters::romCells += n;
            }
        }
    }

    void fallbackAvgPressure_(MHDModel& model, auto& state, typename MHDModel::level_t& level,
                              double const gamma)
    {
        using GridLayout   = typename MHDModel::gridlayout_type;
        constexpr auto dim = GridLayout::dimension;
        if (!limiter_.limitsHydroOnly())
            throw std::runtime_error("PHARE_FB_POS=3: needs the hydro form (variables=hydro)");
        auto& rm = *model.resourcesManager;
        auto& pv = pointValues_;
        for (auto& patch : rm.enumerate(level, pointValues_, state))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core::Point<std::uint32_t, dim> two;
            for (std::size_t i = 0; i < dim; ++i)
                two[i] = 2;
            layout.evalOnShrinkedGhostBox(pv.avgP, two, [&](auto&... args) mutable {
                core::MeshIndex<dim> const index{args...};
                auto const r  = state.rho(index);
                auto const mx = state.rhoV(core::Component::X)(index);
                auto const my = state.rhoV(core::Component::Y)(index);
                auto const mz = state.rhoV(core::Component::Z)(index);
                pv.avgP(index)
                    = (gamma - 1.) * (pv.hydroEnergy(index) - 0.5 * (mx * mx + my * my + mz * mz) / r);
            });
        }
    }

    // a cell whose point-value rho or P is not positive is converted as troubled
    void fallbackCellCheck_(MHDModel& model, typename MHDModel::level_t& level)
    {
        using GridLayout   = typename MHDModel::gridlayout_type;
        constexpr auto dim = GridLayout::dimension;
        auto& rm           = *model.resourcesManager;
        auto& pv           = pointValues_;
        std::uint32_t const shrink = limiter_.limitsHydroOnly()
                                         ? core::ConversionLimiterInfo::hydroEnergyShrink
                                         : core::point_value_conversion_shrink;
        for (auto& patch : rm.enumerate(level, pointValues_))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core::Point<std::uint32_t, dim> amount;
            for (std::size_t i = 0; i < dim; ++i)
                amount[i] = shrink;
            long n = 0;
            layout.evalOnShrinkedGhostBox(pv.rho, amount, [&](auto&... args) mutable {
                core::MeshIndex<dim> const index{args...};
                if (!(pv.rho(index) > 0.) || !(pv.P(index) > 0.))
                {
                    n += pv.troubled(index) > 0. ? 0 : 1;
                    pv.troubled(index) = 1.;
                }
            });
            core::FallbackCounters::cellPos += n;
        }
    }

    core::PointValueState<VecField> pointValues_{};
    core::ConversionLimiterInfo limiter_;
};

} // namespace PHARE::solver

#endif
