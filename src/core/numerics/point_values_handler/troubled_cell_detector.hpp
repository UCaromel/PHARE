#ifndef PHARE_CORE_NUMERICS_TROUBLED_CELL_DETECTOR_HPP
#define PHARE_CORE_NUMERICS_TROUBLED_CELL_DETECTOR_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/numerics/differential_operators.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/point/point.hpp"
#include "core/utilities/types.hpp"

#include "initializer/data_provider.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace PHARE::core
{
enum class TroubledCellDetectorType { None, Jameson, DerivativeRatio };

// STUDY ONLY (exp/o4-ripples): environment knobs, read once.
//  PHARE_RIP_FLAG_ALL=1   every cell is troubled
//  PHARE_RIP_NOCONV=1     the flags do not limit the forward conversion (flux skip / E mask only)
//  PHARE_RIP_SKIP_ALL=1   transverse flux averaging skipped on every face
//  PHARE_RIP_E_NOAVG=1    EMF edge averaging skipped on every edge
//  PHARE_RIP_E_MASK=1     EMF edge averaging skipped on the edges that touch a troubled cell (2D)
//  PHARE_RIP_DILATE=n     n more layers of growth around the sensed cells (2D, diamond)
//  PHARE_RIP_BLEND=lo     weight theta = clamp((sensor - lo) / (threshold - lo), 0, 1) in place of the
//                         binary flag: conversion and flux corrections scaled by (1 - theta)
struct RippleKnobs
{
    bool flagAll = false, noConv = false, skipAll = false, eNoAvg = false, eMask = false;
    bool avgRecAll = false; // PHARE_RIP_AVGREC_ALL=1: average coefficients in every WENOZ call
    bool avgRec  = false; // =2: a side switches when ANY cell of its 5-cell stencil is troubled
    bool avgRecStencil = false;
    bool avgRecNoP = false; // PHARE_RIP_AVGREC_NOP=1: the average-coefficient switch leaves P on point-value coefficients
    bool proj2 = false; // PHARE_RIP_PROJ2=1: 2-point face->centre B projection in troubled cells (P and transverse B states)
    bool minmodFallback = false; // PHARE_RIP_MINMOD=1: gPLUTO-like minmod states on the flagged cell's own sides (=2: any flag in the stencil) // PHARE_RIP_AVGREC=1: cell-average WENO coefficients in troubled cells
    int dilate   = 0;
    bool blend   = false;
    double blendLo = 0.;

    static RippleKnobs const& get()
    {
        static RippleKnobs const knobs = [] {
            auto const on = [](char const* name) {
                auto const* v = std::getenv(name);
                return v != nullptr && std::string{v} == "1";
            };
            auto const on2 = [](char const* name) {
                auto const* v = std::getenv(name);
                return v != nullptr && std::string{v} == "2";
            };
            RippleKnobs k;
            k.flagAll = on("PHARE_RIP_FLAG_ALL");
            k.noConv  = on("PHARE_RIP_NOCONV");
            k.skipAll = on("PHARE_RIP_SKIP_ALL");
            k.eNoAvg  = on("PHARE_RIP_E_NOAVG");
            k.eMask   = on("PHARE_RIP_E_MASK");
            k.avgRec  = on("PHARE_RIP_AVGREC") || on2("PHARE_RIP_AVGREC");
            k.avgRecStencil = on2("PHARE_RIP_AVGREC") || on2("PHARE_RIP_MINMOD");
            k.minmodFallback = on("PHARE_RIP_MINMOD") || on2("PHARE_RIP_MINMOD");
            k.proj2 = on("PHARE_RIP_PROJ2");
            k.avgRecNoP = on("PHARE_RIP_AVGREC_NOP");
            if (k.minmodFallback) k.avgRec = true;
            k.avgRecAll = on("PHARE_RIP_AVGREC_ALL");
            if (auto const* v = std::getenv("PHARE_RIP_DILATE"))
                k.dilate = std::atoi(v);
            if (auto const* v = std::getenv("PHARE_RIP_BLEND"))
            {
                k.blend   = true;
                k.blendLo = std::atof(v);
            }
            return k;
        }();
        return knobs;
    }
};

/**
 * @brief What a troubled cell limits.
 *
 *  - All: the conversion of rho, rhoV, Etot, and of B on the faces of the cell.
 *  - Hydro: rho, rhoV and the hydrodynamic energy e_h = Etot - magnetic energy, which is what is
 *    converted in place of Etot, in every cell. B is never limited, so the pressure is never
 *    taken from an averaged B next to one that is not. e_h is built from the point values of B
 *    and converted in turn: the point-value Etot is known two cells less far into the ghosts,
 *    which still covers the reconstruction stencil.
 */
enum class LimitedVariables { All, Hydro };


/**
 * @brief Limiter of the fourth-order conversion between cell averages and point values.
 *
 * In a troubled cell the point value is the cell average: the Laplacian correction of the
 * conversion overshoots across a discontinuity and can make the point-value pressure negative.
 * With fluxAveragingSkip, the faces of a troubled cell also keep their point-value flux as face
 * average (Berta et al. 2024, arXiv:2310.11831, section 3.4).
 */
struct ConversionLimiterInfo
{
    TroubledCellDetectorType detector = TroubledCellDetectorType::None;
    double threshold                  = 0.;
    bool fluxAveragingSkip            = true;
    LimitedVariables variables        = LimitedVariables::All;

    // the Hydro form knows the point-value Etot on the ghost box shrunk by this many layers
    static constexpr std::uint32_t hydroEnergyShrink = 3;

    bool limitsHydroOnly() const { return enabled() && variables == LimitedVariables::Hydro; }
    bool enabled() const { return detector != TroubledCellDetectorType::None; }
    bool skipsFluxAveraging() const { return enabled() && fluxAveragingSkip; }

    // default thresholds: Jameson's is the one of the pressure switch it comes from; the
    // derivative ratio has no published value, 0.3 flags as many cells as Jameson on Orszag-Tang
    static double defaultThreshold(TroubledCellDetectorType const detector)
    {
        return detector == TroubledCellDetectorType::DerivativeRatio ? 0.3 : 0.05;
    }

    static TroubledCellDetectorType detectorFromName(std::string const& name)
    {
        if (name == "none")
            return TroubledCellDetectorType::None;
        if (name == "jameson")
            return TroubledCellDetectorType::Jameson;
        if (name == "derivative_ratio")
            return TroubledCellDetectorType::DerivativeRatio;
        throw std::runtime_error("ConversionLimiterInfo: unknown troubled-cell detector " + name);
    }

    static LimitedVariables variablesFromName(std::string const& name)
    {
        if (name == "all")
            return LimitedVariables::All;
        if (name == "hydro")
            return LimitedVariables::Hydro;
        throw std::runtime_error("ConversionLimiterInfo: unknown limited variables " + name);
    }

    // dict is the solver's algo dict; without a "conversion_limiter" entry nothing is limited
    static ConversionLimiterInfo FROM(initializer::PHAREDict const& dict)
    {
        if (!dict.contains("conversion_limiter"))
            return {};

        auto const& limiter = dict["conversion_limiter"];
        auto const detector
            = detectorFromName(cppdict::get_value(limiter, "detector", std::string{"none"}));
        return {detector, cppdict::get_value(limiter, "threshold", defaultThreshold(detector)),
                cppdict::get_value(limiter, "flux_averaging_skip", true),
                variablesFromName(cppdict::get_value(limiter, "variables", std::string{"all"}))};
    }
};


/**
 * @brief Second difference of u over three cells, relative to their sum (the pressure switch of
 * Jameson, Schmidt & Turkel 1981). O(h²) where u is smooth and does not vanish, O(1) on a jump.
 */
inline double jamesonSensor(double const uPrev, double const u, double const uNext)
{
    constexpr double eps = 1.e-12;
    return std::abs(uNext - 2. * u + uPrev)
           / (std::abs(uNext) + 2. * std::abs(u) + std::abs(uPrev) + eps);
}


/**
 * @brief Derivative ratio of Berta et al. (2024), eqs 36-37, on the five cells u[0..4] centred on
 * u[2]: the third (resp. fourth) undivided difference against the first (resp. second) and a
 * reference magnitude, whichever is larger.
 */
inline double derivativeRatioSensor(std::array<double, 5> const& u, double const reference)
{
    constexpr double eps = 1.e-12;

    auto const d1  = 0.5 * (u[3] - u[1]);
    auto const d2  = u[3] - 2. * u[2] + u[1];
    auto const d3  = 0.5 * (u[4] - 2. * u[3] + 2. * u[1] - u[0]);
    auto const d4  = u[4] - 4. * u[3] + 6. * u[2] - 4. * u[1] + u[0];
    auto const ref = std::abs(reference);

    auto const odd  = std::abs(d3) / (ref + std::abs(d1) + std::abs(d3) + eps);
    auto const even = std::abs(d4) / (ref + std::abs(d2) + std::abs(d4) + eps);
    return std::max(odd, even);
}


/**
 * @brief Flags the troubled cells of a patch from the primitives of its cell averages.
 *
 * A cell is troubled when its sensor exceeds the threshold, or when one of its face neighbours
 * is. Only the cells of the patch are flagged: their sensors read the averages up to
 * sensorReach + 1 ghost cells away, and the flags of the ghost cells come from the patches that
 * own them (MHDMessenger::fillTroubledCellGhosts).
 *
 *  - Jameson: rho and P, largest ratio over the directions. The magnetic pressure is left out on
 *    purpose: it vanishes in smooth flows, where a relative second difference is not small.
 *  - DerivativeRatio: rho, P and V, norm of the ratios over the directions. V is compared to the
 *    isothermal sound speed. B is left out for the same reason as above.
 */
template<typename GridLayout>
class TroubledCellDetector
{
    constexpr static auto dimension = GridLayout::dimension;

public:
    TroubledCellDetector(GridLayout const& layout, ConversionLimiterInfo const& info)
        : layout_{layout}
        , info_{info}
    {
    }

    // cells a sensor reads on each side of the cell it tests
    static constexpr std::uint32_t sensorReach(TroubledCellDetectorType const detector)
    {
        return detector == TroubledCellDetectorType::DerivativeRatio ? 2 : 1;
    }

    /**
     * @param rho, V, P primitives of the cell averages
     * @param sensed scratch: 1 where the sensor exceeds the threshold, on the patch cells and one
     * ghost layer
     * @param troubled 1 in the troubled cells of the patch, 0 in the others; ghosts untouched
     */
    template<typename Field, typename VecField>
    void operator()(Field const& rho, VecField const& V, Field const& P, Field& sensed,
                    Field& troubled) const
    {
        switch (info_.detector)
        {
            case TroubledCellDetectorType::Jameson:
                sense_(sensed, [&](auto const& index) { return jameson_(rho, P, index); });
                break;
            case TroubledCellDetectorType::DerivativeRatio:
                sense_(sensed,
                       [&](auto const& index) { return derivativeRatio_(rho, V, P, index); });
                break;
            case TroubledCellDetectorType::None:
                throw std::logic_error("TroubledCellDetector: no detector selected");
        }

        auto const& knobs = RippleKnobs::get();
        if (knobs.flagAll)
        {
            layout_.evalOnBox(troubled, [&](auto&... args) mutable { troubled(args...) = 1.; });
            return;
        }
        if (knobs.dilate > 0)
        {
            if constexpr (dimension == 2)
            {
                int const r = 1 + knobs.dilate;
                layout_.evalOnBox(troubled, [&](auto&... args) mutable {
                    MeshIndex<dimension> const index{args...};
                    double flag = 0.;
                    for (int di = -r; di <= r; ++di)
                        for (int dj = -(r - std::abs(di)); dj <= r - std::abs(di); ++dj)
                            flag = std::max(
                                flag, static_cast<double>(sensed(
                                          static_cast<std::uint32_t>(static_cast<int>(index[0]) + di),
                                          static_cast<std::uint32_t>(static_cast<int>(index[1])
                                                                     + dj))));
                    troubled(index) = flag;
                });
                return;
            }
            else
                throw std::runtime_error("PHARE_RIP_DILATE: 2D only");
        }

        layout_.evalOnBox(troubled, [&](auto&... args) mutable {
            MeshIndex<dimension> const index{args...};
            auto flag = sensed(index);
            for_N<dimension>([&](auto d) {
                constexpr auto dir = decltype(d)::value;
                flag               = std::max({flag, detail::shifted<dir>(sensed, index, -1),
                                               detail::shifted<dir>(sensed, index, +1)});
            });
            troubled(index) = flag;
        });
    }

private:
    void sense_(auto& sensed, auto const& sensor) const
    {
        auto const& knobs = RippleKnobs::get();
        Point<std::uint32_t, dimension> oneLayer;
        for (std::size_t i = 0; i < dimension; ++i)
            oneLayer[i] = static_cast<std::uint32_t>(1 + knobs.dilate);

        if (knobs.blend)
            layout_.evalOnBiggerBox(sensed, oneLayer, [&](auto&... args) mutable {
                MeshIndex<dimension> const index{args...};
                sensed(index) = std::clamp((sensor(index) - knobs.blendLo)
                                               / (info_.threshold - knobs.blendLo),
                                           0., 1.);
            });
        else
            layout_.evalOnBiggerBox(sensed, oneLayer, [&](auto&... args) mutable {
                MeshIndex<dimension> const index{args...};
                sensed(index) = sensor(index) > info_.threshold ? 1. : 0.;
            });
    }

    static double jameson_(auto const& rho, auto const& P, MeshIndex<dimension> const& index)
    {
        double eta = 0.;
        for_N<dimension>([&](auto d) {
            constexpr auto dir = decltype(d)::value;
            auto const along   = [&](auto const& u) {
                return jamesonSensor(detail::shifted<dir>(u, index, -1), u(index),
                                       detail::shifted<dir>(u, index, +1));
            };
            eta = std::max({eta, along(rho), along(P)});
        });
        return eta;
    }

    static double derivativeRatio_(auto const& rho, auto const& V, auto const& P,
                                   MeshIndex<dimension> const& index)
    {
        auto const norm = [&](auto const& u, double const reference) {
            double sum = 0.;
            for_N<dimension>([&](auto d) {
                constexpr auto dir = decltype(d)::value;
                auto const ratio   = derivativeRatioSensor(
                    {detail::shifted<dir>(u, index, -2), detail::shifted<dir>(u, index, -1),
                       u(index), detail::shifted<dir>(u, index, +1),
                       detail::shifted<dir>(u, index, +2)},
                    reference);
                sum += ratio * ratio;
            });
            return std::sqrt(sum);
        };

        auto const soundSpeed = std::sqrt(std::abs(P(index) / rho(index)));
        return std::max({norm(rho, rho(index)), norm(P, P(index)),
                         norm(V(Component::X), soundSpeed), norm(V(Component::Y), soundSpeed),
                         norm(V(Component::Z), soundSpeed)});
    }

    GridLayout layout_;
    ConversionLimiterInfo info_;
};


/**
 * @brief Whether the face `index` of direction `direction` touches a troubled cell.
 *
 * The outermost faces of the ghost box have one cell only. In a direction the mesh does not have,
 * the quantity sits at the cell centre and the cell is its own.
 */
template<auto direction, typename GridLayout, typename Field>
bool faceIsTroubled(GridLayout const& layout, Field const& troubled,
                    MeshIndex<GridLayout::dimension> const& index)
{
    constexpr auto dir = static_cast<std::size_t>(direction);

    if constexpr (dir >= GridLayout::dimension)
        return troubled(index) > 0.;
    else
    {
        auto const lastCell = layout.ghostEndIndex(QtyCentering::dual, direction);
        bool const lower    = index[dir] > 0 && detail::shifted<dir>(troubled, index, -1) > 0.;
        bool const upper    = index[dir] <= lastCell && troubled(index) > 0.;
        return lower || upper;
    }
}


// STUDY ONLY: largest troubled weight of the cells the face touches (1 = fully limited)
template<auto direction, typename GridLayout, typename Field>
double faceTroubleWeight(GridLayout const& layout, Field const& troubled,
                         MeshIndex<GridLayout::dimension> const& index)
{
    constexpr auto dir = static_cast<std::size_t>(direction);

    if constexpr (dir >= GridLayout::dimension)
        return troubled(index);
    else
    {
        auto const lastCell = layout.ghostEndIndex(QtyCentering::dual, direction);
        double w            = 0.;
        if (index[dir] > 0)
            w = std::max(w, static_cast<double>(detail::shifted<dir>(troubled, index, -1)));
        if (index[dir] <= lastCell)
            w = std::max(w, static_cast<double>(troubled(index)));
        return w;
    }
}

// STUDY ONLY, 2D: largest troubled weight of the two cells an in-plane edge touches. An edge
// along X sits between the cells (i, j-1) and (i, j), one along Y between (i-1, j) and (i, j).
template<auto direction, typename GridLayout, typename Field>
double edgeTroubleWeight(GridLayout const& /*layout*/, Field const& troubled,
                         MeshIndex<GridLayout::dimension> const& index)
{
    if constexpr (GridLayout::dimension == 2)
    {
        constexpr std::size_t other = (direction == Direction::X) ? 1 : 0;
        return std::max(static_cast<double>(detail::shifted<other>(troubled, index, -1)),
                        static_cast<double>(troubled(index)));
    }
    else
        throw std::runtime_error("edgeTroubleWeight: 2D only");
}

} // namespace PHARE::core

#endif
