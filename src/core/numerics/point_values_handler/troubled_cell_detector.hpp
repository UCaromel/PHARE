#ifndef PHARE_CORE_NUMERICS_TROUBLED_CELL_DETECTOR_HPP
#define PHARE_CORE_NUMERICS_TROUBLED_CELL_DETECTOR_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/numerics/differential_operators.hpp"
#include "core/utilities/box/box.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/point/point.hpp"
#include "core/utilities/types.hpp"

#include "initializer/data_provider.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHARE::core
{
enum class TroubledCellDetectorType { None, Jameson, DerivativeRatio };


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
    // cells covered by a finer level convert as troubled cells (no flux-averaging skip): their
    // content is the restricted fine solution, replaced again at the next synchronisation
    bool coveredCells = false;

    bool detects() const { return detector != TroubledCellDetectorType::None; }
    bool enabled() const { return detects() || coveredCells; }
    bool skipsFluxAveraging() const { return detects() && fluxAveragingSkip; }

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
                cppdict::get_value(limiter, "covered_cells", false)};
    }
};


/**
 * Values of the flag field: a troubled cell (detector) is 1, a cell that is only covered by a
 * finer level is coveredFlag. Both convert as averages; only a troubled cell skips the flux
 * averaging of its faces, and a face converts as an average when one of its cells is troubled or
 * both are flagged.
 */
inline constexpr double troubledFlag = 1.;
inline constexpr double coveredFlag  = 0.5;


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
        Point<std::uint32_t, dimension> oneLayer;
        for (std::size_t i = 0; i < dimension; ++i)
            oneLayer[i] = 1;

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
        bool const hasLower = index[dir] > 0;
        bool const hasUpper = index[dir] <= lastCell;
        auto const lower    = hasLower ? detail::shifted<dir>(troubled, index, -1) : 0.;
        auto const upper    = hasUpper ? troubled(index) : 0.;

        // a troubled cell limits its faces; a covered cell only the faces it shares with another
        // flagged cell, so that the faces of the uncovered cells next to it keep their conversion
        if (lower >= troubledFlag || upper >= troubledFlag)
            return true;
        if (hasLower && hasUpper)
            return lower > 0. && upper > 0.;
        return lower > 0. || upper > 0.;
    }
}


/**
 * @brief Whether the face `index` of direction `direction` touches a cell the detector flagged
 * (covered cells excluded): the faces that keep their point-value flux under the flux-averaging
 * skip.
 */
template<auto direction, typename GridLayout, typename Field>
bool faceIsDetected(GridLayout const& layout, Field const& troubled,
                    MeshIndex<GridLayout::dimension> const& index)
{
    constexpr auto dir = static_cast<std::size_t>(direction);

    if constexpr (dir >= GridLayout::dimension)
        return troubled(index) >= troubledFlag;
    else
    {
        auto const lastCell = layout.ghostEndIndex(QtyCentering::dual, direction);
        bool const lower
            = index[dir] > 0 && detail::shifted<dir>(troubled, index, -1) >= troubledFlag;
        bool const upper = index[dir] <= lastCell && troubled(index) >= troubledFlag;
        return lower || upper;
    }
}


/**
 * @brief Adds coveredFlag to the cells of the patch that a finer level covers.
 *
 * @param coveredBoxes the boxes of the next finer level, coarsened to this level's index space,
 * with their periodic images (AMR indexes)
 * @param scratch receives 1 / 0 (covered or not) on the ghost box
 * @param margin a patch cell is flagged only if every cell within `margin` of it (box
 * neighbourhood) is covered: margin > 0 leaves the covered cells next to the uncovered ones
 * converted. margin <= ghost width.
 */
template<typename GridLayout, typename Boxes, typename Field>
void markCoveredCells(GridLayout const& layout, Boxes const& coveredBoxes, Field& scratch,
                      Field& troubled, std::uint32_t const margin = 0)
{
    constexpr auto dimension = GridLayout::dimension;

    // the boxes that reach the ghost box of this patch
    auto const ghostBox = layout.localToAMR(layout.ghostBoxFor(scratch));
    std::vector<Box<int, dimension>> near;
    for (auto const& box : coveredBoxes)
    {
        bool overlaps = true;
        for (std::size_t d = 0; d < dimension; ++d)
            overlaps = overlaps && box.lower[d] <= ghostBox.upper[d]
                       && box.upper[d] >= ghostBox.lower[d];
        if (overlaps)
            near.push_back(box);
    }

    layout.evalOnGhostBox(scratch, [&](auto&... args) mutable {
        MeshIndex<dimension> const index{args...};
        auto const amr = layout.localToAMR(Point<int, dimension>{static_cast<int>(args)...});
        bool covered   = false;
        for (auto const& box : near)
            if (isIn(amr, box))
            {
                covered = true;
                break;
            }
        scratch(index) = covered ? 1. : 0.;
    });

    layout.evalOnBox(troubled, [&](auto&... args) mutable {
        MeshIndex<dimension> const index{args...};
        Point<int, dimension> const cell{static_cast<int>(args)...};
        bool deep = scratch(index) > 0.;
        if (deep && margin > 0)
        {
            auto const m = static_cast<int>(margin);
            if constexpr (dimension == 1)
            {
                for (int i = -m; i <= m && deep; ++i)
                    deep = scratch(cell[0] + i) > 0.;
            }
            else if constexpr (dimension == 2)
            {
                for (int i = -m; i <= m && deep; ++i)
                    for (int j = -m; j <= m && deep; ++j)
                        deep = scratch(cell[0] + i, cell[1] + j) > 0.;
            }
            else
            {
                for (int i = -m; i <= m && deep; ++i)
                    for (int j = -m; j <= m && deep; ++j)
                        for (int k = -m; k <= m && deep; ++k)
                            deep = scratch(cell[0] + i, cell[1] + j, cell[2] + k) > 0.;
            }
        }
        if (deep)
            troubled(index) = std::max(troubled(index), coveredFlag);
    });
}

} // namespace PHARE::core

#endif
