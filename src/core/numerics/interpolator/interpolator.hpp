#ifndef PHARE_CORE_NUMERICS_INTERPOLATOR_INTERPOLATOR_HPP
#define PHARE_CORE_NUMERICS_INTERPOLATOR_INTERPOLATOR_HPP


#include "core/def.hpp"
#include "core/logger.hpp"
#include "core/utilities/meta/type_meta.hpp"
#include "core/utilities/point/point.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/models/quantities/hybrid_quantities.hpp"
#include "core/numerics/pusher/particle_lanes.hpp"
#include "core/numerics/pusher/hyb_xsimd.hpp"

#include <array>
#include <cassert>
#include <tuple>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <type_traits>


namespace PHARE::core
{


//! return the size of the index and weights arrays for
//! interpolation at a given order
// Number of points where the interpolator of order interpOrder
// will deposit mass/momentum. This is hence the size of the
// index and weight arrays for interpolation at a given order
constexpr int nbrPointsSupport(int interpOrder)
{
    return interpOrder + 1;
}



/** \brief weights of a particle on the dual nodes, along one direction, from its weights on the
 * primal nodes: the mean of the two primal neighbours.
 *
 * Primal and dual have the same ghost width, so dual node j sits between primal nodes j and j+1:
 * the averaged stencil has one more node than the primal one and starts one node left of it.
 * The one definition of this average for the gathers, on doubles or on batches of doubles (the
 * push kernels of boris.hpp).
 */
template<typename PrimalWeights, typename AveragedWeights>
PHARE_ALWAYS_INLINE void averagePrimalWeightsToDual(PrimalWeights const& primal,
                                                    AveragedWeights& averaged)
{
    using Value                = std::remove_cvref_t<decltype(averaged[0])>;
    constexpr auto nbrAveraged = sizeof(AveragedWeights) / sizeof(Value);
    static_assert(sizeof(PrimalWeights) == (nbrAveraged - 1) * sizeof(Value));

    Value const half(.5);
    averaged[0] = half * primal[0];
    for (std::size_t node = 1; node < nbrAveraged - 1; ++node)
        averaged[node] = half * (primal[node - 1] + primal[node]);
    averaged[nbrAveraged - 1] = half * primal[nbrAveraged - 2];
}



/** \brief the class Weight aims at computing the weight coefficient for
 *  interpolation at a specific order
 *
 *  This class assumes the interpolation order is known at compile-time
 *  thus there are three specialization for orders 1, 2 and 3.
 *
 *  the class has only one method called computeWeight that takes two arguments:
 *
 *  \param[in] relativePos is the particle position relative to the first node of the stencil,
 *  normalized by the grid spacing
 *  \param[out] weights contains the nbrPointsSupport weights calculated
 *
 *  these parameters are given for a specific direction (x, y or z)
 */
template<std::size_t interpOrder>
class Weighter
{
};



/** \brief Specialization of Weight for first order interpolation
 */
template<>
class Weighter<1>
{
public:
    PHARE_ALWAYS_INLINE void computeWeight(double const relativePos,
                                           std::array<double, nbrPointsSupport(1)>& weights)
    {
        weights[1] = relativePos;
        weights[0] = 1. - weights[1];
    }

    static constexpr int interp_order = 1;
};


/** \brief specialization of Weighter for second order interpolation
 */
template<>
class Weighter<2>
{
public:
    PHARE_ALWAYS_INLINE void computeWeight(double const relativePos,
                                           std::array<double, nbrPointsSupport(2)>& weights)
    {
        auto const delta = 1. - relativePos;
        double coef1, coef2, coef3;
        coef1 = 0.5 + delta;
        coef2 = delta;
        coef3 = 0.5 - delta;

        weights[0] = 0.5 * coef1 * coef1;
        weights[1] = 0.75 - coef2 * coef2;
        weights[2] = 0.5 * coef3 * coef3;
    }

    static constexpr int interp_order = 2;
};



/** \brief specialization of Weighter for third order interpolation
 */
template<>
class Weighter<3>
{
public:
    PHARE_ALWAYS_INLINE void computeWeight(double const relativePos,
                                           std::array<double, nbrPointsSupport(3)>& weights)
    {
        constexpr double _4_over_3 = 4. / 3.;
        constexpr double _2_over_3 = 2. / 3.;

        auto const index = -relativePos;
        double coef1     = 1. + 0.5 * index;
        double coef2     = index + 1;
        double coef3     = index + 2;
        double coef4     = 1. - 0.5 * (index + 3);

        double coef2_sq  = coef2 * coef2;
        double coef2_cub = coef2_sq * coef2;
        double coef3_sq  = coef3 * coef3;
        double coef3_cub = coef3_sq * coef3;

        weights[0] = _4_over_3 * coef1 * coef1 * coef1;
        weights[1] = _2_over_3 - coef2_sq - 0.5 * coef2_cub;
        weights[2] = _2_over_3 - coef3_sq + 0.5 * coef3_cub;
        weights[3] = _4_over_3 * coef4 * coef4 * coef4;
    }

    static constexpr int interp_order = 3;
};




//! Interpol performs the interpolation of a field using precomputed weights at
//! indices starting at startIndex. The class is templated by the Dimensionality
template<std::size_t dim>
class MeshToParticle
{
};


template<std::size_t dimdex, typename GridLayout, auto quantity, typename IndexWeights>
NO_DISCARD auto static start_index_and_weights_for_qty(IndexWeights const& indexWeights)
{
    auto constexpr centerings                              = GridLayout::centering(quantity);
    auto const& [d_starts, d_weights, p_starts, p_weights] = indexWeights;

    if constexpr (centerings[dimdex] == QtyCentering::primal)
        return std::forward_as_tuple(p_starts[dimdex], p_weights[dimdex]);
    else
        return std::forward_as_tuple(d_starts[dimdex], d_weights[dimdex]);
}

/** \brief specialization of Interpol for 1D interpolation
 */
template<>
class MeshToParticle<1>
{
public:
    /** Performs the 1D interpolation
     * \param[in] field is the field from which values are interpolated
     * \param[in] fieldCentering is the centering (dual or primal) of the field
     * \param[in] startIndex is the first of the nbrPointsSupport indices where to interpolate
     * the field \param[in] weights are the nbrPointsSupport weights used for the interpolation
     */
    template<typename GridLayout, auto quantity, typename Field, typename IndexWeights>
    NO_DISCARD PHARE_ALWAYS_INLINE auto operator()(Field const& field,
                                                   IndexWeights const& indexWeights)
    {
        auto const& [xStartIndex, xWeights]
            = start_index_and_weights_for_qty<0, GridLayout, quantity>(indexWeights);

        auto const& order_size = xWeights.size();
        auto fieldAtParticle   = 0.;

        for (auto ik = 0u; ik < order_size; ++ik)
        {
            fieldAtParticle += field(xStartIndex + ik) * xWeights[ik];
        }
        return fieldAtParticle;
    }
};


/**\brief Specialization of Interpol for 2D interpolation
 */
template<>
class MeshToParticle<2>
{
public:
    /** Performs the 2D interpolation
     * \param[in] field is the field from which values are interpolated
     * \param[in] fieldCentering is the centering (dual or primal) of the field in each
     * direction \param[in] startIndex is the first of the nbrPointsSupport indices where to
     * interpolate the field in both directions \param[in] weights are the nbrPointsSupport
     * weights used for the interpolation in both directions
     */
    template<typename GridLayout, auto quantity, typename Field, typename IndexWeights>
    NO_DISCARD PHARE_ALWAYS_INLINE auto operator()(Field const& field,
                                                   IndexWeights const& indexWeights)
    {
        auto const& [xStartIndex, xWeights]
            = start_index_and_weights_for_qty<0, GridLayout, quantity>(indexWeights);
        auto const& [yStartIndex, yWeights]
            = start_index_and_weights_for_qty<1, GridLayout, quantity>(indexWeights);

        // one field index for the stencil's lower corner, the rest via the C ordered stride
        std::size_t const xStride = field.shape()[1];
        auto const* corner        = &field(xStartIndex, yStartIndex);

        double fieldAtParticle = 0.;

        for (auto ix = 0u; ix < xWeights.size(); ++ix)
        {
            auto const* yLine = corner + ix * xStride;
            double Yinterp    = 0.;
            for (auto iy = 0u; iy < yWeights.size(); ++iy)
            {
                Yinterp += yLine[iy] * yWeights[iy];
            }
            fieldAtParticle += Yinterp * xWeights[ix];
        }

        return fieldAtParticle;
    }
};



/** \brief Specialization of Interpol for 3D interpolation
 */
template<>
class MeshToParticle<3>
{
public:
    /** Performs the 3D interpolation
     * \param[in] field is the field from which values are interpolated
     * \param[in] fieldCentering is the centering (dual or primal) of the field in each
     * direction \param[in] startIndex is the first of the nbrPointsSupport indices where to
     * interpolate the field in the 3 directions \param[in] weights are the nbrPointsSupport
     * weights used for the interpolation in the 3 directions
     */
    template<typename GridLayout, auto quantity, typename Field, typename IndexWeights>
    NO_DISCARD PHARE_ALWAYS_INLINE auto operator()(Field const& field,
                                                   IndexWeights const& indexWeights)
    {
        auto const& [xStartIndex, xWeights]
            = start_index_and_weights_for_qty<0, GridLayout, quantity>(indexWeights);
        auto const& [yStartIndex, yWeights]
            = start_index_and_weights_for_qty<1, GridLayout, quantity>(indexWeights);
        auto const& [zStartIndex, zWeights]
            = start_index_and_weights_for_qty<2, GridLayout, quantity>(indexWeights);

        // one field index for the stencil's lower corner, the rest via the C ordered strides
        auto const& shape         = field.shape();
        std::size_t const yStride = shape[2];
        std::size_t const xStride = shape[1] * yStride;
        auto const* corner        = &field(xStartIndex, yStartIndex, zStartIndex);

        double fieldAtParticle = 0.;
        for (auto ix = 0u; ix < xWeights.size(); ++ix)
        {
            double Yinterp = 0.;
            for (auto iy = 0u; iy < yWeights.size(); ++iy)
            {
                auto const* zLine = corner + ix * xStride + iy * yStride;
                double Zinterp    = 0.;
                for (auto iz = 0u; iz < zWeights.size(); ++iz)
                {
                    Zinterp += zLine[iz] * zWeights[iz];
                }
                Yinterp += Zinterp * yWeights[iy];
            }
            fieldAtParticle += Yinterp * xWeights[ix];
        }
        return fieldAtParticle;
    }
};




//! ParticleToMesh projects a particle density and flux to given grids
//! the per field operator() deposits func(particle) on one field, the fused one deposits
//! density and flux together: they are all primal, so share the stencil offset and weights
//! the fused deposit takes __restrict pointers, without which the compiler must assume a
//! field store may change the weights/particle, and reload them after every one
template<std::size_t dim>
class ParticleToMesh
{
};



/** \brief specialization of ParticleToMesh for 1D interpolation */
template<>
class ParticleToMesh<1>
{
public:
    template<typename Field, typename Particle, typename Func, typename Indexes, typename Weights>
    PHARE_ALWAYS_INLINE void operator()(Field& field, Particle const& particle, Func&& func,
                                        Indexes const& startIndex, Weights const& weights,
                                        double coef = 1.)
    {
        auto const& [xStartIndex] = startIndex;
        auto const& [xWeights]    = weights;
        auto const& order_size    = xWeights.size();

        auto const deposit = func(particle) * particle.weight * coef;

        for (auto ik = 0u; ik < order_size; ++ik)
        {
            field(xStartIndex + ik) += deposit * xWeights[ik];
        }
    }

    template<typename Density, typename Flux, typename Particle, typename Indexes, typename Weights>
    PHARE_ALWAYS_INLINE void operator()(Density& density, Flux& xFlux, Flux& yFlux, Flux& zFlux,
                                        Particle const& particle, Indexes const& startIndex,
                                        Weights const& weights, double coef = 1.)
    {
        auto const& [xStartIndex] = startIndex;

        assert(density.shape() == xFlux.shape() and density.shape() == yFlux.shape()
               and density.shape() == zFlux.shape());

        auto const offset = xStartIndex;
        deposit_(density.data() + offset, xFlux.data() + offset, yFlux.data() + offset,
                 zFlux.data() + offset, weights, particle.weight * coef, particle.v);
    }

    //! the fused deposit on the raw storage of the four moments (Interpolator::depositTargets)
    template<typename Targets, typename Indexes, typename Weights, typename V>
    PHARE_ALWAYS_INLINE static void deposit(Targets const& t, Indexes const& startIndex,
                                            Weights const& weights, double const deposit,
                                            V const& v)
    {
        auto const offset = static_cast<std::size_t>(startIndex[0]);
        deposit_(t.density + offset, t.xFlux + offset, t.yFlux + offset, t.zFlux + offset, weights,
                 deposit, v);
    }

private:
    template<typename T, typename Weights, typename V>
    PHARE_ALWAYS_INLINE static void deposit_(T* __restrict rho, T* __restrict fx, T* __restrict fy,
                                             T* __restrict fz, Weights const& weights,
                                             double const deposit, V const& v)
    {
        auto const& [xWeights]   = weights;
        auto const& order_size   = xWeights.size();
        auto const& [vx, vy, vz] = v;

        for (auto ik = 0u; ik < order_size; ++ik)
        {
            auto const w = deposit * xWeights[ik];
            rho[ik] += w;
            fx[ik] += w * vx;
            fy[ik] += w * vy;
            fz[ik] += w * vz;
        }
    }
};




/** \brief specialization of ParticleToMesh for 2D interpolation */
template<>
class ParticleToMesh<2>
{
public:
    template<typename Field, typename Particle, typename Func, typename Indexes, typename Weights>
    PHARE_ALWAYS_INLINE void operator()(Field& field, Particle const& particle, Func&& func,
                                        Indexes const& startIndex, Weights const& weights,
                                        double coef = 1.)
    {
        auto const& [xStartIndex, yStartIndex] = startIndex;
        auto const& [xWeights, yWeights]       = weights;
        auto const& order_size                 = xWeights.size();

        auto const deposit = func(particle) * particle.weight * coef;

        for (auto ix = 0u; ix < order_size; ++ix)
        {
            for (auto iy = 0u; iy < order_size; ++iy)
            {
                auto x = xStartIndex + ix;
                auto y = yStartIndex + iy;

                field(x, y) += deposit * xWeights[ix] * yWeights[iy];
            }
        }
    }

    template<typename Density, typename Flux, typename Particle, typename Indexes, typename Weights>
    PHARE_ALWAYS_INLINE void operator()(Density& density, Flux& xFlux, Flux& yFlux, Flux& zFlux,
                                        Particle const& particle, Indexes const& startIndex,
                                        Weights const& weights, double coef = 1.)
    {
        auto const& [xStartIndex, yStartIndex] = startIndex;

        assert(density.shape() == xFlux.shape() and density.shape() == yFlux.shape()
               and density.shape() == zFlux.shape());

        auto* const rho   = &density(xStartIndex, yStartIndex);
        auto const offset = rho - density.data();
        deposit_(rho, xFlux.data() + offset, yFlux.data() + offset, zFlux.data() + offset,
                 density.shape()[1], weights, particle.weight * coef, particle.v);
    }

    //! the fused deposit on the raw storage of the four moments (Interpolator::depositTargets)
    template<typename Targets, typename Indexes, typename Weights, typename V>
    PHARE_ALWAYS_INLINE static void deposit(Targets const& t, Indexes const& startIndex,
                                            Weights const& weights, double const deposit,
                                            V const& v)
    {
        std::size_t const xStride = t.shape[1];
        auto const offset         = static_cast<std::size_t>(startIndex[0]) * xStride
                            + static_cast<std::size_t>(startIndex[1]);
        deposit_(t.density + offset, t.xFlux + offset, t.yFlux + offset, t.zFlux + offset, xStride,
                 weights, deposit, v);
    }

private:
    template<typename T, typename Weights, typename V>
    PHARE_ALWAYS_INLINE static void
    deposit_(T* __restrict rho, T* __restrict fx, T* __restrict fy, T* __restrict fz,
             std::size_t const xStride, Weights const& weights, double const deposit, V const& v)
    {
        auto const& [xWeights, yWeights] = weights;
        auto const& order_size           = xWeights.size();
        auto const& [vx, vy, vz]         = v;

        for (auto ix = 0u; ix < order_size; ++ix)
        {
            auto const yLine = ix * xStride;
            auto const xw    = deposit * xWeights[ix];
            for (auto iy = 0u; iy < order_size; ++iy)
            {
                auto const w = xw * yWeights[iy];
                rho[yLine + iy] += w;
                fx[yLine + iy] += w * vx;
                fy[yLine + iy] += w * vy;
                fz[yLine + iy] += w * vz;
            }
        }
    }
};




/** \brief specialization of ParticleToMesh for 3D interpolation */
template<>
class ParticleToMesh<3>
{
public:
    template<typename Field, typename Particle, typename Func, typename Indexes, typename Weights>
    PHARE_ALWAYS_INLINE void operator()(Field& field, Particle const& particle, Func&& func,
                                        Indexes const& startIndex, Weights const& weights,
                                        double coef = 1.)
    {
        auto const& [xStartIndex, yStartIndex, zStartIndex] = startIndex;
        auto const& [xWeights, yWeights, zWeights]          = weights;
        auto const& order_size                              = xWeights.size();

        auto const deposit = func(particle) * particle.weight * coef;

        for (auto ix = 0u; ix < order_size; ++ix)
        {
            for (auto iy = 0u; iy < order_size; ++iy)
            {
                for (auto iz = 0u; iz < order_size; ++iz)
                {
                    auto x = xStartIndex + ix;
                    auto y = yStartIndex + iy;
                    auto z = zStartIndex + iz;

                    field(x, y, z) += deposit * xWeights[ix] * yWeights[iy] * zWeights[iz];
                }
            }
        }
    }

    template<typename Density, typename Flux, typename Particle, typename Indexes, typename Weights>
    PHARE_ALWAYS_INLINE void operator()(Density& density, Flux& xFlux, Flux& yFlux, Flux& zFlux,
                                        Particle const& particle, Indexes const& startIndex,
                                        Weights const& weights, double coef = 1.)
    {
        auto const& [xStartIndex, yStartIndex, zStartIndex] = startIndex;
        auto const& shape                                   = density.shape();
        std::size_t const yStride                           = shape[2];

        assert(density.shape() == xFlux.shape() and density.shape() == yFlux.shape()
               and density.shape() == zFlux.shape());

        auto* const rho   = &density(xStartIndex, yStartIndex, zStartIndex);
        auto const offset = rho - density.data();
        deposit_(rho, xFlux.data() + offset, yFlux.data() + offset, zFlux.data() + offset,
                 shape[1] * yStride, yStride, weights, particle.weight * coef, particle.v);
    }

    //! the fused deposit on the raw storage of the four moments (Interpolator::depositTargets)
    template<typename Targets, typename Indexes, typename Weights, typename V>
    PHARE_ALWAYS_INLINE static void deposit(Targets const& t, Indexes const& startIndex,
                                            Weights const& weights, double const deposit,
                                            V const& v)
    {
        std::size_t const yStride = t.shape[2];
        std::size_t const xStride = t.shape[1] * yStride;
        auto const offset         = static_cast<std::size_t>(startIndex[0]) * xStride
                            + static_cast<std::size_t>(startIndex[1]) * yStride
                            + static_cast<std::size_t>(startIndex[2]);
        deposit_(t.density + offset, t.xFlux + offset, t.yFlux + offset, t.zFlux + offset, xStride,
                 yStride, weights, deposit, v);
    }

private:
    template<typename T, typename Weights, typename V>
    PHARE_ALWAYS_INLINE static void deposit_(T* __restrict rho, T* __restrict fx, T* __restrict fy,
                                             T* __restrict fz, std::size_t const xStride,
                                             std::size_t const yStride, Weights const& weights,
                                             double const deposit, V const& v)
    {
        auto const& [xWeights, yWeights, zWeights] = weights;
        auto const& order_size                     = xWeights.size();
        auto const& [vx, vy, vz]                   = v;

        for (auto ix = 0u; ix < order_size; ++ix)
        {
            auto const xw = deposit * xWeights[ix];
            for (auto iy = 0u; iy < order_size; ++iy)
            {
                auto const zLine = ix * xStride + iy * yStride;
                auto const xyw   = xw * yWeights[iy];
                for (auto iz = 0u; iz < order_size; ++iz)
                {
                    auto const w = xyw * zWeights[iz];
                    rho[zLine + iz] += w;
                    fx[zLine + iz] += w * vx;
                    fy[zLine + iz] += w * vy;
                    fz[zLine + iz] += w * vz;
                }
            }
        }
    }
};




namespace detail
{
    // the position relative to the first node of the stencil, from delta alone: (iCell + delta) -
    // startIndex would round at the magnitude of the local index, so the weights of a particle
    // would depend on where its patch starts
    template<auto centering>
    NO_DISCARD auto interpolator_relative_position(double const delta, int const shift)
    {
        if constexpr (centering == QtyCentering::dual)
        {
            auto constexpr offset = .5;      // dual nodes sit half a cell right of primal ones
            return delta + (shift - offset); // shift - offset is exact
        }
        else if constexpr (centering == QtyCentering::primal)
            return delta + shift;
        else
            static_assert(dependent_false_v<decltype(centering)>);
    }
} // namespace detail



/** \brief Interpolator is used to perform particle-mesh interpolations using
 * 1st, 2nd or 3rd order interpolation in 1D, 2D or 3D, on a given layout.
 */
template<std::size_t dim, std::size_t interpOrder>
class Interpolator : private Weighter<interpOrder>
{
protected:
    // the particle's start index and nbrPointsSupport() weights on the primal (moment) nodes,
    // in primal_startIndex_ and primal_weights_: the deposit uses them, the gather averages them
    template<typename GridLayout, typename ICell, typename Delta>
    PHARE_ALWAYS_INLINE auto primalIndexAndWeights_(GridLayout const& layout, ICell const& iCell_,
                                                    Delta const& delta)
    {
        primalIndexAndWeights_(layout.AMRToLocal(Point{iCell_}), delta, primal_startIndex_,
                               primal_weights_);
    }

    // same from a local cell index, into caller-owned arrays
    template<typename LocalCell, typename Delta>
    PHARE_ALWAYS_INLINE static void primalIndexAndWeights_(LocalCell const& iCell,
                                                           Delta const& delta, auto& startIndex,
                                                           auto& weights)
    {
        auto constexpr primal = QtyCentering::primal;
        for (auto iDim = 0u; iDim < dimension; ++iDim)
        {
            auto const shift = computeStartLeftShift<QtyCentering, primal>(delta[iDim]);
            startIndex[iDim] = iCell[iDim] - shift;
            Weighter<interpOrder>{}.computeWeight(
                detail::interpolator_relative_position<primal>(delta[iDim], shift), weights[iDim]);
        }
    }

public:
    auto static constexpr interp_order = interpOrder;
    auto static constexpr dimension    = dim;

    /**\brief interpolate electromagnetic fields on a particle and return particles EB
     *
     * For each particle :
     *  - The function first calculates the startIndex and weights for interpolation at
     * order InterpOrder and in dimension dim for dual and primal nodes
     *  - then it uses Interpol<> to calculate the interpolation of E and B components
     * onto the particle.
     */
    template<typename Particle_t, typename Electromag, typename GridLayout>
    PHARE_ALWAYS_INLINE auto operator()(Particle_t& currPart, Electromag const& Em,
                                        GridLayout const& layout)
    {
        using E_B_tuple = std::tuple<std::array<double, 3>, std::array<double, 3>>;

        auto const& [Ex, Ey, Ez] = Em.E();
        auto const& [Bx, By, Bz] = Em.B();

        auto const [pEx, pEy, pEz, pBx, pBy, pBz]
            = gather<GridLayout>(std::tie(Ex, Ey, Ez, Bx, By, Bz),
                                 layout.AMRToLocal(Point{currPart.iCell}), currPart.delta);

        return E_B_tuple{{pEx, pEy, pEz}, {pBx, pBy, pBz}};
    }

    /**\brief the six fields (Ex, Ey, Ez, Bx, By, Bz) interpolated at the position delta of the
     * cell of local index localCell
     */
    template<typename GridLayout, typename Fields, typename LocalCell, typename Delta>
    PHARE_ALWAYS_INLINE static std::array<double, 6>
    gather(Fields const& fields, LocalCell const& localCell, Delta const& delta)
    {
        using Scalar = HybridQuantity::Scalar;

        // the particle's weights are computed once, on the primal nodes and averaged to the
        // dual ones (gatherWeights_); each E and B component then picks, direction by
        // direction, the set matching its centering. E and B share them: with B gathered by
        // its own dual weights, a cold plasma drifting at v would not see E + v x B = 0 at the
        // particle where B curves, since Ohm's law builds E = -v x B from B averaged to the E
        // nodes: an error of (k dx)^2/8 to (k dx)^2/4 of the magnetic force.

        auto const gatherWeights = gatherWeights_(localCell, delta);
        auto const indexWeights  = gatherWeights.indexWeights();

        auto const& [Ex, Ey, Ez, Bx, By, Bz] = fields;
        return {meshToParticle_<Scalar::Ex, GridLayout>(Ex, indexWeights),
                meshToParticle_<Scalar::Ey, GridLayout>(Ey, indexWeights),
                meshToParticle_<Scalar::Ez, GridLayout>(Ez, indexWeights),
                meshToParticle_<Scalar::Bx, GridLayout>(Bx, indexWeights),
                meshToParticle_<Scalar::By, GridLayout>(By, indexWeights),
                meshToParticle_<Scalar::Bz, GridLayout>(Bz, indexWeights)};
    }



    /**\brief deposit the density and flux of a single particle on the mesh
     */
    template<typename Particle_t, typename VecField, typename GridLayout, typename Field>
    inline void deposit(Particle_t const& part, Field& particleDensity, VecField& flux,
                        GridLayout const& layout, double coef = 1.)
    {
        auto const& [xFlux, yFlux, zFlux] = flux();

        Starts startIndex;
        Weights weights;
        primalIndexAndWeights_(layout.AMRToLocal(Point{part.iCell}), part.delta, startIndex,
                               weights);

        particleToMesh_(particleDensity, xFlux, yFlux, zFlux, part, startIndex, weights, coef);
    }


    /**\brief raw storage of the density and flux, for repeated deposits (depositOn and the
     * blocked deposit). The four moments are primal: they share the shape.
     */
    template<typename Field, typename VecField>
    static auto depositTargets(Field& particleDensity, VecField& flux)
    {
        auto const& [xFlux, yFlux, zFlux] = flux();
        assert(particleDensity.shape() == xFlux.shape() and particleDensity.shape() == yFlux.shape()
               and particleDensity.shape() == zFlux.shape());
        DepositTargets<std::remove_reference_t<decltype(*particleDensity.data())>> targets{
            particleDensity.data(), xFlux.data(), yFlux.data(), zFlux.data(), {}};
        for (auto iDim = 0u; iDim < dimension; ++iDim)
            targets.shape[iDim] = particleDensity.shape()[iDim];
        return targets;
    }

    //! AMR to local index offset of the layout, per direction
    template<typename GridLayout>
    static std::array<int, dimension> amrToLocal(GridLayout const& layout)
    {
        // not layout.AMRToLocal(0): AMR cell 0 is outside the ghost box of most patches
        auto const localStart
            = static_cast<int>(layout.physicalStartIndex(QtyCentering::dual, Direction::X));
        std::array<int, dimension> a2l;
        for (auto iDim = 0u; iDim < dimension; ++iDim)
            a2l[iDim] = localStart - layout.AMRBox().lower[iDim];
        return a2l;
    }

    /**\brief deposit the density and flux of a single particle on targets from depositTargets
     */
    template<typename Particle_t, typename Targets, typename GridLayout>
    PHARE_ALWAYS_INLINE void depositOn(Particle_t const& part, Targets const& targets,
                                       GridLayout const& layout, double coef = 1.)
    {
        Starts startIndex;
        Weights weights;
        primalIndexAndWeights_(layout.AMRToLocal(Point{part.iCell}), part.delta, startIndex,
                               weights);
        ParticleToMesh<dimension>::deposit(targets, startIndex, weights, part.weight * coef,
                                           part.v);
    }

    /**\brief deposit of all particles of L by blocks of hyb::laneCount: start indices and
     * weights of a block computed in lane loops (vectorised by Backend), then each lane
     * deposited in particle order with the per-particle kernel (same result as depositOn).
     * L: L.size particles, L.depositLanes(i0, scratch) gives the lanes of block i0 (members
     * weight, cell, delta, v as [component][lane] arrays; lanes past the end repeat the last
     * particle).
     */
    template<typename Backend, typename Store, typename Targets, typename GridLayout>
    [[gnu::noinline]] static void depositRangeBlocked(Store const& L, Targets const& targets,
                                                      GridLayout const& layout, double coef = 1.)
    {
        auto const a2l = amrToLocal(layout);
        hyb::LaneBlock<dimension> scratch;
        auto const keepAll = [](auto const&) { return true; };
        for (std::size_t i0 = 0; i0 < L.size; i0 += hyb::laneCount)
        {
            auto const n = std::min(hyb::laneCount, L.size - i0);
            auto&& lanes = L.depositLanes(i0, scratch);
            depositLanes_<Backend>(lanes, n, a2l, targets, coef, keepAll);
        }
    }

    /**\brief deposit of lanes [0, n) of a block (see depositLanes_), out of line: called by
     * the predictor push on each pushed block
     */
    template<typename Backend, typename Lanes, typename Targets, typename Keep>
    [[gnu::noinline]] static void depositLanesOOL(Lanes const& in, std::size_t const n,
                                                  std::array<int, dimension> const& amrToLocal,
                                                  Targets const& t, double const coef,
                                                  Keep const& keep)
    {
        depositLanes_<Backend>(in, n, amrToLocal, t, coef, keep);
    }


    /**\brief deposit the density and flux of all particles in the range on the mesh (the live
     * particles of a ParticleArray)
     */
    template<typename ParticleRange, typename VecField, typename GridLayout, typename Field>
    inline void operator()(ParticleRange& particleRange, Field& particleDensity, VecField& flux,
                           GridLayout const& layout, double coef = 1.)
    {
        PHARE_LOG_START(3, "ParticleToMesh::operator()");

        forEachParticle(particleRange, [&](auto const& part) {
            deposit(part, particleDensity, flux, layout, coef);
        });

        PHARE_LOG_STOP(3, "ParticleToMesh::operator()");
    }
    template<typename ParticleRange, typename VecField, typename GridLayout, typename Field>
    inline void operator()(ParticleRange&& range, Field& particleDensity, VecField& flux,
                           GridLayout const& layout, double coef = 1.)
    {
        (*this)(range, particleDensity, flux, layout, coef);
    }




    // fn(particle) over a range, or over the live particles of a ParticleArray
    template<typename ParticleRange, typename Fn>
    static void forEachParticle(ParticleRange&& range, Fn&& fn)
    {
        if constexpr (requires { range.forEachLiveParticle(fn); })
            range.forEachLiveParticle(fn);
        else
            for (auto const& part : range)
                fn(part);
    }


    /**
     * @brief Given a delta and an interpolation order, deduce which lower index to start
     * traversing from
     */
    template<typename CenteringT, CenteringT Centering>
    NO_DISCARD static int computeStartLeftShift([[maybe_unused]] double delta)
    {
        static_assert(interpOrder > 0 and interpOrder < 4);

        // If this is no longer true, it should be handled here via if constexpr/etc

        if constexpr (interpOrder == 1)
        {
            if constexpr (Centering == QtyCentering::primal)
                return 0;
            else
                return (delta < .5 ? 1 : 0);
        }

        else if constexpr (interpOrder == 2)
        {
            if constexpr (Centering == QtyCentering::primal)
                return (delta < .5 ? 1 : 0);
            else
                return 1;
        }

        else if constexpr (interpOrder == 3)
        {
            if constexpr (Centering == QtyCentering::primal)
                return 1;
            else
                return (delta < .5 ? 2 : 1);
        }
    }


protected:
    static_assert(dimension <= 3 && dimension > 0 && interpOrder >= 1 && interpOrder <= 3, "error");

    using Starts  = std::array<std::uint32_t, dimension>;
    using Weights = std::array<std::array<double, nbrPointsSupport(interpOrder)>, dimension>;
    // one more node than the primal stencil: its weights averaged to the dual nodes around it
    using AveragedWeights
        = std::array<std::array<double, nbrPointsSupport(interpOrder) + 1>, dimension>;

    ParticleToMesh<dimension> particleToMesh_;

    Starts primal_startIndex_;
    Weights primal_weights_;

    struct GatherWeights
    {
        Starts dualStarts;
        AveragedWeights dualWeights;
        Starts primalStarts;
        Weights primalWeights;

        NO_DISCARD auto indexWeights() const
        {
            return std::forward_as_tuple(dualStarts, dualWeights, primalStarts, primalWeights);
        }
    };

    // E and B are gathered as if first averaged to the moment (primal) nodes along their dual
    // directions: the dual node between primal nodes j and j+1 weighs the mean of their weights.
    // These are the transpose of averaging the moment-node flux to the E nodes, so the work of E
    // on the particles is exactly the grid product of E and the ion current Ohm's law reads
    // (Ions::computeChargeFluxOnENodes), and that current has the density's shape. Gathering E
    // with the dual weights would need a current deposited with them, narrower than the density
    // Ohm's law divides it by: the density behind a strong shock then empties (#1577).
    //
    // Returned by value: per-particle scratch, which can live in registers.
    template<typename LocalCell, typename Delta>
    PHARE_ALWAYS_INLINE static GatherWeights gatherWeights_(LocalCell const& localCell,
                                                            Delta const& delta)
    {
        GatherWeights g;
        primalIndexAndWeights_(localCell, delta, g.primalStarts, g.primalWeights);
        for (auto iDim = 0u; iDim < dimension; ++iDim)
        {
            // for a particle at the particle ghost width outside the patch, that node is the last
            // field ghost node, at every order
            assert(g.primalStarts[iDim] > 0 && "the averaged stencil starts left of the field");
            g.dualStarts[iDim] = g.primalStarts[iDim] - 1;
            averagePrimalWeightsToDual(g.primalWeights[iDim], g.dualWeights[iDim]);
        }
        return g;
    }

private:
    template<auto quantity, typename GridLayout>
    NO_DISCARD PHARE_ALWAYS_INLINE static double meshToParticle_(auto const& field,
                                                                 auto const& indexWeights)
    {
        return MeshToParticle<dimension>{}.template operator()<GridLayout, quantity>(field,
                                                                                     indexWeights);
    }

    // raw storage of the density and the three flux components, all of the same shape
    template<typename T>
    struct DepositTargets
    {
        T *density, *xFlux, *yFlux, *zFlux;
        std::array<std::size_t, dimension> shape;
    };


    /** density and flux deposit of lanes [0, n) of a block (in: members weight, cell (AMR),
     * delta, v, each indexable [component][lane] over hyb::laneCount lanes, lanes >= n hold
     * valid copies), lane l only if keep(cell of l). Start indices and weights in lane loops
     * (as primalIndexAndWeights_, vectorised by Backend), then the lanes deposited one by one,
     * in order, by the per-particle kernel.
     */
    template<typename Backend, typename Lanes, typename Targets, typename Keep>
    PHARE_ALWAYS_INLINE static void depositLanes_(Lanes const& in, std::size_t const n,
                                                  std::array<int, dimension> const& amrToLocal,
                                                  Targets const& t, double const coef,
                                                  Keep const& keep)
    {
        constexpr auto B      = hyb::laneCount;
        constexpr auto nbrPts = nbrPointsSupport(interpOrder);

        int starts[dimension][B];
        double w[dimension][nbrPts][B];
        laneStartsAndWeights_<Backend>(in, amrToLocal, starts, w);

        for (std::size_t l = 0; l < n; ++l)
        {
            std::array<int, dimension> cell;
            for (auto iDim = 0u; iDim < dimension; ++iDim)
                cell[iDim] = in.cell[iDim][l];
            if (!keep(cell))
                continue;

            Starts startIndex;
            Weights weights;
            for (auto iDim = 0u; iDim < dimension; ++iDim)
            {
                startIndex[iDim] = static_cast<std::uint32_t>(starts[iDim][l]);
                for (std::size_t k = 0; k < nbrPts; ++k)
                    weights[iDim][k] = w[iDim][k][l];
            }
            std::array<double, 3> const v{in.v[0][l], in.v[1][l], in.v[2][l]};
            ParticleToMesh<dimension>::deposit(t, startIndex, weights, in.weight[l] * coef, v);
        }
    }

    // primal start indices and weights of the hyb::laneCount lanes of a block
    template<typename Backend, typename Lanes, std::size_t nbrPts>
    PHARE_ALWAYS_INLINE static void
    laneStartsAndWeights_(Lanes const& in, std::array<int, dimension> const& amrToLocal,
                          int (&starts)[dimension][hyb::laneCount],
                          double (&w)[dimension][nbrPts][hyb::laneCount])
    {
#if PHARE_HYB_XSIMD
        if constexpr (std::is_same_v<Backend, hyb::Xsimd>)
        {
            using namespace hyb::xs;
            for (auto iDim = 0u; iDim < dimension; ++iDim)
            {
                bd const d  = ld(&in.delta[iDim][0]);
                bi const lc = ldi(&in.cell[iDim][0]) + bi(amrToLocal[iDim]);
                bi s;
                bd wl[nbrPts];
                startAndWeights<static_cast<int>(interpOrder)>(lc, d, s, wl);
                sti(&starts[iDim][0], s);
                for (std::size_t k = 0; k < nbrPts; ++k)
                    st(&w[iDim][k][0], wl[k]);
            }
            return;
        }
#endif
        static_assert(std::is_same_v<Backend, hyb::AutoVec> or std::is_same_v<Backend, hyb::Xsimd>);
        for (auto iDim = 0u; iDim < dimension; ++iDim)
        {
            int const a2l = amrToLocal[iDim];
            for (std::size_t l = 0; l < hyb::laneCount; ++l)
            {
                double const d = in.delta[iDim][l];
                int const lc   = in.cell[iDim][l] + a2l;
                int const s    = lc - computeStartLeftShift<QtyCentering, QtyCentering::primal>(d);
                std::array<double, nbrPts> wl;
                Weighter<interpOrder>{}.computeWeight(
                    detail::interpolator_relative_position<QtyCentering::primal>(d, lc - s), wl);
                starts[iDim][l] = s;
                for (std::size_t k = 0; k < nbrPts; ++k)
                    w[iDim][k][l] = wl[k];
            }
        }
    }
};

template<std::size_t dim, std::size_t interpOrder>
class MomentumTensorInterpolator : public Interpolator<dim, interpOrder>
{
public:
    template<typename ParticleRange, typename TensorField, typename GridLayout>
    inline void operator()(ParticleRange&& particleRange, TensorField& momentumTensor,
                           GridLayout const& layout, double mass = 1.)
    {
        auto& startIndex_                    = this->primal_startIndex_;
        auto& weights_                       = this->primal_weights_;
        auto const& [xx, xy, xz, yy, yz, zz] = momentumTensor();

        PHARE_LOG_START(3, "ParticleToMesh::operator()");

        this->forEachParticle(particleRange, [&](auto const& particle) {
            auto const* const currPart = &particle;
            this->primalIndexAndWeights_(layout, currPart->iCell, currPart->delta);

            this->particleToMesh_(
                xx, *currPart, [](auto const& part) { return part.v[0] * part.v[0]; }, startIndex_,
                weights_, mass);
            this->particleToMesh_(
                xy, *currPart, [](auto const& part) { return part.v[0] * part.v[1]; }, startIndex_,
                weights_, mass);
            this->particleToMesh_(
                xz, *currPart, [](auto const& part) { return part.v[0] * part.v[2]; }, startIndex_,
                weights_, mass);
            this->particleToMesh_(
                yy, *currPart, [](auto const& part) { return part.v[1] * part.v[1]; }, startIndex_,
                weights_, mass);
            this->particleToMesh_(
                yz, *currPart, [](auto const& part) { return part.v[1] * part.v[2]; }, startIndex_,
                weights_, mass);
            this->particleToMesh_(
                zz, *currPart, [](auto const& part) { return part.v[2] * part.v[2]; }, startIndex_,
                weights_, mass);
        });
        PHARE_LOG_STOP(3, "ParticleToMesh::operator()");
    }
};

} // namespace PHARE::core

#endif
