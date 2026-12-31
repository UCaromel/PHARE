#ifndef PHARE_CORE_NUMERICS_INTERPOLATOR_CELL_POLYNOMIAL_HPP
#define PHARE_CORE_NUMERICS_INTERPOLATOR_CELL_POLYNOMIAL_HPP

// E and B inside one cell as polynomials of the particle's position in the cell.
//
// The gather averages a component to the moment (primal) nodes along its dual directions, then
// weighs those nodes (Interpolator::gatherWeights_). Along one direction, the particles of a cell
// read the same `size` moment nodes, and the weights are combinations of the same `size` functions
// of the position d in [0, 1): the component is a sum of coefficients, made once per cell, times
// products of these functions. The six components then have the same form in every direction.
// Equal to the weighted sums up to rounding. The cell deposit takes the weights of the same nodes.

#include "core/numerics/pusher/hyb_xsimd.hpp"

#if PHARE_HYB_XSIMD

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

namespace PHARE::core::hyb
{

/** functions of d along one direction, the first one being 1, and the coefficients of the weights
 * on them: function k is multiplied by the sum over n of nodeToCoef[k][n] * node n, node 0 being
 * firstNode cells right of the primal node of the cell.
 * weights: those of the same nodes, for the deposit (as Weighter, 0 on a node out of the stencil)
 */
template<int order>
struct CellBasis;

template<>
struct CellBasis<1> // 1, d
{
    static constexpr int size                      = 2;
    static constexpr int firstNode                 = 0;
    static constexpr double nodeToCoef[size][size] = {{1., 0.}, {-1., 1.}};

    [[gnu::always_inline]] static void functions(xs::bd const d, xs::bd (&f)[size]) { f[1] = d; }

    [[gnu::always_inline]] static void weights(xs::bd const d, xs::bd (&w)[size])
    {
        w[0] = xs::bd(1.) - d;
        w[1] = d;
    }
};

template<>
struct CellBasis<2> // 1, d, d^2, ((d - 1/2)+)^2: the stencil moves by one node at d = 1/2
{
    static constexpr int size      = 4;
    static constexpr int firstNode = -1;
    static constexpr double nodeToCoef[size][size]
        = {{.125, .75, .125, 0.}, {-.5, 0., .5, 0.}, {.5, -1., .5, 0.}, {-.5, 1.5, -1.5, .5}};

    [[gnu::always_inline]] static void functions(xs::bd const d, xs::bd (&f)[size])
    {
        xs::bd const upper = xsimd::max(d - xs::bd(.5), xs::bd(0.));
        f[1]               = d;
        f[2]               = d * d;
        f[3]               = upper * upper;
    }

    [[gnu::always_inline]] static void weights(xs::bd const d, xs::bd (&w)[size])
    {
        using xs::bd;
        bd const half(.5), zero(0.), minusThree(-3.);
        bd const lower = xsimd::max(half - d, zero), upper = xsimd::max(d - half, zero);
        bd const left = bd(1.5) - d, right = half + d;
        w[0] = half * lower * lower;
        w[1] = half * xsimd::fma(minusThree * lower, lower, left * left);
        w[2] = half * xsimd::fma(minusThree * upper, upper, right * right);
        w[3] = half * upper * upper;
    }
};

template<>
struct CellBasis<3> // 1, d, d^2, d^3
{
    static constexpr int size                      = 4;
    static constexpr int firstNode                 = -1;
    static constexpr double nodeToCoef[size][size] = {{1. / 6., 4. / 6., 1. / 6., 0.},
                                                      {-.5, 0., .5, 0.},
                                                      {.5, -1., .5, 0.},
                                                      {-1. / 6., .5, -.5, 1. / 6.}};

    [[gnu::always_inline]] static void functions(xs::bd const d, xs::bd (&f)[size])
    {
        f[1] = d;
        f[2] = d * d;
        f[3] = f[2] * d;
    }

    [[gnu::always_inline]] static void weights(xs::bd const d, xs::bd (&w)[size])
    {
        using xs::bd;
        bd const half(.5), sixth(1. / 6.), twoThirds(2. / 3.);
        bd const e = bd(1.) - d, d2 = d * d, e2 = e * e;
        w[0] = sixth * e2 * e;
        w[1] = xsimd::fma(d2, xsimd::fms(half, d, bd(1.)), twoThirds);
        w[2] = xsimd::fma(e2, xsimd::fms(half, e, bd(1.)), twoThirds);
        w[3] = sixth * d2 * d;
    }
};


// `size` doubles in one register (a specialisation per size: GCC 14 drops a vector_size attribute
// that depends on a template parameter)
template<int size>
struct CellRow;
template<>
struct CellRow<2>
{
    using type = __m128d;
};
template<>
struct CellRow<4>
{
    using type = __m256d;
};


template<std::size_t dim, int order>
class CellPolynomial
{
    using Basis                       = CellBasis<order>;
    static constexpr int size         = Basis::size;
    static constexpr std::size_t last = dim - 1;

    // number of coefficients over nbrDirections directions
    static constexpr int nbrCoefs_(std::size_t const nbrDirections)
    {
        int n = 1;
        for (std::size_t i = 0; i < nbrDirections; ++i)
            n *= size;
        return n;
    }

    // the nodes, then the coefficients, of a row along the last direction
    using Row                    = typename CellRow<size>::type;
    static constexpr int nbrRows = nbrCoefs_(last);

public:
    static constexpr int nbrCoefs = nbrCoefs_(dim);

    //! values of the basis functions at the lanes, per direction
    struct Functions
    {
        xs::bd f[dim][size];

        [[gnu::always_inline]] explicit Functions(xs::bd const (&delta)[dim])
        {
            for (std::size_t i = 0; i < dim; ++i)
                Basis::functions(delta[i], f[i]);
        }
    };

    /** coefficients C of a component on the cell of local index lc. isDual: its centering */
    template<std::array<bool, dim> isDual>
    [[gnu::always_inline]] static void load(double const* const data,
                                            std::array<std::uint32_t, dim> const& shape,
                                            std::array<int, dim> const& lc, double* const C)
    {
        std::array<std::ptrdiff_t, dim> strides;
        strides[last] = 1;
        for (std::size_t i = last; i > 0; --i)
            strides[i - 1] = strides[i] * static_cast<std::ptrdiff_t>(shape[i]);

        auto const* corner = data;
        for (std::size_t i = 0; i < dim; ++i)
            corner += (lc[i] + Basis::firstNode) * strides[i];

        Row rows[nbrRows];
        for (int r = 0; r < nbrRows; ++r)
        {
            auto const* node = corner;
            for (std::size_t i = 0; i < last; ++i)
                node += (r / nbrCoefs_(last - 1 - i) % size) * strides[i];
            rows[r] = sumToMomentNodes_<isDual>(node, strides) * meanFactor_(isDual);
        }

        for (std::size_t i = 0; i < last; ++i)
        {
            int const stride = nbrCoefs_(last - 1 - i);
            for (int r = 0; r < nbrRows; ++r)
                if (r / stride % size == 0)
                    toCoefs_(rows + r, stride);
        }
        for (int r = 0; r < nbrRows; ++r)
        {
            Row const coefs = rowToCoefs_(rows[r]);
            std::memcpy(C + r * size, &coefs, sizeof(Row));
        }
    }

    /** the component of coefficients C at the lanes */
    template<std::size_t D = 0>
    [[gnu::always_inline]] static xs::bd at(double const* const C, Functions const& functions)
    {
        auto const coef = [&](int const k) __attribute__((always_inline)) {
            if constexpr (D == last)
                return xs::bd(C[k]);
            else
                return at<D + 1>(C + k * nbrCoefs_(last - D), functions);
        };
        xs::bd sum = coef(0);
        for (int k = 1; k < size; ++k)
            sum = xsimd::fma(coef(k), functions.f[D][k], sum);
        return sum;
    }

private:
    static constexpr double meanFactor_(std::array<bool, dim> const& isDual)
    {
        double factor = 1.;
        for (bool const dual : isDual)
            factor *= dual ? .5 : 1.;
        return factor;
    }

    // along a dual direction, the mean at moment node j is over the dual nodes j - 1 and j
    // (averagePrimalWeightsToDual): their sum here, the factor being applied once
    template<std::array<bool, dim> isDual, std::size_t D = 0>
    [[gnu::always_inline]] static Row
    sumToMomentNodes_(double const* const node, std::array<std::ptrdiff_t, dim> const& strides)
    {
        if constexpr (D == dim)
        {
            Row row;
            std::memcpy(&row, node, sizeof(Row));
            return row;
        }
        else if constexpr (isDual[D])
            return sumToMomentNodes_<isDual, D + 1>(node - strides[D], strides)
                   + sumToMomentNodes_<isDual, D + 1>(node, strides);
        else
            return sumToMomentNodes_<isDual, D + 1>(node, strides);
    }

    // coefficient k of the `size` rows at stride `stride` from u
    template<int k, int n = 0>
    [[gnu::always_inline]] static Row coef_(Row const (&u)[size])
    {
        constexpr double c = Basis::nodeToCoef[k][n];
        if constexpr (n == size - 1)
            return c == 0. ? Row{} : c * u[n];
        else if constexpr (c == 0.)
            return coef_<k, n + 1>(u);
        else if constexpr (restIsZero_(k, n + 1))
            return c * u[n];
        else
            return c * u[n] + coef_<k, n + 1>(u);
    }

    static constexpr bool restIsZero_(int const k, int const from)
    {
        for (int n = from; n < size; ++n)
            if (Basis::nodeToCoef[k][n] != 0.)
                return false;
        return true;
    }

    [[gnu::always_inline]] static void toCoefs_(Row* const rows, int const stride)
    {
        Row u[size];
        for (int n = 0; n < size; ++n)
            u[n] = rows[n * stride];
        [&]<std::size_t... k>(std::index_sequence<k...>) __attribute__((always_inline)) {
            ((rows[k * stride] = coef_<static_cast<int>(k)>(u)), ...);
        }(std::make_index_sequence<size>{});
    }

    // the same along the last direction, inside a row
    [[gnu::always_inline]] static Row rowToCoefs_(Row const row)
    {
        Row sum{};
        for (int n = 0; n < size; ++n)
        {
            Row column{};
            for (int k = 0; k < size; ++k)
                column[k] = Basis::nodeToCoef[k][n];
            sum += row[n] * column;
        }
        return sum;
    }
};

} // namespace PHARE::core::hyb

#endif // PHARE_HYB_XSIMD

#endif
