#ifndef PHARE_UPWIND_CONSTRAINED_TRANSPORT_HPP
#define PHARE_UPWIND_CONSTRAINED_TRANSPORT_HPP


#include "core/def.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/data/vecfield/vecfield_component.hpp"
#include "core/numerics/ohm/ohm.hpp"
#include "core/utilities/index/index.hpp"

#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/utilities/types.hpp"
#include "core/numerics/reconstructions/stencil.hpp"
#include "core/numerics/riemann_solvers/uct_coefficients.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace PHARE::core
{
using UpwindConstrainedTransportInfo = OhmInfo;

template<typename GridLayout, template<typename> typename Reconstruction, bool Hall,
         UCTCoefficients uct = UCTCoefficients{}>
class UpwindConstrainedTransport : UpwindConstrainedTransportInfo
{
    using Super                     = UpwindConstrainedTransportInfo;
    using Reconstruction_t          = Reconstruction<GridLayout>;
    constexpr static auto dimension = GridLayout::dimension;
    using Super::hyper_mode;

public:
    using Info_t = Super;

    UpwindConstrainedTransport(UpwindConstrainedTransportInfo const& info, GridLayout const& layout)
        : Super{info}
        , layout_{layout}
        , is_dissipative_{info.isResistive() || info.isHyperResistive()}
    {
    }

    void operator()(auto& ct_state, auto const& dissipative_electric_state, auto& mhd_state) const
    {
        auto& E       = mhd_state.E;
        auto const& B = mhd_state.B;

        for_N<3>([&](auto c) { edge_electric_field_<c()>(ct_state, E, B); });

        if (is_dissipative_)
        {
            auto const& Ediss = dissipative_electric_state.E();
            for_N<3>([&](auto i) {
                constexpr auto c = static_cast<Component>(i());
                auto& Ec         = E(c);
                auto const& Edc  = Ediss(c);
                layout_.evalOnLines(Ec,
                                    [&](MeshIndex<dimension> const& first, std::uint32_t const n) {
                                        double* ec        = &Ec(first);
                                        double const* edc = &Edc(first);
                                        PHARE_VECTORIZE_IVDEP
                                        for (std::uint32_t k = 0; k < n; ++k)
                                            ec[k] += edc[k];
                                    });
            });
        }
    }

private:
    // edge planes x0..x1 of one E component, and its scratch: a half slot holds N values from
    // the plane before x0 on, so that the edge at flat index i of E is at(i)
    struct Slab
    {
        int x0, x1;
        std::size_t base, N;
        double* scratch;

        double* at(std::size_t i) const { return scratch + (i - base); }
    };

    // the states reconstructed on an edge along one direction, in the order of their scratch
    // slots: slot j holds the states from the cell below the edge at 2 j N, from the cell
    // above N further
    struct Slot
    {
        enum : std::size_t { v, B, j, rho };
    };
    constexpr static std::size_t perDir = Hall ? 4 : 2;
    constexpr static std::size_t nSlots = dimension == 1 ? 1 : 2 * perDir;

    // The component c of E, on its edges. Its two transverse directions are d1 and d2, the ones
    // after c in cyclic order: E_c = v_d2 B_d1 - v_d1 B_d2, upwinded along those of the two that
    // are simulated.
    template<std::size_t c>
    void edge_electric_field_(auto& ct_state, auto& E, auto const& B) const
    {
        constexpr auto d1   = static_cast<Direction>((c + 1) % 3);
        constexpr auto d2   = static_cast<Direction>((c + 2) % 3);
        constexpr bool has1 = (c + 1) % 3 < dimension;
        constexpr bool has2 = (c + 2) % 3 < dimension;

        auto& Ec = E[static_cast<Component>(c)];

        // edge states from a cell pass (see face_states_), one E component at a time so the
        // scratch holds one component's slots
        if constexpr (has1 && has2)
        {
            for_each_slab_(
                Ec,
                [&](Slab const& slab) {
                    transverse_states_<d1, d2>(ct_state, B, Ec, slab, 0);
                    transverse_states_<d2, d1>(ct_state, B, Ec, slab, perDir);
                },
                [&](MeshIndex<dimension> const& first, std::uint32_t const n, double const* f,
                    std::size_t const N) {
                    two_direction_line_<d1, d2>(ct_state, Ec, first, n, f, N);
                });
        }
        else if constexpr (has1 || has2)
        {
            constexpr auto d = has1 ? d1 : d2;
            constexpr auto e = has1 ? d2 : d1;

            for_each_slab_(
                Ec,
                [&](Slab const& slab) {
                    face_states_<d>(Ec, slab, 0, B[static_cast<Component>(e)]);
                },
                [&](MeshIndex<dimension> const& first, std::uint32_t const n, double const* f,
                    std::size_t const N) {
                    one_direction_line_<d, e>(ct_state, Ec, B, first, n, f, N);
                });
        }
    }

    static double* scratch_(std::size_t const size)
    {
        static thread_local std::vector<double> buffer;
        if (buffer.size() < size)
            buffer.resize(size);
        return buffer.data();
    }

    // Ec's physical box restricted to the slab's planes
    auto slab_box_(auto const& Ec, Slab const& slab) const
    {
        auto box = layout_.domainBoxFor(Ec);
        if constexpr (dimension > 1)
        {
            box.lower[0] = static_cast<std::uint32_t>(slab.x0);
            box.upper[0] = static_cast<std::uint32_t>(slab.x1);
        }
        return box;
    }

    // Each component goes through the scratch a slab of x-planes at a time: on big patches
    // the whole scratch outgrows the cache and would make a round trip to memory between
    // the cell pass writing it and the edge pass reading it back. A slab of nx edge planes
    // keeps nx + 2 planes of every slot (its X stencils reach one plane either side).
    // states(slab) fills the nSlots slots of a slab, then line(first, n, f, N) is called for
    // each line of n edges of Ec in the slab, f being the line's first edge in slot 0.
    void for_each_slab_(auto const& Ec, auto&& states, auto&& line) const
    {
        constexpr std::size_t slabBytes = std::size_t{4} << 20;

        auto const shape          = Ec.shape();
        auto const plane          = static_cast<std::size_t>(stride_along(shape, 0));
        auto const [xStart, xEnd] = layout_.physicalStartToEnd(Ec, Direction::X);
        int const start = static_cast<int>(xStart), end = static_cast<int>(xEnd);
        int nx = end - start + 1;
        if constexpr (dimension > 1)
            nx = std::clamp(static_cast<int>(slabBytes / (2 * nSlots * plane * sizeof(double))), 1,
                            nx);
        std::size_t const Ns  = static_cast<std::size_t>(nx + 2) * plane; // per half slot
        double* const scratch = scratch_(2 * nSlots * Ns);

        for (int x0 = start; x0 <= end; x0 += nx)
        {
            Slab const slab{x0, std::min(x0 + nx - 1, end),
                            static_cast<std::size_t>(x0 - 1) * plane, Ns, scratch};
            states(slab);
            layout_.evalOnLines(
                slab_box_(Ec, slab), [&](MeshIndex<dimension> const& first, std::uint32_t const n) {
                    line(first, n, slab.at(NdArrayViewer<dimension>::idx(shape, first)), slab.N);
                });
        }
    }

    // The states an edge needs along D, from the faces normal to Dt, into the slots from
    // `first` on: the D component of their velocity, the Dt component of B and, with Hall,
    // the D component of their current and their density. Slots sharing a direction go through
    // one cell loop, so their independent stencils overlap instead of each running as its own
    // latency chain.
    template<auto D, auto Dt>
    void transverse_states_(auto& ct_state, auto const& B, auto const& Ec, Slab const& slab,
                            std::size_t const first) const
    {
        constexpr auto along = static_cast<Component>(D);
        auto const& vt       = ct_state.template face<Dt>().vt[along];
        auto const& Bt       = B[static_cast<Component>(Dt)];

        if constexpr (Hall)
            face_states_<D>(Ec, slab, first, vt, Bt, ct_state.template getJt<Dt>()[along],
                            ct_state.template getRhot<Dt>());
        else
            face_states_<D>(Ec, slab, first, vt, Bt);
    }

    // For every index of the slab's part of E's physical box, the reconstructed values of each F
    // on the edge from the cell below it (slot's first half, L) and above it (second half, R)
    // along D. Each cell's stencil is evaluated once and gives both of its faces, instead of once
    // per adjacent edge. Kept out of line: inlined, GCC vectorises it with masked loops, which
    // run slower.
    template<auto D, typename... Fields>
    [[gnu::noinline]] void face_states_(auto const& E, Slab const& slab, std::size_t first,
                                        Fields const&... F) const
    {
        constexpr auto d = static_cast<std::size_t>(D);

        auto cells = slab_box_(E, slab);
        cells.lower[d] -= 1;

        // one contiguous line (last dimension) at a time per field
        auto const shape = E.shape();
        layout_.evalOnLines(cells, [&](MeshIndex<dimension> const& c, std::uint32_t const n) {
            auto const atC = NdArrayViewer<dimension>::idx(shape, c);
            auto const atAbove
                = NdArrayViewer<dimension>::idx(shape, GridLayout::template next<D>(c));
            std::size_t slot = first;
            (
                [&] {
                    auto const fShape = F.shape();
                    cell_faces_line<Reconstruction_t>(
                        F.data() + NdArrayViewer<dimension>::idx(fShape, c),
                        stride_along(fShape, d), static_cast<int>(n),
                        slab.at(atC) + 2 * slot * slab.N + slab.N,
                        slab.at(atAbove) + 2 * slot * slab.N);
                    ++slot;
                }(),
                ...);
        });
    }

    static double const* at_(auto const& F, MeshIndex<dimension> const& index) { return &F(index); }

    // 1/2 at every edge: the advective coefficients of a solver that does not store them
    struct Half
    {
        PHARE_ALWAYS_INLINE double operator[](std::uint32_t) const { return 0.5; }
    };

    // the line of an advective coefficient (aL, aR) and of the right diffusive one (dR), as the
    // Riemann solver stores them (see UCTCoefficients)
    static auto adv_(auto const& a, MeshIndex<dimension> const& index)
    {
        if constexpr (uct.halfAdvective)
            return Half{};
        else
            return at_(a, index);
    }
    static double const* diffR_(auto const& dL, auto const& dR, MeshIndex<dimension> const& index)
    {
        if constexpr (uct.equalDiffusive)
            return at_(dL, index);
        else
            return at_(dR, index);
    }

    // a face coefficient at an edge: its average over the two faces sharing the edge
    template<typename Line>
    struct EdgeAverage
    {
        Line face, neighbour;

        PHARE_ALWAYS_INLINE double operator[](std::uint32_t const k) const
        {
            return 0.5 * (face[k] + neighbour[k]);
        }
    };
    template<typename Line>
    static EdgeAverage<Line> edge_average_(Line const face, Line const neighbour)
    {
        return {face, neighbour};
    }

    // one_direction_line_ and two_direction_line_: the E component on the line of n edges from
    // `first`, f pointing at the line's first edge in slot 0 of the scratch. Every field is read
    // through a pointer to its own line, so that the loop vectorises.

    // d is the only simulated direction transverse to the component, e the other one: the edge
    // sits on the faces normal to d, whose states are used as they are, and slot 0 holds B_e
    // reconstructed along d
    template<auto d, auto e>
    void one_direction_line_(auto& ct_state, auto& Ec, auto const& B,
                             MeshIndex<dimension> const& first, std::uint32_t const n,
                             double const* f, std::size_t const N) const
    {
        constexpr auto cd = static_cast<Component>(d);
        constexpr auto ce = static_cast<Component>(e);
        // +1 when (component, d, e) is a cyclic permutation of (x, y, z), -1 otherwise
        constexpr double orientation
            = static_cast<std::size_t>(e) == (static_cast<std::size_t>(d) + 1) % 3 ? 1.0 : -1.0;

        double* ec      = &Ec(first);
        auto const *BeL = f, *BeR = f + N;
        auto const face  = ct_state.template face<d>();
        auto const* vd   = at_(face.vt[cd], first);
        auto const* ve   = at_(face.vt[ce], first);
        auto const* Bd   = at_(B[cd], first);
        auto const aL    = adv_(face.aL, first);
        auto const aR    = adv_(face.aR, first);
        auto const* dL   = at_(face.dL, first);
        auto const* dR   = diffR_(face.dL, face.dR, first);
        double const *jd = nullptr, *je = nullptr, *rho = nullptr; // Hall only
        if constexpr (Hall)
        {
            auto const& jt = ct_state.template getJt<d>();
            jd             = at_(jt[cd], first);
            je             = at_(jt[ce], first);
            rho            = at_(ct_state.template getRhot<d>(), first);
        }

        PHARE_VECTORIZE_IVDEP
        for (std::uint32_t k = 0; k < n; ++k)
        {
            auto FL = BeL[k] * vd[k] - Bd[k] * ve[k];
            auto FR = BeR[k] * vd[k] - Bd[k] * ve[k];

            double value = -(aL[k] * FL + aR[k] * FR) + (dR[k] * BeR[k] - dL[k] * BeL[k]);

            if constexpr (Hall)
            {
                auto invRho = 1.0 / rho[k];
                auto JxB_L  = jd[k] * BeL[k] - je[k] * Bd[k];
                auto JxB_R  = jd[k] * BeR[k] - je[k] * Bd[k];

                auto HallL = -JxB_L * invRho;
                auto HallR = -JxB_R * invRho;

                value += -(aL[k] * HallL + aR[k] * HallR);
            }
            ec[k] = orientation * value;
        }
    }

    // d1 and d2, the directions after the component in cyclic order, are both simulated: the
    // scratch holds the states reconstructed along d1 then those along d2, in Slot order (see
    // transverse_states_), and the coefficients of the faces normal to each are averaged over
    // the two faces sharing the edge. Suffixes 1, 2: along d1, d2; L, R: from below, above.
    template<auto d1, auto d2>
    void two_direction_line_(auto& ct_state, auto& Ec, MeshIndex<dimension> const& first,
                             std::uint32_t const n, double const* f, std::size_t const N) const
    {
        auto const below = [&](std::size_t along, std::size_t slot) {
            return f + 2 * (along * perDir + slot) * N;
        };
        auto const above = [&](std::size_t along, std::size_t slot) {
            return f + 2 * (along * perDir + slot) * N + N;
        };
        double* ec = &Ec(first);

        auto const p1 = layout_.template previous<d1>(first);
        auto const p2 = layout_.template previous<d2>(first);
        auto const f1 = ct_state.template face<d1>();
        auto const f2 = ct_state.template face<d2>();

        auto const a1L = edge_average_(adv_(f1.aL, first), adv_(f1.aL, p2));
        auto const a1R = edge_average_(adv_(f1.aR, first), adv_(f1.aR, p2));
        auto const d1L = edge_average_(at_(f1.dL, first), at_(f1.dL, p2));
        auto const d1R = edge_average_(diffR_(f1.dL, f1.dR, first), diffR_(f1.dL, f1.dR, p2));
        auto const a2L = edge_average_(adv_(f2.aL, first), adv_(f2.aL, p1));
        auto const a2R = edge_average_(adv_(f2.aR, first), adv_(f2.aR, p1));
        auto const d2L = edge_average_(at_(f2.dL, first), at_(f2.dL, p1));
        auto const d2R = edge_average_(diffR_(f2.dL, f2.dR, first), diffR_(f2.dL, f2.dR, p1));

        auto const *v1L = below(0, Slot::v), *v1R = above(0, Slot::v);
        auto const *B1L = below(0, Slot::B), *B1R = above(0, Slot::B);
        auto const *v2L = below(1, Slot::v), *v2R = above(1, Slot::v);
        auto const *B2L = below(1, Slot::B), *B2R = above(1, Slot::B);
        double const *j1L = nullptr, *j1R = nullptr, *rho1L = nullptr, *rho1R = nullptr;
        double const *j2L = nullptr, *j2R = nullptr, *rho2L = nullptr, *rho2R = nullptr;
        if constexpr (Hall)
        {
            j1L = below(0, Slot::j), j1R = above(0, Slot::j);
            rho1L = below(0, Slot::rho), rho1R = above(0, Slot::rho);
            j2L = below(1, Slot::j), j2R = above(1, Slot::j);
            rho2L = below(1, Slot::rho), rho2R = above(1, Slot::rho);
        }

        PHARE_VECTORIZE_IVDEP
        for (std::uint32_t k = 0; k < n; ++k)
        {
            double value = (a2L[k] * v2L[k] * B2L[k] + a2R[k] * v2R[k] * B2R[k])
                           - (a1L[k] * v1L[k] * B1L[k] + a1R[k] * v1R[k] * B1R[k])
                           - (d2R[k] * B2R[k] - d2L[k] * B2L[k])
                           + (d1R[k] * B1R[k] - d1L[k] * B1L[k]);

            if constexpr (Hall)
                value
                    += -(a2L[k] * j2L[k] * B2L[k] / rho2L[k] + a2R[k] * j2R[k] * B2R[k] / rho2R[k])
                       + (a1L[k] * j1L[k] * B1L[k] / rho1L[k]
                          + a1R[k] * j1R[k] * B1R[k] / rho1R[k]);

            ec[k] = value;
        }
    }

    GridLayout layout_;
    bool const is_dissipative_;
};
} // namespace PHARE::core

#endif
