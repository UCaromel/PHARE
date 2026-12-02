#ifndef PHARE_CORE_NUMERICS_RECONSTRUCTIONS_RECONSTRUCTOR_HPP
#define PHARE_CORE_NUMERICS_RECONSTRUCTIONS_RECONSTRUCTOR_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/utilities/index/index.hpp"
#include "core/numerics/godunov_fluxes/godunov_utils.hpp"
#include "core/numerics/point_values_handler/troubled_cell_detector.hpp"
#include "core/numerics/reconstructions/fallback_study.hpp"
#include "core/numerics/reconstructions/wenoz.hpp"
#include <array>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace PHARE::core
{
template<typename Reconstruction>
struct Reconstructor
{
public:
    using GridLayout = Reconstruction::GridLayout_t;
    using Scalar     = GridLayout::Scalar;

    // Point-value reconstructions carry the fourth-order profile. Their center_reconstruct
    // projects at fourth order too, otherwise a second-order stencil caps the whole scheme.
    constexpr static bool pointValues = Reconstruction::pointValues;

    template<auto direction, typename State>
    static auto reconstruct(State const& S, MeshIndex<GridLayout::dimension> index)
    {
        // STUDY ONLY (exp/o4-fallback): SSI, a posteriori ladders, reconstruction order map
        if constexpr (Reconstruction::pointValues && requires { S.romX; })
            if (FallbackKnobs::get().any)
                return fbReconstruct_<direction>(S, index);

        // STUDY ONLY (exp/o4-ripples), PHARE_RIP_AVGREC=1: the face state of a troubled cell is
        // reconstructed with the cell-average coefficients (its point values are averages).
        if constexpr (Reconstruction::pointValues && requires { S.troubled; }
                      && requires(MeshIndex<GridLayout::dimension> i) {
                             Reconstruction::template reconstruct<direction>(S.rho, i, true, true);
                         })
        {
            if (RippleKnobs::get().avgRec)
            {
                auto const& T  = S.troubled;
                auto const m1  = GridLayout::template previous<direction>(index);
                bool aL        = T(m1) > 0.;
                bool aR        = T(index) > 0.;
                if (RippleKnobs::get().avgRecStencil)
                {
                    // left state: cells index-3..index+1, right state: index-2..index+2
                    auto const m2 = GridLayout::template previous<direction>(m1);
                    auto const m3 = GridLayout::template previous<direction>(m2);
                    auto const p1 = GridLayout::template next<direction>(index);
                    auto const p2 = GridLayout::template next<direction>(p1);
                    bool const mid = T(m2) > 0. || T(m1) > 0. || T(index) > 0. || T(p1) > 0.;
                    aL = mid || T(m3) > 0.;
                    aR = mid || T(p2) > 0.;
                }
                auto const R  = [&](auto const& F) {
                    return Reconstruction::template reconstruct<direction>(F, index, aL, aR);
                };
                auto [rhoL, rhoR] = R(S.rho);
                auto [VxL, VxR]   = R(S.V(Component::X));
                auto [VyL, VyR]   = R(S.V(Component::Y));
                auto [VzL, VzR]   = R(S.V(Component::Z));
                auto [PL, PR] = RippleKnobs::get().avgRecNoP
                                    ? Reconstruction::template reconstruct<direction>(S.P, index)
                                    : R(S.P);
                auto [BL, BR]     = transverse_reconstruct<direction>(S.B, index, aL, aR);
                PerIndex uL{rhoL, {VxL, VyL, VzL}, BL, PL};
                PerIndex uR{rhoR, {VxR, VyR, VzR}, BR, PR};
                return std::make_pair(uL, uR);
            }
        }

        auto [rhoL, rhoR] = Reconstruction::template reconstruct<direction>(S.rho, index);
        auto [VxL, VxR] = Reconstruction::template reconstruct<direction>(S.V(Component::X), index);
        auto [VyL, VyR] = Reconstruction::template reconstruct<direction>(S.V(Component::Y), index);
        auto [VzL, VzR] = Reconstruction::template reconstruct<direction>(S.V(Component::Z), index);
        auto [PL, PR]   = Reconstruction::template reconstruct<direction>(S.P, index);

        auto [BL, BR] = transverse_reconstruct<direction>(S.B, index);

        PerIndex uL{rhoL, {VxL, VyL, VzL}, BL, PL};
        PerIndex uR{rhoR, {VxR, VyR, VzR}, BR, PR};

        return std::make_pair(uL, uR);
    }

    template<auto direction, auto srcX, auto srcY, auto srcZ, auto dst, typename VecField>
    static auto center_reconstruct(VecField const& U, MeshIndex<VecField::dimension> index)
    {
        auto const& Ux = U(Component::X);
        auto const& Uy = U(Component::Y);
        auto const& Uz = U(Component::Z);

        auto [UxL, UxR]
            = Reconstruction::template center_reconstruct<direction, srcX, dst>(Ux, index);
        auto [UyL, UyR]
            = Reconstruction::template center_reconstruct<direction, srcY, dst>(Uy, index);
        auto [UzL, UzR]
            = Reconstruction::template center_reconstruct<direction, srcZ, dst>(Uz, index);

        return std::make_tuple(PerIndexVector{UxL, UyL, UzL}, PerIndexVector{UxR, UyR, UzR});
    }

    template<auto direction>
    static constexpr auto faceQuantity()
    {
        if constexpr (direction == Direction::X)
            return Scalar::Bx;
        else if constexpr (direction == Direction::Y)
            return Scalar::By;
        else if constexpr (direction == Direction::Z)
            return Scalar::Bz;
    }

    // ---------------- STUDY ONLY (exp/o4-fallback) ----------------
    using Index_t = MeshIndex<GridLayout::dimension>;
    using Avg_t   = WENOZReconstruction<GridLayout, void, false>;
    using St5     = std::array<double, 5>;
    using Betas_t = std::array<double, 3>;

    enum class Rung { Base, VanLeerPV, FirstPV, AvgWENO, VanLeerAvg, FirstAvg };

    template<auto direction>
    static constexpr auto transverseDirs_()
    {
        if constexpr (direction == Direction::X)
            return std::array{Direction::Y, Direction::Z};
        else if constexpr (direction == Direction::Y)
            return std::array{Direction::X, Direction::Z};
        else
            return std::array{Direction::X, Direction::Y};
    }

    template<auto direction>
    static St5 st5_(auto&& at, Index_t const& c)
    {
        auto const p1 = GridLayout::template previous<direction>(c);
        auto const n1 = GridLayout::template next<direction>(c);
        return {at(GridLayout::template previous<direction>(p1)), at(p1), at(c), at(n1),
                at(GridLayout::template next<direction>(n1))};
    }

    template<auto direction>
    static auto romOf_(auto const& S, Index_t const& c)
    {
        if constexpr (direction == Direction::X)
            return S.romX(c);
        else if constexpr (direction == Direction::Y)
            return S.romY(c);
        else
            return S.romZ(c);
    }

    // shared betas of cell c along direction (feat/mhd-ssi design: rho, P, B; energy scales; max)
    // exp/o4-ssi100: per-variable normalised betas (rho, P, Bx, By, Bz, Vx, Vy, Vz; unused = -1),
    // variable set, B projection order and point values / averages from the knobs
    template<auto direction>
    static std::array<Betas_t, 8> ssiVarBetas_(auto const& S, Index_t const& c)
    {
        static constexpr double eps = 1.e-40;
        auto const& fk              = FallbackKnobs::get();
        std::array<Betas_t, 8> out;
        for (auto& o : out)
            o = {-1., -1., -1.};
        auto const nb = [&](St5 const& u, double const norm2) {
            auto const b = Avg_t::compute_IS(u[0], u[1], u[2], u[3], u[4]);
            return Betas_t{b[0] / (norm2 + eps), b[1] / (norm2 + eps), b[2] / (norm2 + eps)};
        };
        auto const sq = [](St5 const& u) {
            double n = 0.;
            for (auto v : u)
                n += v * v;
            return n;
        };
        bool const avg = fk.ssiAvg;
        auto const rho = avg ? st5_<direction>([&](auto const& i) { return S.avgRho(i); }, c)
                             : st5_<direction>([&](auto const& i) { return S.rho(i); }, c);
        auto const P   = avg ? st5_<direction>([&](auto const& i) { return S.avgP(i); }, c)
                             : st5_<direction>([&](auto const& i) { return S.P(i); }, c);
        if (fk.ssiR)
            out[0] = nb(rho, sq(rho));
        if (fk.ssiP)
            out[1] = nb(P, sq(P));
        if (fk.ssiB)
        {
            auto const Bc = [&]<auto comp, auto src>() {
                auto const& F = avg ? S.avgB(comp) : S.B(comp);
                return st5_<direction>(
                    [&](auto const& i) {
                        if (fk.ssiBproj == 2)
                            return GridLayout::template project<src, Scalar::rho, 2>(F, i);
                        return GridLayout::template project<src, Scalar::rho, 4>(F, i);
                    },
                    c);
            };
            std::array<St5, 3> const B{Bc.template operator()<Component::X, Scalar::Bx>(),
                                       Bc.template operator()<Component::Y, Scalar::By>(),
                                       Bc.template operator()<Component::Z, Scalar::Bz>()};
            double e2 = 0.;
            for (std::size_t k = 0; k < 5; ++k)
                e2 += B[0][k] * B[0][k] + B[1][k] * B[1][k] + B[2][k] * B[2][k]
                      + 2. * std::abs(P[k]);
            for (std::size_t m = 0; m < 3; ++m)
                out[2 + m] = nb(B[m], e2);
        }
        if (fk.ssiV)
        {
            auto const Vc = [&](Component const comp) {
                return avg ? st5_<direction>([&](auto const& i) { return S.avgV(comp)(i); }, c)
                           : st5_<direction>([&](auto const& i) { return S.V(comp)(i); }, c);
            };
            std::array<St5, 3> const V{Vc(Component::X), Vc(Component::Y), Vc(Component::Z)};
            double e2 = 0.;
            for (std::size_t k = 0; k < 5; ++k)
                e2 += V[0][k] * V[0][k] + V[1][k] * V[1][k] + V[2][k] * V[2][k]
                      + std::abs(P[k] / rho[k]);
            for (std::size_t m = 0; m < 3; ++m)
                out[5 + m] = nb(V[m], e2);
        }
        return out;
    }

    template<auto direction>
    static Betas_t ssiBetas_(auto const& S, Index_t const& c)
    {
        static constexpr double floor_ = 1.e-28;
        Betas_t ssi{floor_, floor_, floor_};
        for (auto const& b : ssiVarBetas_<direction>(S, c))
            for (std::size_t m = 0; m < 3; ++m)
                ssi[m] = std::max(ssi[m], b[m]);
        return ssi;
    }

    // STUDY ONLY (exp/o4-ssi100): the cell's left/right face states are non-physical; print what
    // the shared and the own weights do there
    template<auto direction>
    static void ssiProbe_(auto const& S, Index_t const& c, auto const& st, Betas_t const* bp,
                          bool const afterFix = false)
    {
        auto const& fk = FallbackKnobs::get();
        auto& printed  = afterFix ? SsiProbe::printedFix : SsiProbe::printed;
        if (printed >= fk.probe)
            return;
        ++printed;
        if (afterFix)
            std::fprintf(stderr, "SSIFIXFAIL (record below: the face states after the fix)\n");
        auto const own = cellFaceStates_<direction>(S, c, Rung::Base, nullptr);
        int a[3]{0, 0, 0};
        for (std::size_t d = 0; d < GridLayout::dimension; ++d)
            a[d] = static_cast<int>(c[d]) - SsiProbe::physLo[d] + SsiProbe::amrLo[d];
        auto const zw = [](Betas_t const& b, double d0, double d1, double d2) { // p = 1 Z weights
            static constexpr double eps = 1.e-40;
            auto const t  = std::abs(b[0] - b[2]);
            auto const a0 = d0 * (1. + t / (b[0] + eps)), a1 = d1 * (1. + t / (b[1] + eps)),
                       a2 = d2 * (1. + t / (b[2] + eps));
            auto const s_ = a0 + a1 + a2;
            return Betas_t{a0 / s_, a1 / s_, a2 / s_};
        };
        // left face of the cell: linear weights (5/16, 5/8, 1/16); right face: (1/16, 5/8, 5/16)
        auto const wl = [&](Betas_t const& b) { return zw(b, 5. / 16., 5. / 8., 1. / 16.); };
        auto const wr = [&](Betas_t const& b) { return zw(b, 1. / 16., 5. / 8., 5. / 16.); };
        std::fprintf(stderr,
                     "SSIPROBE t=%.8e stage=%ld dir=%d cell=%d,%d shared rhoL=%.5e rhoR=%.5e PL=%.5e "
                     "PR=%.5e own rhoL=%.5e rhoR=%.5e PL=%.5e PR=%.5e\n",
                     SsiProbe::time, SsiProbe::stage, static_cast<int>(direction), a[0], a[1],
                     st.first.rho,
                     st.second.rho, st.first.P, st.second.P, own.first.rho, own.second.rho,
                     own.first.P, own.second.P);
        auto const pr3 = [](char const* name, Betas_t const& b) {
            std::fprintf(stderr, " %s=%.4e,%.4e,%.4e", name, b[0], b[1], b[2]);
        };
        if (bp)
        {
            std::fprintf(stderr, "SSIPROBE  shared");
            pr3("beta", *bp);
            pr3("wLface", wl(*bp));
            pr3("wRface", wr(*bp));
            std::fprintf(stderr, "\n");
        }
        static char const* names[8] = {"rho", "P", "Bx", "By", "Bz", "Vx", "Vy", "Vz"};
        auto const vb = ssiVarBetas_<direction>(S, c);
        for (std::size_t v = 0; v < 8; ++v)
        {
            if (vb[v][0] < 0.)
                continue;
            std::fprintf(stderr, "SSIPROBE  var=%s", names[v]);
            pr3("nbeta", vb[v]);
            pr3("ownwL", wl(vb[v]));
            pr3("ownwR", wr(vb[v]));
            std::fprintf(stderr, "\n");
        }
        auto const stn = [&](char const* name, auto&& f) {
            auto const u = st5_<direction>(f, c);
            std::fprintf(stderr, "SSIPROBE  pv_%s=%.6e,%.6e,%.6e,%.6e,%.6e\n", name, u[0], u[1],
                         u[2], u[3], u[4]);
        };
        stn("rho", [&](auto const& i) { return S.rho(i); });
        stn("P", [&](auto const& i) { return S.P(i); });
        stn("Vn", [&](auto const& i) { return S.V(static_cast<Component>(direction))(i); });
        if constexpr (requires { S.troubled; })
            stn("troubled", [&](auto const& i) { return S.troubled(i); });
        if (fk.ssiAvg || fk.pos >= 2 || fk.faceAvg > 0)
        {
            stn("avgRho", [&](auto const& i) { return S.avgRho(i); });
            stn("avgP", [&](auto const& i) { return S.avgP(i); });
        }
    }

    // STUDY ONLY (exp/o4-ssi100): PHARE_SSI_MODE weights of the current cell (set by ladder_)
    struct SsiW
    {
        Betas_t wL{}, wR{};
        bool ownL = false, ownR = false;
        int leadL = -1, leadR = -1;
        double sumL = 1., sumR = 1.;
    };
    static inline SsiW const* curW_ = nullptr;

    // p = 1 Z weights of a variable from its normalised betas, floored at round-off (1e-28)
    static Betas_t zw1_(Betas_t b, double const d0, double const d1, double const d2,
                        double const floor_ = 1.e-28)
    {
        static constexpr double eps = 1.e-40;
        for (auto& x : b)
            x = std::max(x, floor_);
        auto const t  = std::abs(b[0] - b[2]);
        auto const a0 = d0 * (1. + t / (b[0] + eps)), a1 = d1 * (1. + t / (b[1] + eps)),
                   a2 = d2 * (1. + t / (b[2] + eps));
        auto const s_ = a0 + a1 + a2;
        return {a0 / s_, a1 / s_, a2 / s_};
    }

    // combine the variables' own weights for one face (linear weights d); returns false on a
    // min-weight conflict (the face then keeps each variable's own weights)
    static bool ssiCombine_(std::array<Betas_t, 8> const& vb, double const d0, double const d1,
                            double const d2, int const mode, Betas_t& w, int& lead, double& sum)
    {
        Betas_t const d{d0, d1, d2};
        lead = -1;
        sum  = 1.;
        double fl = 1.e-28; // PHARE_SSI_RELFLOOR: relative to the largest normalised beta
        if (auto const rf = FallbackKnobs::get().relFloor; rf > 0.)
        {
            double bmax = 0.;
            for (auto const& b : vb)
                for (auto x : b)
                    bmax = std::max(bmax, x);
            fl = std::max(fl, rf * bmax);
        }
        if (mode == 1) // leader: largest suppression 1 - min_k w_k / d_k
        {
            double best = -1.;
            for (std::size_t v = 0; v < 8; ++v)
            {
                if (vb[v][0] < 0.)
                    continue;
                auto const wv = zw1_(vb[v], d0, d1, d2, fl);
                double m      = 1e300, mx = 0.;
                for (std::size_t k = 0; k < 3; ++k)
                {
                    m  = std::min(m, wv[k] / d[k]);
                    mx = std::max(mx, wv[k]);
                }
                auto const sel = FallbackKnobs::get().lMeasMax ? mx : 1. - m;
                if (sel > best)
                {
                    best = sel;
                    w    = wv;
                    lead = static_cast<int>(v);
                }
            }
            return lead >= 0;
        }
        Betas_t m{1e300, 1e300, 1e300};
        for (std::size_t v = 0; v < 8; ++v)
        {
            if (vb[v][0] < 0.)
                continue;
            auto const wv = zw1_(vb[v], d0, d1, d2, fl);
            for (std::size_t k = 0; k < 3; ++k)
                m[k] = std::min(m[k], wv[k]);
        }
        sum = m[0] + m[1] + m[2];
        if (!(sum >= FallbackKnobs::get().mThr))
            return false;
        w = {m[0] / sum, m[1] / sum, m[2] / sum};
        return true;
    }

    template<auto direction>
    static SsiW ssiModeWeights_(auto const& S, Index_t const& c)
    {
        auto const& fk = FallbackKnobs::get();
        auto const vb  = ssiVarBetas_<direction>(S, c);
        SsiW sw;
        sw.ownL = !ssiCombine_(vb, 5. / 16., 5. / 8., 1. / 16., fk.ssiMode, sw.wL, sw.leadL, sw.sumL);
        sw.ownR = !ssiCombine_(vb, 1. / 16., 5. / 8., 5. / 16., fk.ssiMode, sw.wR, sw.leadR, sw.sumR);
        return sw;
    }

    // (left face, right face) values of cell c for one variable at the given rung
    template<auto direction>
    static std::pair<double, double> faces_(Rung const r, St5 const& pv, St5 const& av,
                                            Betas_t const* betas, auto&& baseFn)
    {
        switch (r)
        {
            case Rung::Base:
                if (betas && curW_) // STUDY ONLY (exp/o4-ssi100): PHARE_SSI_MODE weights
                {
                    if constexpr (requires { Reconstruction::leftFaceW(0., 0., 0., 0., 0., {}); })
                    {
                        std::pair<double, double> own{0., 0.};
                        if (curW_->ownL || curW_->ownR)
                            own = baseFn();
                        return {curW_->ownL ? own.first
                                            : Reconstruction::leftFaceW(pv[0], pv[1], pv[2], pv[3],
                                                                        pv[4], curW_->wL),
                                curW_->ownR ? own.second
                                            : Reconstruction::rightFaceW(pv[0], pv[1], pv[2],
                                                                         pv[3], pv[4], curW_->wR)};
                    }
                    else
                        throw std::runtime_error("PHARE_SSI_MODE: WENOZ only");
                }
                if (betas)
                {
                    if constexpr (requires {
                                      Reconstruction::leftFaceShared(0., 0., 0., 0., 0., *betas);
                                  })
                        return {Reconstruction::leftFaceShared(pv[0], pv[1], pv[2], pv[3], pv[4],
                                                               *betas),
                                Reconstruction::rightFaceShared(pv[0], pv[1], pv[2], pv[3], pv[4],
                                                                *betas)};
                    else
                        throw std::runtime_error("PHARE_FB_SSI: WENOZ only");
                }
                return baseFn();
            case Rung::VanLeerPV: {
                auto const h = vanLeerHalfSlope(pv[1], pv[2], pv[3]);
                return {pv[2] - h, pv[2] + h};
            }
            case Rung::FirstPV: return {pv[2], pv[2]};
            case Rung::AvgWENO: {
                auto const b = Avg_t::compute_IS(av[0], av[1], av[2], av[3], av[4]);
                return {Avg_t::leftFaceShared(av[0], av[1], av[2], av[3], av[4], b),
                        Avg_t::rightFaceShared(av[0], av[1], av[2], av[3], av[4], b)};
            }
            case Rung::VanLeerAvg: {
                auto const h = vanLeerHalfSlope(av[1], av[2], av[3]);
                return {av[2] - h, av[2] + h};
            }
            case Rung::FirstAvg: return {av[2], av[2]};
        }
        return {pv[2], pv[2]};
    }

    // both face states of cell c along direction at rung r
    template<auto direction>
    static auto cellFaceStates_(auto const& S, Index_t const& c, Rung const r,
                                Betas_t const* betas)
    {
        using Float     = double;
        auto const next = GridLayout::template next<direction>(c);
        bool const avg  = r == Rung::AvgWENO || r == Rung::VanLeerAvg || r == Rung::FirstAvg;

        auto const scalar = [&](auto const& Fpv, auto const& Favg, bool const own = false) {
            auto const pv = st5_<direction>([&](auto const& i) { return Fpv(i); }, c);
            St5 av{};
            if (avg)
                av = st5_<direction>([&](auto const& i) { return Favg(i); }, c);
            return faces_<direction>(r, pv, av, own ? nullptr : betas, [&]() {
                return std::pair<double, double>{
                    Reconstruction::template reconstruct<direction>(Fpv, c).second,
                    Reconstruction::template reconstruct<direction>(Fpv, next).first};
            });
        };
        auto const& fk_ = FallbackKnobs::get(); // STUDY ONLY (exp/o4-ssi100): PHARE_SSI_OWN
        auto const rho  = scalar(S.rho, S.avgRho, fk_.ownRho);
        auto const vx  = scalar(S.V(Component::X), S.avgV(Component::X));
        auto const vy  = scalar(S.V(Component::Y), S.avgV(Component::Y));
        auto const vz  = scalar(S.V(Component::Z), S.avgV(Component::Z));
        auto const P   = scalar(S.P, S.avgP, fk_.ownP);

        constexpr auto tr = transverseDirs_<direction>();
        auto const rB     = FallbackKnobs::get().hydroMode ? Rung::Base : r;
        bool const avgB   = rB == Rung::AvgWENO || rB == Rung::VanLeerAvg || rB == Rung::FirstAvg;
        auto const bt     = [&]<auto t>() {
            constexpr auto comp = static_cast<Component>(t);
            constexpr auto src  = faceQuantity<t>();
            auto const& Fpv     = S.B(comp);
            auto const& Favg    = S.avgB(comp);
            auto const pv       = st5_<direction>(
                [&](auto const& i) {
                    return GridLayout::template project<src, Scalar::rho,
                                                              Reconstruction::projectionOrder>(Fpv, i);
                },
                c);
            St5 av{};
            if (avgB)
                av = st5_<direction>(
                    [&](auto const& i) {
                        return GridLayout::template project<src, Scalar::rho, 2>(Favg, i);
                    },
                    c);
            return faces_<direction>(rB, pv, av, betas, [&]() {
                return std::pair<double, double>{
                    Reconstruction::template center_reconstruct<direction, src, Scalar::rho>(Fpv, c)
                        .second,
                    Reconstruction::template center_reconstruct<direction, src, Scalar::rho>(Fpv,
                                                                                             next)
                        .first};
            });
        };
        auto const bt0 = bt.template operator()<tr[0]>();
        auto const bt1 = bt.template operator()<tr[1]>();

        auto const& Bn = S.B(static_cast<Component>(direction));
        PerIndexVector<Float> BL, BR;
        BL(direction) = Bn(c);
        BR(direction) = Bn(next);
        BL(tr[0])     = bt0.first;
        BR(tr[0])     = bt0.second;
        BL(tr[1])     = bt1.first;
        BR(tr[1])     = bt1.second;

        PerIndex<Float> uL{rho.first, {vx.first, vy.first, vz.first}, BL, P.first};
        PerIndex<Float> uR{rho.second, {vx.second, vy.second, vz.second}, BR, P.second};
        return std::make_pair(uL, uR);
    }

    // STUDY ONLY (exp/o4-ssi100): PHARE_SSI_WATCH print for one cell and direction
    template<auto direction>
    static void ssiWatch_(auto const& S, Index_t const& c, auto const& st, SsiW const* sw)
    {
        if constexpr (!requires { Reconstruction::leftFaceW(0., 0., 0., 0., 0., {}); })
            return;
        else
        {
        auto const& fk = FallbackKnobs::get();
        if (static_cast<int>(direction) != fk.watchDir || SsiProbe::time < fk.watchT0
            || SsiProbe::time > fk.watchT1)
            return;
        int a[3]{0, 0, 0};
        for (std::size_t d = 0; d < GridLayout::dimension; ++d)
            a[d] = static_cast<int>(c[d]) - SsiProbe::physLo[d] + SsiProbe::amrLo[d];
        if (a[0] != fk.watchI || a[1] != fk.watchJ)
            return;
        static char const* names[8] = {"rho", "P", "Bx", "By", "Bz", "Vx", "Vy", "Vz"};
        auto const pP = st5_<direction>([&](auto const& i) { return S.P(i); }, c);
        auto const pR = st5_<direction>([&](auto const& i) { return S.rho(i); }, c);
        auto const vb = ssiVarBetas_<direction>(S, c);
        auto const mb = ssiBetas_<direction>(S, c);
        auto const wPort = zw1_(mb, 5. / 16., 5. / 8., 1. / 16.);
        auto const wOwnP = zw1_(vb[1], 5. / 16., 5. / 8., 1. / 16.);
        auto const port  = Reconstruction::leftFaceW(pP[0], pP[1], pP[2], pP[3], pP[4], wPort);
        auto const ownP  = Reconstruction::leftFaceW(pP[0], pP[1], pP[2], pP[3], pP[4], wOwnP);
        std::fprintf(stderr,
                     "SSIWATCH t=%.8e stage=%ld cell=%d,%d dir=%d mode=%d leadL=%s ownL=%d sumL=%.4e "
                     "wL=%.4e,%.4e,%.4e PL_mode=%.6e PL_port=%.6e PL_own=%.6e rhoL_mode=%.6e "
                     "wPort=%.4e,%.4e,%.4e wOwnP=%.4e,%.4e,%.4e leadR=%s PR_mode=%.6e "
                     "pvP=%.4e,%.4e,%.4e,%.4e,%.4e pvRho=%.4e,%.4e,%.4e,%.4e,%.4e\n",
                     SsiProbe::time, SsiProbe::stage, a[0], a[1], fk.watchDir, fk.ssiMode,
                     sw && sw->leadL >= 0 ? names[sw->leadL] : "-", sw ? int(sw->ownL) : -1,
                     sw ? sw->sumL : -1., sw ? sw->wL[0] : -1., sw ? sw->wL[1] : -1.,
                     sw ? sw->wL[2] : -1., st.first.P, port, ownP, st.first.rho, wPort[0],
                     wPort[1], wPort[2], wOwnP[0], wOwnP[1], wOwnP[2],
                     sw && sw->leadR >= 0 ? names[sw->leadR] : "-", st.second.P, pP[0], pP[1],
                     pP[2], pP[3], pP[4], pR[0], pR[1], pR[2], pR[3], pR[4]);
        // each variable's own left-face weights with the floor the mode uses
        double bmax = 0.;
        for (auto const& b : vb)
            for (auto x : b)
                bmax = std::max(bmax, x);
        auto const fl = std::max(1.e-28, fk.relFloor * bmax);
        std::fprintf(stderr, "SSIWATCHV t=%.8e cell=%d,%d floor=%.3e", SsiProbe::time, a[0], a[1], fl);
        for (std::size_t v = 0; v < 8; ++v)
            if (vb[v][0] >= 0.)
            {
                auto const w = zw1_(vb[v], 5. / 16., 5. / 8., 1. / 16., fl);
                std::fprintf(stderr, " %s=%.4e,%.4e,%.4e|nb=%.3e,%.3e,%.3e", names[v], w[0], w[1],
                             w[2], vb[v][0], vb[v][1], vb[v][2]);
            }
        std::fprintf(stderr, "\n");
        }
    }

    template<auto direction>
    static auto ladder_(auto const& S, Index_t const& c)
    {
        auto const& fk = FallbackKnobs::get();
        std::array<Rung, 5> rungs{};
        std::size_t n = 0;
        bool const rom = fk.rom() && romOf_<direction>(S, c) < 0.5;
        if (fk.faceAvg > 0 && S.troubled(c) > 0.) // user idea (d), a priori
        {
            if (fk.faceAvg == 1)
                rungs[n++] = Rung::AvgWENO;
            rungs[n++] = Rung::VanLeerAvg;
            rungs[n++] = Rung::FirstAvg;
        }
        else
            rungs[n++] = rom ? Rung::VanLeerPV : Rung::Base;
        if (rungs[0] == Rung::AvgWENO || rungs[0] == Rung::VanLeerAvg)
        {
        }
        else if (fk.pos == 1)
        {
            if (!rom)
                rungs[n++] = Rung::VanLeerPV;
            rungs[n++] = Rung::FirstPV;
        }
        else if (fk.pos >= 2)
        {
            rungs[n++] = Rung::AvgWENO;
            rungs[n++] = Rung::VanLeerAvg;
            rungs[n++] = Rung::FirstAvg;
        }
        Betas_t betas;
        if (fk.ssi && !rom)
            betas = ssiBetas_<direction>(S, c);
        Betas_t const* bp = (fk.ssi && !rom) ? &betas : nullptr;

        auto rungField = [&]() -> auto& {
            if constexpr (direction == Direction::X)
                return const_cast<std::decay_t<decltype(S.rungX)>&>(S.rungX);
            else if constexpr (direction == Direction::Y)
                return const_cast<std::decay_t<decltype(S.rungY)>&>(S.rungY);
            else
                return const_cast<std::decay_t<decltype(S.rungZ)>&>(S.rungZ);
        };
        auto const ok = [](auto const& st) {
            return st.first.rho > 0. && st.first.P > 0. && st.second.rho > 0. && st.second.P > 0.;
        };
        SsiW sw;
        if (bp && fk.ssiMode > 0) // STUDY ONLY (exp/o4-ssi100)
        {
            sw    = ssiModeWeights_<direction>(S, c);
            curW_ = &sw;
            if (fk.report)
            {
                for (auto const [ld, own, sm] :
                     {std::tuple{sw.leadL, sw.ownL, sw.sumL}, std::tuple{sw.leadR, sw.ownR, sw.sumR}})
                {
                    ++FallbackCounters::modeFaces;
                    if (fk.ssiMode == 1 && ld >= 0)
                        ++FallbackCounters::lead[ld];
                    if (fk.ssiMode == 2)
                    {
                        FallbackCounters::conflict += own;
                        ++FallbackCounters::msum[sm < .01 ? 0 : sm < .05 ? 1 : sm < .1 ? 2 : sm < .2 ? 3 : 4];
                    }
                }
            }
        }
        auto st      = cellFaceStates_<direction>(S, c, rungs[0], bp);
        if (fk.watch && bp)
            ssiWatch_<direction>(S, c, st, curW_);
        curW_ = nullptr;
        if (fk.probe > 0 && !ok(st))
            ssiProbe_<direction>(S, c, st, bp);
        auto const undershoot = [&](auto const& s_) { // FIX=3: below both cells adjacent to a face
            auto const m1 = GridLayout::template previous<direction>(c);
            auto const p1 = GridLayout::template next<direction>(c);
            return s_.first.P < std::min(S.P(m1), S.P(c)) || s_.second.P < std::min(S.P(c), S.P(p1))
                   || s_.first.rho < std::min(S.rho(m1), S.rho(c))
                   || s_.second.rho < std::min(S.rho(c), S.rho(p1));
        };
        if (bp && fk.ssiFix > 0 && (!ok(st) || (fk.ssiFix == 3 && undershoot(st))))
        {
            auto const own = cellFaceStates_<direction>(S, c, rungs[0], nullptr);
            if (fk.ssiFix == 1)
                st = own;
            else
            {
                st.first.rho  = own.first.rho;
                st.first.P    = own.first.P;
                st.second.rho = own.second.rho;
                st.second.P   = own.second.P;
            }
            ++FallbackCounters::ssiFix;
            if (fk.probe > 0 && !ok(st))
                ssiProbe_<direction>(S, c, st, bp, true);
        }
        std::size_t i = 1;
        for (; i < n && !ok(st); ++i)
            st = cellFaceStates_<direction>(S, c, rungs[i], bp);
        if (fk.emf) // STUDY ONLY: what the EMF reconstruction along this direction must follow
        {
            auto const used = rungs[i - 1];
            rungField()(c)  = (used == Rung::FirstPV || used == Rung::FirstAvg) ? 2.
                              : (used == Rung::VanLeerPV || used == Rung::VanLeerAvg) ? 1.
                                                                                       : 0.;
        }
        if (fk.report && i > 1) // rung i-1 was used (counted once per face side)
            (i == 2 ? FallbackCounters::faceRung1
                    : (i == 3 ? FallbackCounters::faceRung2 : FallbackCounters::faceRung3))++;
        return st;
    }

    template<auto direction, typename State>
    static auto fbReconstruct_(State const& S, Index_t const& index)
    {
        auto const m1 = GridLayout::template previous<direction>(index);
        auto const L  = ladder_<direction>(S, m1);
        auto const R  = ladder_<direction>(S, index);
        return std::make_pair(L.second, R.first);
    }
    // ---------------- end STUDY ONLY ----------------

    // The normal direction for B is already face centered, so we only reconstruct the transverse
    template<auto direction, typename VecField>
    static auto transverse_reconstruct(VecField const& B, MeshIndex<VecField::dimension> index,
                                       bool const avgL, bool const avgR)
    {
        auto constexpr transverse = []() {
            if constexpr (direction == Direction::X)
                return std::array{Direction::Y, Direction::Z};
            else if constexpr (direction == Direction::Y)
                return std::array{Direction::X, Direction::Z};
            else
                return std::array{Direction::X, Direction::Y};
        }();
        auto const Bn  = B(static_cast<Component>(direction));
        auto const Bt0 = B(static_cast<Component>(transverse[0]));
        auto const Bt1 = B(static_cast<Component>(transverse[1]));
        auto [Bt0L, Bt0R] = Reconstruction::template center_reconstruct<
            direction, Reconstructor::template faceQuantity<transverse[0]>(), Scalar::rho>(
            Bt0, index, avgL, avgR);
        auto [Bt1L, Bt1R] = Reconstruction::template center_reconstruct<
            direction, Reconstructor::template faceQuantity<transverse[1]>(), Scalar::rho>(
            Bt1, index, avgL, avgR);
        PerIndexVector<typename VecField::value_type> BL, BR;
        BL(direction)     = Bn(index);
        BR(direction)     = Bn(index);
        BL(transverse[0]) = Bt0L;
        BR(transverse[0]) = Bt0R;
        BL(transverse[1]) = Bt1L;
        BR(transverse[1]) = Bt1R;
        return std::make_pair(BL, BR);
    }

    template<auto direction, typename VecField>
    static auto transverse_reconstruct(VecField const& B, MeshIndex<VecField::dimension> index)
    {
        auto constexpr transverse = []() { // probably should be a util function somewhere
            if constexpr (direction == Direction::X)
                return std::array{Direction::Y, Direction::Z};
            else if constexpr (direction == Direction::Y)
                return std::array{Direction::X, Direction::Z};
            else if constexpr (direction == Direction::Z)
                return std::array{Direction::X, Direction::Y};
        }();


        auto const Bn  = B(static_cast<Component>(direction));
        auto const Bt0 = B(static_cast<Component>(transverse[0]));
        auto const Bt1 = B(static_cast<Component>(transverse[1]));

        auto [Bt0L, Bt0R] = Reconstruction::template center_reconstruct<
            direction, Reconstructor::template faceQuantity<transverse[0]>(), Scalar::rho>(Bt0,
                                                                                           index);
        auto [Bt1L, Bt1R] = Reconstruction::template center_reconstruct<
            direction, Reconstructor::template faceQuantity<transverse[1]>(), Scalar::rho>(Bt1,
                                                                                           index);

        PerIndexVector<typename VecField::value_type> BL, BR;
        BL(direction)     = Bn(index);
        BR(direction)     = Bn(index);
        BL(transverse[0]) = Bt0L;
        BR(transverse[0]) = Bt0R;
        BL(transverse[1]) = Bt1L;
        BR(transverse[1]) = Bt1R;

        return std::make_pair(BL, BR);
    }
};
} // namespace PHARE::core

#endif
