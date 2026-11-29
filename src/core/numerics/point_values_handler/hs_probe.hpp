#ifndef PHARE_CORE_NUMERICS_HS_PROBE_HPP
#define PHARE_CORE_NUMERICS_HS_PROBE_HPP

// Study instrumentation of branch exp/o4-hydroskip (never for a PR): environment knobs of the
// flux-averaging skip, per-stage minima on stderr, raw dumps of the stage fields.
//   HS_SKIP_MASK   fluxes that skip their face averaging on a troubled face: 1 rho, 2 rhoV, 4 Etot
//   HS_SKIP_FACES  0: a face with one troubled cell skips, 1: both cells must be troubled
//   HS_SPLIT       1: the magnetic part of the Etot flux is averaged even on a skipping face,
//                  2: the magnetic part of the rhoV flux, 3: both
//   HS_HYDRO_LIMB  1: the Hydro form also limits the face B conversion
//   HS_REPORT      1: one line per patch and per stage with the minima
//   HS_DUMP_FROM, HS_DUMP_TO, HS_DUMP_DIR   dump every field of the flux calls in this range

#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/utilities/index/index.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

namespace PHARE::core
{
struct HsMin
{
    double v = std::numeric_limits<double>::infinity();
    std::array<long, 3> at{-1, -1, -1}, nanAt{-1, -1, -1};
    double flag = -1;
    int dir     = -1;
    long nbad   = 0;

    void see(double const x, std::array<long, 3> const& where, double const f = -1,
             int const d = -1)
    {
        if (std::isnan(x))
        {
            if (nbad++ == 0)
                nanAt = where;
        }
        else if (x < v)
        {
            v    = x;
            at   = where;
            flag = f;
            dir  = d;
        }
    }

    std::string str() const
    {
        char buf[200];
        std::snprintf(buf, sizeof(buf), "%.6e@(%ld,%ld)f%g d%d nan=%ld@(%ld,%ld)", v, at[0], at[1],
                      flag, dir, nbad, nanAt[0], nanAt[1]);
        return buf;
    }
};

struct HsProbe
{
    static long envl(char const* name, long const fallback)
    {
        auto const e = std::getenv(name);
        return e ? std::atol(e) : fallback;
    }

    long skipMask = envl("HS_SKIP_MASK", 7);
    long faceMode = envl("HS_SKIP_FACES", 0);
    long split    = envl("HS_SPLIT", 0);
    long limB     = envl("HS_HYDRO_LIMB", 0);
    long report   = envl("HS_REPORT", 0);
    long dumpFrom = envl("HS_DUMP_FROM", -1);
    long dumpTo   = envl("HS_DUMP_TO", -1);
    std::string dir{std::getenv("HS_DUMP_DIR") ? std::getenv("HS_DUMP_DIR") : "."};

    long call = -1;
    int level = 0;
    HsMin pavg, faceP, faceRho;

    bool dumping() const { return dumpFrom >= 0 && call >= dumpFrom && call <= dumpTo; }
    bool active() const { return report > 0 || dumping(); }

    void nextCall(int const lvl)
    {
        ++call;
        level = lvl;
        pavg = faceP = faceRho = HsMin{};
    }
};

inline HsProbe hsProbe;


template<typename GridLayout>
std::array<long, 3> hsOffset(GridLayout const& layout)
{
    std::array<long, 3> off{0, 0, 0};
    auto const start
        = static_cast<long>(layout.physicalStartIndex(QtyCentering::dual, Direction::X));
    for (std::size_t d = 0; d < GridLayout::dimension; ++d)
        off[d] = static_cast<long>(layout.AMRBox().lower[d]) - start;
    return off;
}

template<typename GridLayout>
std::array<long, 3> hsAMR(GridLayout const& layout, MeshIndex<GridLayout::dimension> const& idx)
{
    auto a = hsOffset(layout);
    for (std::size_t d = 0; d < GridLayout::dimension; ++d)
        a[d] += static_cast<long>(idx[d]);
    return a;
}

// raw dump: 4 int64 (nx, ny, AMR index of local 0 in x, in y), then the doubles, C order
template<typename GridLayout, typename Field>
void hsDump(GridLayout const& layout, Field const& f, std::string const& name)
{
    if (!hsProbe.dumping())
        return;
    auto const off   = hsOffset(layout);
    auto const shape = f.shape();
    char path[512];
    std::snprintf(path, sizeof(path), "%s/c%05ld_L%d_%s_%d_%d.bin", hsProbe.dir.c_str(),
                  hsProbe.call, hsProbe.level, name.c_str(),
                  static_cast<int>(layout.AMRBox().lower[0]),
                  GridLayout::dimension > 1 ? static_cast<int>(layout.AMRBox().lower[1]) : 0);
    auto* fp = std::fopen(path, "wb");
    if (!fp)
        return;
    long long const header[4]
        = {static_cast<long long>(shape[0]),
           GridLayout::dimension > 1 ? static_cast<long long>(shape[1]) : 1, off[0], off[1]};
    std::fwrite(header, sizeof(long long), 4, fp);
    std::fwrite(f.data(), sizeof(double), f.size(), fp);
    std::fclose(fp);
}

template<typename GridLayout, typename VecField>
void hsDumpVec(GridLayout const& layout, VecField const& v, std::string const& name)
{
    hsDump(layout, v(Component::X), name + "x");
    hsDump(layout, v(Component::Y), name + "y");
    hsDump(layout, v(Component::Z), name + "z");
}

// after the point-value primitives are made
template<typename GridLayout>
void hsCellReport(GridLayout const& layout, auto const& pv, auto const& state, bool const hydro)
{
    auto& hs = hsProbe;
    if (!hs.active())
        return;

    if (hs.report)
    {
        HsMin rho, p, eh, rhoavg;
        long flagged = 0, cells = 0;
        layout.evalOnBox(pv.rho, [&](auto&... args) mutable {
            MeshIndex<GridLayout::dimension> const i{args...};
            auto const a  = hsAMR(layout, i);
            auto const fl = pv.troubled(i);
            rho.see(pv.rho(i), a, fl);
            p.see(pv.P(i), a, fl);
            rhoavg.see(state.rho(i), a, fl);
            if (hydro)
                eh.see(pv.hydroEnergy(i), a, fl);
            ++cells;
            if (fl > 0.)
                ++flagged;
        });
        std::fprintf(stderr,
                     "HSC c=%ld L%d patch=%d flagged=%ld/%ld pavg=%s | rhoavg=%s | rho_pv=%s | "
                     "p_pv=%s | eh=%s\n",
                     hs.call, hs.level, static_cast<int>(layout.AMRBox().lower[0]), flagged, cells,
                     hs.pavg.str().c_str(), rhoavg.str().c_str(), rho.str().c_str(),
                     p.str().c_str(), eh.str().c_str());
    }

    hsDump(layout, state.rho, "a_rho");
    hsDumpVec(layout, state.rhoV, "a_rhoV");
    hsDump(layout, state.Etot, "a_Etot");
    hsDumpVec(layout, state.B, "a_B");
    hsDump(layout, pv.rho, "p_rho");
    hsDumpVec(layout, pv.rhoV, "p_rhoV");
    hsDump(layout, pv.Etot, "p_Etot");
    hsDumpVec(layout, pv.B, "p_B");
    hsDumpVec(layout, pv.V, "p_V");
    hsDump(layout, pv.P, "p_P");
    hsDump(layout, pv.troubled, "troubled");
    hsDump(layout, pv.magneticEnergy, "m");
    hsDump(layout, pv.hydroEnergy, "eh");
}

} // namespace PHARE::core

#endif
