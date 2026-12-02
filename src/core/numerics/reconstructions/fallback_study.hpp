#ifndef PHARE_CORE_NUMERICS_RECONSTRUCTIONS_FALLBACK_STUDY_HPP
#define PHARE_CORE_NUMERICS_RECONSTRUCTIONS_FALLBACK_STUDY_HPP

// STUDY ONLY (exp/o4-fallback): environment knobs for the oscillation / robustness fallbacks of the
// fourth-order scheme. All off by default: the code paths below are then never taken.
//
//  PHARE_FB_SSI=1        shared smoothness indicators on the Godunov face reconstruction (WENOZ
//                        only): per cell, betas of rho, P, Bx, By, Bz (B projected to the centre),
//                        each divided by an energy scale summed over the stencil (rho^2, p^2,
//                        |B|^2 + 2p), shared beta = max, floored at 1e-28, Z weights p = 1
//                        (feat/mhd-ssi design, on point values here)
//  PHARE_FB_SSI_UCT=1    the same betas for the 2D Ez edge reconstructions (face quantities: mean
//  of
//                        the betas of the two cells sharing the face)
//  PHARE_FB_POS=1        a posteriori face ladder (Verma et al. 2019, 5.2.1), per cell and
//  direction:
//                        if rho or P <= 0 on either face of the cell, its two face states are
//                        recomputed by van Leer on the point values, then first order
//  PHARE_FB_POS=2        the same ladder with a first rung "face average as point value"
//  (Verma 5.2.2
//                        at the face, user idea d): average-coefficient WENOZ on the cell AVERAGES,
//                        then van Leer on the averages, then the averages (first order)
//  PHARE_FB_POS=3        as 2, the average P of the rungs from the hydrodynamic energy e_h (hydro form)
//  PHARE_FB_FACEAVG=1    user idea (d), a priori: a troubled cell's face states start at the face-average
//                        rung (average-coefficient WENOZ on the averages, P from e_h), then van Leer and
//                        first order on the averages; use with PHARE_RIP_NOCONV=1 (point values unlimited)
//  PHARE_FB_FACEAVG=2    the same, starting at van Leer on the averages
//  PHARE_FB_HYDRO=1      version (2): every fallback (ladders, FACEAVG, ROM) replaces rho, V, P face states
//                        only; transverse B face states stay at the base reconstruction, the B face
//                        conversion and the EMF are never lowered
//  PHARE_FB_EMF=1        version (1), with the paper: the 2D Ez edge reconstruction of face quantities
//                        along t is van Leer (first order) where either cell of the face used a van Leer
//                        (first-order) rung along t in the Godunov sweep
//  PHARE_FB_CELLPOS=1    a posteriori cell check: a cell whose point-value rho or P <= 0 is flagged
//                        troubled for this stage and converted again (point value := average)
//  PHARE_FB_NODETECT=1   the detector flags nothing (machinery of the limiter on, no a priori flag)
//  PHARE_FB_ROM=<eta>    a priori reconstruction order map (Verma 5.3), per cell and direction n:
//                        s_n = |p_{+1} - p_{-1}| / p from the averages; s_n > eta -> ROM_n = 0:
//                        the second difference along n is dropped from the cell conversion, the
//                        cell's face states along n are van Leer, the face B conversion and the
//                        face flux averaging drop the transverse term t where min ROM_t of the two
//                        cells is 0, the 2D Ez reconstruction along t uses van Leer there
//  PHARE_FB_REPORT=1     per-stage count of the cells a fallback acted on (stderr, rank 0)
//
// STUDY ONLY (exp/o4-ssi100), on top of PHARE_FB_SSI:
//  PHARE_SSI_PROBE=<n>   print (stderr) the first n cell faces per rank whose rho or P <= 0 with the
//                        base reconstruction: shared vs own weights, per-variable betas, stencils.
//                        Also turns the fallback path on without SSI (own weights): probe only.
//  PHARE_SSI_BPROJ=2|4   order of the face->centre B projection inside the SSI betas (default 4)
//  PHARE_SSI_AVG=1       SSI betas from the cell AVERAGES (rho, P of the averages, face-average B)
//  PHARE_SSI_VARS=<set>  variables entering the max: any of r p b v (default rpb)
//  PHARE_SSI_ZP=<p>      WENO-Z exponent of the shared weights (default 1)
//  PHARE_SSI_FIX=1       a posteriori: a cell whose shared-weight face states have rho or P <= 0 takes
//                        its own (per-variable) weights for all its face states (shared -> own)
//  PHARE_SSI_FIX=2       the same, only rho and P switch to their own weights (V, B stay shared)
//  PHARE_SSI_FIX=3       as 2, triggered when a shared rho or P face value of the cell is below both cell
//                        point values adjacent to that face (a new undershoot), not only when <= 0
//  PHARE_SSI_MODE=L|M    how the shared weights are built (default: max of the betas, the port):
//                        L "leader": per face, each variable's own Z weights from its normalised betas
//                          (floored at 1e-28, so a round-off-level variable has linear weights); the
//                          variable with the largest suppression 1 - min_k w_k/d_k leads; all variables
//                          take its weights
//                        M "min-weight": w_k = min over variables of w_k^v, renormalised; if that sum is
//                          below PHARE_SSI_MTHR (default 0.1), every variable takes its own weights there
//  PHARE_SSI_LMEAS=max   L: selectivity = max_k w_k instead of 1 - min_k w_k/d_k
//  PHARE_SSI_RELFLOOR=<delta>  L/M: each variable's normalised betas are floored at
//                        max(1e-28, delta * the largest normalised beta of all variables of the cell /
//                        face), so a variable with a small-amplitude feature cannot look selective
//                        (Z weights are scale-free); default 0 = round-off floor only
//  PHARE_SSI_WATCH=i,j,dir,t0,t1  print the weights and P / rho face values (mode, max-betas port, own)
//                        of AMR cell (i,j) along dir (0 x, 1 y) for stage times in [t0, t1]
//  PHARE_SSI_OWN=p|rp    a priori: P (p) or rho and P (rp) always reconstructed with their own weights;
//                        their betas still enter the shared max of the other variables

#include <atomic>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <string>

namespace PHARE::core
{
struct FallbackKnobs
{
    bool ssi = false, ssiUct = false, nodetect = false, cellPos = false, report = false;
    bool hydroMode = false; // PHARE_FB_HYDRO=1: fallbacks act on rho, V, P only (B face states, EMF untouched)
    bool emf       = false; // PHARE_FB_EMF=1: lower the face->edge EMF reconstruction where the cells fell back
    int faceAvg    = 0;     // PHARE_FB_FACEAVG=1|2: see below
    bool romNoSkip = false; // PHARE_FB_ROM_NOSKIP=1: the ROM leaves the face flux averaging alone
    int pos       = 0;
    double romEta = 0.; // 0 = off
    bool any      = false;

    // STUDY ONLY (exp/o4-ssi100)
    int probe = 0, ssiBproj = 4, ssiZp = 1, ssiFix = 0;
    bool ssiAvg = false, ownP = false, ownRho = false;
    int ssiMode = 0; // 0 max betas (port), 1 leader, 2 min-weight
    double mThr = 0.1, relFloor = 0.;
    bool lMeasMax = false;
    bool watch = false;
    int watchI = 0, watchJ = 0, watchDir = 0;
    double watchT0 = 0., watchT1 = 0.;
    bool ssiR = true, ssiP = true, ssiB = true, ssiV = false;

    bool rom() const { return romEta > 0.; }

    static FallbackKnobs const& get()
    {
        static FallbackKnobs const knobs = [] {
            auto const val = [](char const* name) -> std::string {
                auto const* v = std::getenv(name);
                return v ? std::string{v} : std::string{};
            };
            FallbackKnobs k;
            k.ssi      = val("PHARE_FB_SSI") == "1";
            k.ssiUct   = val("PHARE_FB_SSI_UCT") == "1";
            k.nodetect = val("PHARE_FB_NODETECT") == "1";
            k.cellPos  = val("PHARE_FB_CELLPOS") == "1";
            k.report   = val("PHARE_FB_REPORT") == "1";
            k.romNoSkip = val("PHARE_FB_ROM_NOSKIP") == "1";
            k.hydroMode = val("PHARE_FB_HYDRO") == "1";
            k.emf       = val("PHARE_FB_EMF") == "1";
            if (auto const f = val("PHARE_FB_FACEAVG"); !f.empty())
                k.faceAvg = std::stoi(f);
            if (auto const p = val("PHARE_FB_POS"); !p.empty())
                k.pos = std::stoi(p);
            if (auto const r = val("PHARE_FB_ROM"); !r.empty())
                k.romEta = std::stod(r);
            if (auto const v = val("PHARE_SSI_PROBE"); !v.empty())
                k.probe = std::stoi(v);
            if (auto const v = val("PHARE_SSI_BPROJ"); !v.empty())
                k.ssiBproj = std::stoi(v);
            if (auto const v = val("PHARE_SSI_ZP"); !v.empty())
                k.ssiZp = std::stoi(v);
            k.ssiAvg = val("PHARE_SSI_AVG") == "1";
            if (auto const v = val("PHARE_SSI_MODE"); !v.empty())
                k.ssiMode = v == "L" ? 1 : (v == "M" ? 2 : 0);
            k.lMeasMax = val("PHARE_SSI_LMEAS") == "max";
            if (auto const v = val("PHARE_SSI_RELFLOOR"); !v.empty())
                k.relFloor = std::stod(v);
            if (auto const v = val("PHARE_SSI_MTHR"); !v.empty())
                k.mThr = std::stod(v);
            if (auto const v = val("PHARE_SSI_WATCH"); !v.empty())
            {
                k.watch = std::sscanf(v.c_str(), "%d,%d,%d,%lf,%lf", &k.watchI, &k.watchJ,
                                      &k.watchDir, &k.watchT0, &k.watchT1)
                          == 5;
            }
            if (auto const v = val("PHARE_SSI_OWN"); !v.empty())
            {
                k.ownP   = v.find('p') != std::string::npos;
                k.ownRho = v.find('r') != std::string::npos;
            }
            if (auto const v = val("PHARE_SSI_FIX"); !v.empty())
                k.ssiFix = std::stoi(v);
            if (auto const v = val("PHARE_SSI_VARS"); !v.empty())
            {
                k.ssiR = v.find('r') != std::string::npos;
                k.ssiP = v.find('p') != std::string::npos;
                k.ssiB = v.find('b') != std::string::npos;
                k.ssiV = v.find('v') != std::string::npos;
            }
            k.any = k.ssi || k.pos > 0 || k.rom() || k.faceAvg > 0 || k.probe > 0;
            return k;
        }();
        return knobs;
    }
};

// counters of the a posteriori / a priori fallbacks (study report only)
struct FallbackCounters
{
    static inline std::atomic<long> faceRung1{0}, faceRung2{0}, faceRung3{0}, romCells{0},
        cellPos{0}, flagged{0}, cells{0}, ssiFix{0};
    // exp/o4-ssi100 modes: faces per leading variable (rho P Bx By Bz Vx Vy Vz), faces in conflict
    // (min-weight), faces with sum of min weights in [0,.01) [.01,.05) [.05,.1) [.1,.2) [.2,1]
    static inline std::atomic<long> lead[8]{}, conflict{0}, msum[5]{}, modeFaces{0};
};

// STUDY ONLY (exp/o4-ssi100): where the probe is (stage time, AMR offset of the current patch)
struct SsiProbe
{
    static inline double time = -1.;
    static inline int amrLo[3]{0, 0, 0}, physLo[3]{0, 0, 0};
    static inline int printed = 0, printedFix = 0;
    static inline long stage   = 0; // conversions so far on this rank (all levels)
};

inline double vanLeerHalfSlope(double const um, double const u, double const up)
{
    // Verma et al. 2019 eq 55: max((up - u)(u - um), 0) / (up - um), the half van Leer slope
    auto const dl = u - um;
    auto const dr = up - u;
    auto const pr = dl * dr;
    return pr > 0. ? pr / (dr + dl) : 0.;
}

} // namespace PHARE::core

#endif
