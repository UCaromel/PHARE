#include "phare_mpi.hpp"

#include "tests/simulator/per_test.hpp"

#include "amr/messengers/mhd_hybrid_spawn_patch_strategy.hpp"
#include "amr/messengers/ion_pressure_refine_patch_strategy.hpp"
#include "amr/data/field/refine/sweep_field_refiner.hpp"

#include <SAMRAI/hier/Box.h>

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <random>

/*
 * The Etot1 of the fine cells rebuilt from the refined ion pressure Pi = P - Pe
 * (IonPressureRefiner), with the equation of state and electron closure of the particle spawn:
 * three by three coarse cells, the fine cells of the middle one filled.
 */

using Params    = SimulatorTestParam<SimOpts{2, 1, 4, MHDOpts::ReconstructionType::WENOZ,
                                          MHDOpts::SlopeLimiterType::None,
                                          MHDOpts::RiemannSolverType::Rusanov}>;
using MHDModel  = Params::MHDModel;
using Layout    = MHDModel::gridlayout_type;
using Grid      = MHDModel::grid_type;
using Spawn     = PHARE::amr::MHDHybridSpawnPatchStrategy<MHDModel, Params::HybridModel>;
using Refiner   = PHARE::amr::IonPressureRefiner<Layout, Grid, Spawn>;
using Scalar    = PHARE::core::MHDQuantity::Scalar;
using Point     = PHARE::core::Point<int, 2>;
using Profile   = std::function<double(int, int)>;
using Centering = PHARE::core::QtyCentering;

double constexpr gamma_ = 5. / 3.;
double const NaN        = std::numeric_limits<double>::quiet_NaN();

auto const limiter = PHARE::amr::RefinementLimiter{PHARE::amr::FieldRefinementLimiter::MCGate};

auto kernel()
{
    return PHARE::amr::makeRefineKernel<Layout, Grid>(PHARE::amr::FieldRefinementOrder::Linear,
                                                      limiter);
}

SAMRAI::hier::Box box(int const lo, int const hi)
{
    return {SAMRAI::hier::Index{lo, lo}, SAMRAI::hier::Index{hi, hi}, SAMRAI::hier::BlockId{0}};
}

// one species of mass and charge 1: rho = n = ne, isothermal electrons
Spawn conversion(double const Te)
{
    return {nullptr,
            nullptr,
            {"rho", "rhoV", "Etot1", "B1"},
            gamma_,
            /*te=*/0.,
            [Te](double const ne) { return ne * Te; },
            {{.name           = "protons",
              .mass           = 1,
              .charge         = 1,
              .fraction       = 1,
              .nbrPartPerCell = 1,
              .seed           = 1}}};
}


struct State
{
    static std::array<std::uint32_t, 2> shape(SAMRAI::hier::Box const& b, int const px,
                                              int const py)
    {
        return {static_cast<std::uint32_t>(b.numberCells(0) + px),
                static_cast<std::uint32_t>(b.numberCells(1) + py)};
    }

    explicit State(SAMRAI::hier::Box const& b)
        : ghostBox{b}
        , rho{"rho", Scalar::rho, shape(b, 0, 0), NaN}
        , mx{"mx", Scalar::rhoVx, shape(b, 0, 0), NaN}
        , my{"my", Scalar::rhoVy, shape(b, 0, 0), NaN}
        , mz{"mz", Scalar::rhoVz, shape(b, 0, 0), NaN}
        , bx{"bx", Scalar::Bx, shape(b, 1, 0), NaN}
        , by{"by", Scalar::By, shape(b, 0, 1), NaN}
        , bz{"bz", Scalar::Bz, shape(b, 0, 0), NaN}
        , Etot1{"Etot1", Scalar::Etot1, shape(b, 0, 0), NaN}
    {
    }

    Refiner::State view() const
    {
        return {rho,
                {std::addressof(mx), std::addressof(my), std::addressof(mz)},
                {std::addressof(bx), std::addressof(by), std::addressof(bz)},
                Etot1,
                ghostBox};
    }

    double& at(Grid& field, int const i, int const j) const
    {
        return field(PHARE::amr::AMRToLocal(Point{i, j}, ghostBox));
    }

    void set(Grid& field, Profile const& f) const
    {
        auto const s = field.shape();
        for (int i = 0; i < static_cast<int>(s[0]); ++i)
            for (int j = 0; j < static_cast<int>(s[1]); ++j)
                at(field, i + ghostBox.lower(0), j + ghostBox.lower(1))
                    = f(i + ghostBox.lower(0), j + ghostBox.lower(1));
    }

    SAMRAI::hier::Box ghostBox;
    Grid rho, mx, my, mz, bx, by, bz, Etot1;
};

struct Case
{
    Profile rho, P;
    Profile vx = [](int, int) { return 0.; };
    Profile bz = [](int, int) { return 0.; };
};

double eos(double const P, double const rho, double const vx, double const bz)
{
    return P / (gamma_ - 1) + 0.5 * rho * vx * vx + 0.5 * bz * bz;
}

struct Refinement
{
    Refinement(Case const& c, double const Te)
        : conv{conversion(Te)}
    {
        Profile const zero = [](int, int) { return 0.; };
        for (auto* f : {std::addressof(coarse.my), std::addressof(coarse.mz),
                        std::addressof(coarse.bx), std::addressof(coarse.by)})
            coarse.set(*f, zero);
        coarse.set(coarse.rho, c.rho);
        coarse.set(coarse.mx, [&](int i, int j) { return c.rho(i, j) * c.vx(i, j); });
        coarse.set(coarse.bz, c.bz);
        coarse.set(coarse.Etot1, [&](int i, int j) {
            return eos(c.P(i, j), c.rho(i, j), c.vx(i, j), c.bz(i, j));
        });

        // as the schedule does: rho, rhoV and B1 first, each by the limited kernel
        for (auto* f : {std::addressof(fine.my), std::addressof(fine.mz), std::addressof(fine.bx),
                        std::addressof(fine.by)})
            fine.set(*f, zero);
        refine(coarse.rho, fine.rho);
        refine(coarse.mx, fine.mx);
        refine(coarse.bz, fine.bz);
    }

    void refine(Grid const& from, Grid& to) const
    {
        kernel()->refineBox(from, to, fine.ghostBox, {Centering::dual, Centering::dual},
                            fine.ghostBox, coarse.ghostBox, ratio);
    }

    void rebuild()
    {
        Refiner{kernel(), conv}(coarse.view(), fine.view(), fine.Etot1, fine.ghostBox, ratio);
    }

    auto fineCell(int const i, int const j)
    {
        return Refiner{kernel(), conv}.at(fine.view(), Point{i, j}).second;
    }

    SAMRAI::hier::IntVector ratio{SAMRAI::tbox::Dimension{2}, 2};
    Spawn conv;
    State coarse{box(0, 2)}, fine{box(2, 3)};
};


// valid coarse cells, P and Pe steep on opposite sides: refined each on its own they give a
// negative Pi, refined as Pi they do not
TEST(IonPressureRefiner, KeepsPiPositiveWherePAndPeRefinedApartDoNot)
{
    std::array<double, 3> const P{1, 2, 3}, Pe{0.9, 1.95, 1.95};
    Refinement r{{.rho = [&](int i, int) { return Pe[i]; }, .P = [&](int i, int) { return P[i]; }},
                 /*Te=*/1.};

    // P alone by the same kernel, minus Pe at the refined density
    Grid coarseP{"P", Scalar::P, r.coarse.rho.shape(), NaN};
    r.coarse.set(coarseP, [&](int i, int) { return P[i]; });
    Grid fineP{"P", Scalar::P, r.fine.rho.shape(), NaN};
    r.refine(coarseP, fineP);
    for (int j : {2, 3})
        EXPECT_NEAR(r.fine.at(fineP, 2, j) - r.fine.at(r.fine.rho, 2, j), -0.2, 1e-14);

    r.rebuild();
    for (int i : {2, 3})
        for (int j : {2, 3})
        {
            EXPECT_NEAR(r.fineCell(i, j).Pe, 1.95, 1e-14);
            EXPECT_NEAR(r.fineCell(i, j).Pi, 0.05, 1e-14);
        }
}


// uniform rho, P and u = 0 under a steep B: the children keep the ion pressure of the coarse cell,
// each with the magnetic energy of its own B
TEST(IonPressureRefiner, KeepsPiUnderASteepMagneticField)
{
    Refinement r{{.rho = [](int, int) { return 1.; },
                  .P   = [](int, int) { return 0.53; },
                  .bz  = [](int i, int) { return 2. * i; }},
                 /*Te=*/0.2};
    r.rebuild();
    for (int i : {2, 3})
        for (int j : {2, 3})
        {
            EXPECT_NEAR(r.fine.at(r.fine.bz, i, j), i == 2 ? 1.5 : 2.5, 1e-14);
            EXPECT_NEAR(r.fineCell(i, j).Pi, 0.33, 1e-14);
        }
}


TEST(IonPressureRefiner, KeepsPiPositiveFromAnyValidCells)
{
    std::mt19937_64 gen{2026};
    std::uniform_real_distribution<double> exponent{-3, 2}, unit{-1, 1};
    double constexpr Te = 0.2;
    for (int draw = 0; draw < 2000; ++draw)
    {
        std::array<std::array<double, 3>, 3> n, Pi, vx, bz;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
            {
                n[i][j]  = std::pow(10., exponent(gen));
                Pi[i][j] = std::pow(10., exponent(gen));
                vx[i][j] = unit(gen);
                bz[i][j] = unit(gen);
            }
        Refinement r{{.rho = [&](int i, int j) { return n[i][j]; },
                      .P   = [&](int i, int j) { return Pi[i][j] + Te * n[i][j]; },
                      .vx  = [&](int i, int j) { return vx[i][j]; },
                      .bz  = [&](int i, int j) { return bz[i][j]; }},
                     Te};
        r.rebuild();
        for (int i : {2, 3})
            for (int j : {2, 3})
            {
                ASSERT_GT(r.fine.at(r.fine.rho, i, j), 0) << "draw " << draw;
                ASSERT_GT(r.fineCell(i, j).Pi, 0) << "draw " << draw;
            }
    }
}


// the values already there (copied from the same level) are kept
TEST(IonPressureRefiner, WritesTheUnsetValuesOnly)
{
    Refinement r{{.rho = [](int, int) { return 1.; }, .P = [](int, int) { return 0.53; }}, 0.2};
    r.fine.at(r.fine.Etot1, 3, 2) = 42.;
    r.rebuild();
    EXPECT_EQ(r.fine.at(r.fine.Etot1, 3, 2), 42.);
    EXPECT_NEAR(r.fineCell(2, 2).Pi, 0.33, 1e-14);
}


// the fine cells of a coarse cell with Pi <= 0 get no value, even where the limited slope makes Pi
// positive; a coarse neighbour with Pi <= 0 does not matter by itself
TEST(IonPressureRefiner, LeavesTheChildrenOfAParentWithoutIonPressureUnset)
{
    auto const stateOf = [](std::array<double, 3> const& Pi) {
        return Case{.rho = [](int, int) { return 1.; },
                    .P   = [=](int i, int) { return Pi[i] + 0.2; }};
    };
    Refinement parent{stateOf({-5., -0.01, 0.9}), /*Te=*/0.2};
    parent.rebuild();
    // Pi alone by the same kernel
    Grid coarsePi{"Pi", Scalar::P, parent.coarse.rho.shape(), NaN};
    parent.coarse.set(coarsePi, [](int i, int) { return std::array{-5., -0.01, 0.9}[i]; });
    Grid finePi{"Pi", Scalar::P, parent.fine.rho.shape(), NaN};
    parent.refine(coarsePi, finePi);
    for (int j : {2, 3})
    {
        EXPECT_GT(parent.fine.at(finePi, 3, j), 0.4);
        for (int i : {2, 3})
            EXPECT_TRUE(std::isnan(parent.fine.at(parent.fine.Etot1, i, j)));
    }

    Refinement neighbour{stateOf({-0.1, 0.33, 0.33}), /*Te=*/0.2};
    neighbour.rebuild();
    for (int i : {2, 3})
        for (int j : {2, 3})
            EXPECT_GT(neighbour.fineCell(i, j).Pi, 0);
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    PHARE::SamraiLifeCycle samsam(argc, argv);
    return RUN_ALL_TESTS();
}
