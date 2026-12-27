#include "phare_mpi.hpp"

#include "tests/simulator/per_test.hpp"

#include "amr/messengers/hybrid_messenger.hpp"
#include "amr/messengers/mhd_hybrid_messenger_strategy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

/*
 * An ion that crosses the border of the first hybrid level, and in the same push the line between
 * two patches, is counted on the border face nearest to where it is outside the level, whatever
 * the patches: the flux handed back on that face is the ion's, that of the others zero, and the
 * mass of the cells and particles does not change.
 */

namespace MHDOpts = PHARE::MHDOpts;

#ifndef PHARE_TEST_INTERP
#define PHARE_TEST_INTERP 1
#endif

using CoupledSimulator = SimulatorTestParam<SimOpts{
    2, PHARE_TEST_INTERP, 4, MHDOpts::ReconstructionType::WENOZ, MHDOpts::SlopeLimiterType::None,
    MHDOpts::RiemannSolverType::Rusanov}>;

using HybridModel  = CoupledSimulator::HybridModel;
using MHDModel     = CoupledSimulator::MHDModel;
using MHDLayout    = MHDModel::gridlayout_type;
using HybridLayout = HybridModel::gridlayout_type;
using HybMessenger = PHARE::amr::HybridMessenger<HybridModel>;
using Strategy     = PHARE::amr::MHDHybridMessengerStrategy<MHDModel, HybridModel>;
using Position     = std::array<double, 2>;
using Face         = std::array<int, 3>; // direction, AMR index

double const dlFine  = 0.25;
double const substep = 0.005 / 4;

bool inLevel(bool const corner, int const i, int const j)
{
    bool const inSquare = i >= 16 and i <= 47 and j >= 16 and j <= 47;
    return inSquare and !(corner and i >= 32 and j >= 32);
}


auto& coupledStrategy(CoupledSimulator& sim)
{
    return dynamic_cast<Strategy&>(
        dynamic_cast<HybMessenger&>(sim.getMultiPhysicsIntegrator()->messengerWithCoarser(1))
            .strategy());
}

auto& dict()
{
    return PHARE::initializer::PHAREDictHandler::INSTANCE().dict();
}

double mpiSum(double const local)
{
    double global = 0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global;
}


struct Ion
{
    std::string name;
    Position start, end; // in cells of level 1, one substep apart
    Face face;           // where it crosses the border
    bool entering;
};

// the ions, starting and ending 0.015 to 0.025 cell from the line between two patches and from the
// border
std::vector<Ion> ionsOf(bool const corner)
{
    std::vector<Ion> leaving;
    if (corner)
        leaving = {{"corner, nearer to the face along x",
                    {31.98, 31.985},
                    {32.02, 32.025},
                    {0, 32, 32},
                    false},
                   {"corner, nearer to the face along y",
                    {31.985, 31.98},
                    {32.025, 32.02},
                    {1, 32, 32},
                    false}};
    else
        leaving = {{"up, to the right", {31.98, 47.985}, {32.02, 48.025}, {1, 32, 48}, false},
                   {"up, to the left", {32.02, 47.985}, {31.98, 48.025}, {1, 31, 48}, false},
                   {"down, to the right", {31.98, 16.015}, {32.02, 15.975}, {1, 32, 16}, false},
                   {"to the right, up", {47.985, 31.98}, {48.025, 32.02}, {0, 48, 32}, false},
                   {"to the left, down", {16.015, 32.02}, {15.975, 31.98}, {0, 16, 31}, false}};

    // the same paths the other way: the position outside the level, hence the face, is the same
    auto ions = leaving;
    for (auto const& ion : leaving)
        ions.push_back({ion.name + ", backwards", ion.end, ion.start, ion.face, true});
    return ions;
}


double compositeMass(CoupledSimulator& sim, bool const corner)
{
    auto& mhd   = *sim.getMHDModel();
    auto& hyb   = *sim.getHybridModel();
    double mass = 0;
    for (auto& patch :
         mhd.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(0), mhd.state.rho))
    {
        auto const layout = PHARE::amr::layoutFromPatch<MHDLayout>(*patch);
        layout.domain_amr_lcl_idx(mhd.state.rho, [&](auto const& amr, auto const& l) {
            if (!inLevel(corner, 2 * amr[0], 2 * amr[1]))
                mass += mhd.state.rho(l) * 4 * dlFine * dlFine;
        });
    }
    for (auto& patch :
         hyb.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(1), hyb.state.ions))
        for (auto const& pop : hyb.state.ions)
            for (auto const& particle : pop.domainParticles())
                mass += pop.mass() * particle.weight * dlFine * dlFine;
    return mpiSum(mass);
}


// adds the ion to the domain particles of the patch it is in, or, if it enters the level, to the
// level ghost particles of the patches with its cell in their ghosts; returns its weight
double add(CoupledSimulator& sim, Ion const& ion)
{
    double constexpr weight = 1e-8;
    std::array<int, 2> const cell{static_cast<int>(std::floor(ion.start[0])),
                                  static_cast<int>(std::floor(ion.start[1]))};
    double copies = 0;
    auto& hyb     = *sim.getHybridModel();
    for (auto& patch :
         hyb.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(1), hyb.state.ions))
    {
        auto const box   = PHARE::amr::layoutFromPatch<HybridLayout>(*patch).AMRBox();
        auto const reach = ion.entering
                               ? PHARE::core::grow(box, HybridLayout::options.particle_ghost_width)
                               : box;
        if (!isIn(PHARE::core::Point{cell}, reach))
            continue;
        copies += 1;
        PHARE::core::Particle<2> particle;
        particle.weight = weight;
        particle.iCell  = cell;
        for (std::size_t d = 0; d < 2; ++d)
        {
            particle.delta[d] = ion.start[d] - cell[d];
            particle.v[d]     = (ion.end[d] - ion.start[d]) * dlFine / substep;
        }
        particle.v[2] = 3.;
        auto& pop     = *hyb.state.ions.begin();
        if (ion.entering)
        {
            pop.levelGhostParticles().push_back(particle);
            pop.levelGhostParticlesOld().push_back(particle);
        }
        else
            pop.domainParticles().push_back(particle);
    }
    copies = mpiSum(copies);
    if (ion.entering)
        EXPECT_GE(copies, 1.);
    else
        EXPECT_EQ(copies, 1.);
    return weight;
}


TEST(MHDHybridBorderFaces, ACrossingIsCountedOnTheSameFaceWhateverThePatches)
{
    char const* testCase = std::getenv("PHARE_TEST_CASE");
    std::string const name{testCase ? testCase : "box"};
    bool const corner    = name.starts_with("corner");
    bool const electrons = name.ends_with("_electrons");
    double const Te      = 0.01; // of the job

    for (int const largest : {32, 16, 8})
        for (auto const& ion : ionsOf(corner))
        {
            if (dict().contains("simulation"))
                dict()["simulation"]["AMR"]["largest_patch_size"]
                    = std::vector<int>{largest, largest};
            CoupledSimulator sim{PHARE_TEST_JOB};
            auto& strategy   = coupledStrategy(sim);
            auto& level      = *sim.hierarchy->getPatchLevel(1);
            auto const label = ion.name + ", patches of at most " + std::to_string(largest);

            int widest = 0;
            for (auto const& patch : level)
                widest = std::max(widest, patch->getBox().numberCells(0));
            EXPECT_LE(widest, largest);

            double const before = compositeMass(sim, corner);
            double const weight = add(sim, ion);
            sim.advance();
            // an ion leaving was not in the mass before it was added
            double const added = ion.entering ? 0. : weight * dlFine * dlFine;
            double const after = compositeMass(sim, corner);
            EXPECT_NEAR(after, before + added, 1e-13 * before) << label;

            double crossings = 0;
            std::array<double, 3> face{};
            strategy.forEachBoundaryCrossing([&](auto const& crossing) {
                crossings += 1;
                face[0] += crossing.direction;
                for (std::size_t d = 0; d < 2; ++d)
                    face[1 + d] += crossing.face[d];
            });
            crossings = mpiSum(crossings);
            EXPECT_EQ(crossings, 1.) << label;
            for (std::size_t i = 0; i < 3; ++i)
                EXPECT_EQ(mpiSum(face[i]), ion.face[i]) << label << ", index " << i;
            EXPECT_EQ(mpiSum(strategy.unattributedCrossingMass()), 0.) << label;

            // the flux of the ion on its face, mean over the step of level 0
            std::array<double, 3> const v{(ion.end[0] - ion.start[0]) * dlFine / substep,
                                          (ion.end[1] - ion.start[1]) * dlFine / substep, 3.};
            double const sign = v[ion.face[0]] > 0 ? 1. : -1.;
            double const mass = sign * weight * dlFine / (4 * substep);
            double onFace = 0, momentumOnFace = 0, energyOnFace = 0, others = 0;
            strategy.forEachHandedFlux(level, [&](std::size_t const d, auto const& at,
                                                  double const m, auto const& momentum,
                                                  double const energy) {
                auto below = at;
                below[d] -= 1;
                if (inLevel(corner, at[0], at[1]) == inLevel(corner, below[0], below[1]))
                    return;
                if (Face{static_cast<int>(d), at[0], at[1]} == ion.face)
                {
                    onFace += m;
                    momentumOnFace += momentum[2];
                    energyOnFace += energy;
                }
                else
                    others += std::abs(m);
            });
            EXPECT_NEAR(mpiSum(onFace), mass, 1e-9 * std::abs(mass)) << label;
            // not to round-off: the small B turns the ion
            EXPECT_NEAR(mpiSum(momentumOnFace), 3. * mass, 1e-4 * std::abs(mass)) << label;
            EXPECT_EQ(mpiSum(others), 0.) << label;

            // with isothermal electrons apart, each unit of mass carries Te (ln(n) + 1) of theirs,
            // n the density at the face, 1 but for the noise
            if (electrons)
            {
                double const kinetic = 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                double const energy  = mpiSum(energyOnFace) / mass - kinetic;
                EXPECT_NEAR(energy, Te, 0.4 * Te) << label;
            }
        }
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    PHARE::SamraiLifeCycle samsam(argc, argv);
    return RUN_ALL_TESTS();
}
