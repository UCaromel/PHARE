#include "phare_mpi.hpp"

#include "tests/simulator/per_test.hpp"

#include "amr/messengers/hybrid_messenger.hpp"
#include "amr/messengers/mhd_hybrid_messenger_strategy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

/*
 * MHD level 0 with physical faces, hybrid level 1 inside (job_faces.py, a uniform wind entering at
 * the lower x face and leaving at the open upper one, y periodic or open): over each step
 * - the mass of the box, that of the cells of level 0 level 1 does not cover plus that of the
 *   particles of level 1, changes by the mass fluxes through the physical faces, to round-off;
 * - the mass, momentum and energy of the cells not covered change by the fluxes through the
 *   physical faces and through the border of level 1, to round-off: level 0 redoes its step with
 *   the fluxes of its faces;
 * - the momentum and energy of level 0, covered cells included, change by the fluxes through the
 *   physical faces within the noise of the particles (printed).
 */

using CoupledSimulator = SimulatorTestParam<SimOpts{2, 1, 4, MHDOpts::ReconstructionType::WENOZ,
                                                    MHDOpts::SlopeLimiterType::None,
                                                    MHDOpts::RiemannSolverType::Rusanov}>;

using HybridModel  = CoupledSimulator::HybridModel;
using MHDModel     = CoupledSimulator::MHDModel;
using MHDLayout    = MHDModel::gridlayout_type;
using MHDField     = MHDModel::field_type;
using MHDVecField  = MHDModel::vecfield_type;
using HybridLayout = HybridModel::gridlayout_type;
using PHARE::core::Component;
using MQ = PHARE::core::MHDQuantity;

using Box5 = std::array<double, 5>; // rho, rhoV, Etot1

constexpr std::array components{Component::X, Component::Y, Component::Z};

// level 0, and the cells level 1 covers in it (job_faces.py)
std::array<int, 2> const nbrCells{24, 16};
std::array<int, 2> const lower{3, 3}, upper{20, 12};
double const cellSize = 0.5;

bool covered(auto const& cell)
{
    return cell[0] >= lower[0] and cell[0] <= upper[0] and cell[1] >= lower[1]
           and cell[1] <= upper[1];
}

Box5 mpiSum(Box5 const& local)
{
    Box5 global{};
    MPI_Allreduce(local.data(), global.data(), 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global;
}

struct Content
{
    Box5 notCovered{}; //!< the cells of level 0 level 1 does not cover
    Box5 level0{};     //!< all the cells of level 0
    Box5 particles{};  //!< the mass of the domain particles of level 1, first component only
    Box5 size{};       //!< the sum of the absolute values over level 0
};

Content contentOf(CoupledSimulator& sim)
{
    auto& mhd = *sim.getMHDModel();
    auto& hyb = *sim.getHybridModel();
    auto& s   = mhd.state;
    Content sums;
    for (auto& patch :
         mhd.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(0), s.rho, s.rhoV, s.Etot1))
    {
        auto const layout = PHARE::amr::layoutFromPatch<MHDLayout>(*patch);
        layout.domain_amr_lcl_idx(s.rho, [&](auto const& amr, auto const& l) {
            Box5 const u{s.rho(l), s.rhoV(components[0])(l), s.rhoV(components[1])(l),
                         s.rhoV(components[2])(l), s.Etot1(l)};
            for (std::size_t k = 0; k < 5; ++k)
            {
                double const inCell = u[k] * cellSize * cellSize;
                sums.level0[k] += inCell;
                sums.size[k] += std::abs(inCell);
                if (!covered(amr))
                    sums.notCovered[k] += inCell;
            }
        });
    }
    for (auto& patch :
         hyb.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(1), hyb.state.ions))
    {
        auto const dl = PHARE::amr::layoutFromPatch<HybridLayout>(*patch).meshSize();
        for (auto const& pop : hyb.state.ions)
            for (auto const& particle : pop.domainParticles())
                sums.particles[0] += pop.mass() * particle.weight * dl[0] * dl[1];
    }
    return {mpiSum(sums.notCovered), mpiSum(sums.level0), mpiSum(sums.particles),
            mpiSum(sums.size)};
}


struct Entered
{
    Box5 faces{};  //!< through the physical faces, into the box
    Box5 border{}; //!< through the border of level 1, into the cells not covered
};

// over the last step, from the fluxes level 0 redid it with. A face between two patches is held by
// both, a face of the periodic boundary by the patches of its two sides
Entered enteredDuringTheStep(CoupledSimulator& sim, std::array<bool, 2> const& periodic)
{
    auto& rm = *sim.getMHDModel()->resourcesManager;
    MHDField rx{"timeRho_fx", MQ::Scalar::ScalarFlux_x}, ry{"timeRho_fy", MQ::Scalar::ScalarFlux_y};
    MHDVecField vx{"timeRhoV_fx", MQ::Vector::VecFlux_x}, vy{"timeRhoV_fy", MQ::Vector::VecFlux_y};
    MHDField ex{"timeEtot_fx", MQ::Scalar::ScalarFlux_x},
        ey{"timeEtot_fy", MQ::Scalar::ScalarFlux_y};

    double const perFace = sim.timeStep() * cellSize;
    Entered sums;
    for (auto& patch : rm.enumerate(*sim.hierarchy->getPatchLevel(0), rx, ry, vx, vy, ex, ey))
    {
        auto const layout = PHARE::amr::layoutFromPatch<MHDLayout>(*patch);
        auto const box    = PHARE::amr::phare_box_from<2>(patch->getBox());
        for (std::size_t d = 0; d < 2; ++d)
        {
            auto& r = d == 0 ? rx : ry;
            auto& v = d == 0 ? vx : vy;
            auto& e = d == 0 ? ex : ey;
            layout.domain_amr_lcl_idx(r, [&](auto const& face, auto const& l) {
                // the cells on the two sides of the face
                std::array<int, 2> const above{face[0], face[1]};
                auto below = above;
                --below[d];

                auto const add = [&](Box5& to, double const sign) {
                    Box5 const flux{r(l), v(components[0])(l), v(components[1])(l),
                                    v(components[2])(l), e(l)};
                    for (std::size_t k = 0; k < 5; ++k)
                        to[k] += sign * flux[k] * perFace;
                };

                if (above[d] == 0 and !periodic[d])
                    add(sums.faces, 1.);
                else if (above[d] == nbrCells[d] and !periodic[d])
                    add(sums.faces, -1.);
                else if (covered(above) != covered(below) and above[d] <= box.upper[d])
                    add(sums.border, covered(below) ? 1. : -1.); // by the patch of the cell above
            });
        }
    }
    return {mpiSum(sums.faces), mpiSum(sums.border)};
}


TEST(MHDHybridFaces, TheBoxChangesByWhatEntersThroughItsFaces)
{
    char const* const testCase = std::getenv("PHARE_TEST_CASE");
    bool const periodicY       = !testCase or std::string{testCase} != "open_y";

    CoupledSimulator sim{"job_faces"};
    ASSERT_EQ(sim.hierarchy->getNumberOfLevels(), 2);

    auto before = contentOf(sim);
    Box5 worst{}, level0Change{}, level0Entered{};
    double worstMass = 0, throughput = 0;
    for (int step = 0; step < 20; ++step)
    {
        sim.advance();
        auto const now     = contentOf(sim);
        auto const entered = enteredDuringTheStep(sim, {false, periodicY});

        double const mass
            = now.notCovered[0] + now.particles[0] - before.notCovered[0] - before.particles[0];
        worstMass = std::max(worstMass, std::abs(mass - entered.faces[0]) / now.size[0]);
        for (std::size_t k = 0; k < 5; ++k)
        {
            double const change = now.notCovered[k] - before.notCovered[k];
            worst[k] = std::max(worst[k], std::abs(change - entered.faces[k] - entered.border[k])
                                              / now.size[k]);
            level0Change[k] += now.level0[k] - before.level0[k];
            level0Entered[k] += entered.faces[k];
        }
        throughput = std::max(throughput, std::abs(entered.border[0]));
        before     = now;
    }

    EXPECT_GT(throughput, 0.);
    EXPECT_LT(worstMass, 1e-13);
    for (std::size_t k = 0; k < 5; ++k)
        EXPECT_LT(worst[k], 1e-13) << "quantity " << k;

    if (PHARE::mpi::rank() == 0)
    {
        std::cout << (periodicY ? "periodic y" : "open y") << ", ranks " << PHARE::mpi::size()
                  << ": mass of the box, worst step " << worstMass << "\n";
        for (std::size_t k = 0; k < 5; ++k)
            std::cout << "quantity " << k << ": cells not covered, worst step " << worst[k]
                      << "; level 0, change " << level0Change[k] << ", entered " << level0Entered[k]
                      << ", difference / content "
                      << (level0Change[k] - level0Entered[k]) / before.size[k] << "\n";
    }
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    PHARE::SamraiLifeCycle samsam(argc, argv);
    return RUN_ALL_TESTS();
}
