#include "phare_mpi.hpp"

#include "tests/simulator/per_test.hpp"
#include "tests/amr/messengers/mhd_hybrid/external_field_deck.hpp"

#include "amr/messengers/hybrid_messenger.hpp"
#include "amr/messengers/mhd_hybrid_messenger_strategy.hpp"
#include "core/numerics/moments/fluid_flux_from_moments.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>

/*
 * The coupling of an MHD level 0 and a hybrid level 1 with an external field B0
 * (job_external_field.py), over one step of level 0, the plasma uniform but for the noise of its
 * particles:
 * - a uniform B0 with B1 = B - B0 gives what B1 = B gives, to round-off: the same mass flux handed
 *   back, the same velocities of the particles crossing the border, a momentum flux less the stress
 *   of B0 alone, an energy flux less (E x B0)_d, and in the covered cells of level 0 the Etot1 of
 *   the same Etot;
 * - with B1 = 0 the velocity a particle leaving level 1 had before its push is found again;
 * - with B1 = 0 in the field of a lattice of dipoles, there is no magnetic stress at the faces of
 *   level 1, and the cells around it get no momentum beyond the noise of the run without B0.
 */

using CoupledSimulator = SimulatorTestParam<SimOpts{2, 1, 4, MHDOpts::ReconstructionType::WENOZ,
                                                    MHDOpts::SlopeLimiterType::None,
                                                    MHDOpts::RiemannSolverType::Rusanov}>;

using HybridModel  = CoupledSimulator::HybridModel;
using MHDModel     = CoupledSimulator::MHDModel;
using MHDLayout    = MHDModel::gridlayout_type;
using HybridLayout = HybridModel::gridlayout_type;
using HybVecField  = HybridModel::vecfield_type;
using HybMessenger = PHARE::amr::HybridMessenger<HybridModel>;
using Strategy     = PHARE::amr::MHDHybridMessengerStrategy<MHDModel, HybridModel>;
using PHARE::core::Component;

using namespace external_field_deck;
using Node = std::array<int, 2>;
using Face = std::array<int, 3>; // direction, AMR index

constexpr std::array components{Component::X, Component::Y, Component::Z};

// level 1 in its AMR cells, both directions: the refinement of the level 0 box (8, 8) - (23, 23)
int const lo = 16, hi = 47;


auto& coupledStrategy(CoupledSimulator& sim)
{
    return dynamic_cast<Strategy&>(
        dynamic_cast<HybMessenger&>(sim.getMultiPhysicsIntegrator()->messengerWithCoarser(1))
            .strategy());
}

void setBoundaryFlux(std::string const& boundaryFlux)
{
    dict()["simulation"]["algo"]["coupling"]["boundary_flux"] = boundaryFlux;
}

double dot(Vec const& a, Vec const& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

bool covered(Node const& cell)
{
    return cell[0] >= lo / 2 and cell[0] <= hi / 2 and cell[1] >= lo / 2 and cell[1] <= hi / 2;
}


struct Cell
{
    double rho;
    Vec rhoV;
    double Etot1;
    Vec B1; // the mean of its faces
};

std::map<Node, Cell> level0Cells(CoupledSimulator& sim)
{
    using MQ  = PHARE::core::MHDQuantity::Scalar;
    auto& mhd = *sim.getMHDModel();
    auto& s   = mhd.state;
    std::map<Node, Cell> cells;
    for (auto& patch : mhd.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(0), s.rho,
                                                       s.rhoV, s.Etot1, s.B1))
    {
        auto const layout = PHARE::amr::layoutFromPatch<MHDLayout>(*patch);
        layout.domain_amr_lcl_idx(s.rho, [&](auto const& amr, auto const& l) {
            auto const i = l.template as<std::size_t>();
            cells[{amr[0], amr[1]}]
                = {s.rho(l),
                   {s.rhoV(components[0])(l), s.rhoV(components[1])(l), s.rhoV(components[2])(l)},
                   s.Etot1(l),
                   {MHDLayout::project<MQ::Bx, MQ::rho>(s.B1(components[0]), i),
                    MHDLayout::project<MQ::By, MQ::rho>(s.B1(components[1]), i),
                    MHDLayout::project<MQ::Bz, MQ::rho>(s.B1(components[2]), i)}};
        });
    }
    return cells;
}


// the mass, momentum and energy fluxes handed back at the last step, at each face of level 1
std::map<Face, std::array<double, 5>> handedFluxes(CoupledSimulator& sim)
{
    std::map<Face, std::array<double, 5>> fluxes;
    coupledStrategy(sim).forEachHandedFlux(
        *sim.hierarchy->getPatchLevel(1),
        [&](std::size_t const d, auto const& face, double const mass, auto const& momentum,
            double const energy) {
            fluxes[{static_cast<int>(d), face[0], face[1]}]
                = {mass, momentum[0], momentum[1], momentum[2], energy};
        });
    return fluxes;
}

// (E x B0)_d at the same faces, E a mean over the step kept by the hybrid solver of level 1
std::map<Face, double> crossB0(CoupledSimulator& sim, std::string const& meanE, Vec const& B0)
{
    HybVecField E{meanE, PHARE::core::HybridQuantity::Vector::E};
    std::map<Face, double> values;
    for (auto& patch :
         sim.getHybridModel()->resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(1), E))
    {
        auto const layout = PHARE::amr::layoutFromPatch<HybridLayout>(*patch);
        auto const at     = [&](int const c, int const i, int const j) {
            return E(components[c])(layout.AMRToLocal(PHARE::core::Point{i, j}));
        };
        auto const box = layout.AMRBox();
        for (int i = box.lower[0]; i <= box.upper[0] + 1; ++i)
            for (int j = box.lower[1]; j <= box.upper[1] + 1; ++j)
            {
                // Ex on (cell, node), Ey on (node, cell), Ez on the nodes
                if (j <= box.upper[1])
                    values[{0, i, j}]
                        = at(1, i, j) * B0[2] - 0.5 * (at(2, i, j) + at(2, i, j + 1)) * B0[1];
                if (i <= box.upper[0])
                    values[{1, i, j}]
                        = 0.5 * (at(2, i, j) + at(2, i + 1, j)) * B0[0] - at(0, i, j) * B0[2];
            }
    }
    return values;
}

// the same, E being the one the energy flux handed back is made with: what the Faraday law of level
// 1 applied, less the electron pressure term when the MHD energy carries the electrons apart
std::map<Face, double> meanExB0(CoupledSimulator& sim, Vec const& B0)
{
    auto values = crossB0(sim, "PPC_fluxSumE", B0);
    if (cppdict::get_value(dict()["simulation"]["algo"]["fv_method"], "electron_temperature", 0.)
        > 0)
        for (auto const& [face, value] : crossB0(sim, "PPC_pressureSum", B0))
            values.at(face) -= value;
    return values;
}


struct Step
{
    std::map<Face, std::array<double, 5>> fluxes;
    std::map<Face, double> ExB0;
    std::vector<Vec> crossingVelocities;
    std::map<Node, Cell> cells;
};

Step oneStep(Vec const& B0)
{
    CoupledSimulator sim{PHARE_TEST_JOB};
    sim.advance();

    Step step{handedFluxes(sim), meanExB0(sim, B0), {}, level0Cells(sim)};
    coupledStrategy(sim).forEachBoundaryCrossing(
        [&](auto const& crossing) { step.crossingVelocities.push_back(crossing.v); });
    return step;
}


TEST(MHDHybridExternalField, AUniformExternalFieldIsTheSameFieldHeldInB1)
{
    Vec const V{0.3, -0.2, 0.25}, B{0.6, 0.4, -0.5}, B0{2., -1.5, 0.8};
    double const tolerance = 1e-12; // round-off: the quantities are of order 1 to 10

    for (std::string const boundaryFlux : {"moments", "crossings"})
    {
        JobDict const job{PHARE_TEST_JOB};
        setBoundaryFlux(boundaryFlux);
        setUniform("velocity", V);
        setUniform("magnetic", B);
        dict()["simulation"]["mhd_state"]["magnetic"]["total"] = true;

        auto const total = oneStep(B0);
        setUniformExternalField(B0);
        auto const split = oneStep(B0);

        ASSERT_EQ(total.fluxes.size(), split.fluxes.size());
        std::array<double, 3> error{}; // mass, momentum, energy
        double largestExB0 = 0;
        for (auto const& [face, t] : total.fluxes)
        {
            auto const& s       = split.fluxes.at(face);
            std::size_t const d = face[0];
            // inside the level these fluxes are not built
            if (boundaryFlux == "crossings" and face[1 + d] != lo and face[1 + d] != hi + 1)
                continue;
            error[0]            = std::max(error[0], std::abs(t[0] - s[0]));
            for (std::size_t j = 0; j < 3; ++j)
            {
                double const stress = (j == d ? 0.5 * dot(B0, B0) : 0.) - B0[d] * B0[j];
                error[1]            = std::max(error[1], std::abs(t[1 + j] - s[1 + j] - stress));
            }
            double const ExB0 = split.ExB0.at(face);
            error[2]          = std::max(error[2], std::abs(t[4] - s[4] - ExB0));
            largestExB0       = std::max(largestExB0, std::abs(ExB0));
        }
        EXPECT_LT(error[0], tolerance) << boundaryFlux;
        EXPECT_LT(error[1], tolerance) << boundaryFlux;
        EXPECT_LT(error[2], tolerance) << boundaryFlux;
        EXPECT_GT(largestExB0, 0.1);

        ASSERT_EQ(total.crossingVelocities.size(), split.crossingVelocities.size());
        EXPECT_EQ(total.crossingVelocities.empty(), boundaryFlux == "moments");
        double velocityError = 0;
        for (std::size_t i = 0; i < total.crossingVelocities.size(); ++i)
            for (std::size_t c = 0; c < 3; ++c)
                velocityError = std::max(velocityError, std::abs(total.crossingVelocities[i][c]
                                                                 - split.crossingVelocities[i][c]));
        EXPECT_LT(velocityError, tolerance);

        double stateError = 0;
        for (auto const& [cell, s] : split.cells)
        {
            if (!covered(cell))
                continue;
            auto const& t = total.cells.at(cell);
            stateError    = std::max(stateError, std::abs(t.rho - s.rho));
            for (std::size_t c = 0; c < 3; ++c)
            {
                stateError = std::max(stateError, std::abs(t.rhoV[c] - s.rhoV[c]));
                stateError = std::max(stateError, std::abs(t.B1[c] - s.B1[c] - B0[c]));
            }
            double const Etot = s.Etot1 + dot(B0, s.B1) + 0.5 * dot(B0, B0);
            stateError        = std::max(stateError, std::abs(t.Etot1 - Etot));
        }
        EXPECT_LT(stateError, tolerance);

        std::cout << boundaryFlux << ": errors of the mass " << error[0] << ", momentum "
                  << error[1] << ", energy fluxes " << error[2] << ", crossing velocities "
                  << velocityError << " (" << total.crossingVelocities.size()
                  << " crossings), covered cells " << stateError << "\n";
    }
}


// The particles that leave during the first step of level 1 had the velocities the level started
// with. With another B than that of the push, no crossing carries one of these.
TEST(MHDHybridExternalField, AParticleLeavingCarriesTheVelocityItHadBeforeItsPush)
{
    JobDict const job{PHARE_TEST_JOB};
    setBoundaryFlux("crossings");
    setUniformExternalField({3., 2., -3.5});

    CoupledSimulator sim{PHARE_TEST_JOB};

    std::vector<Vec> atStart;
    auto& hyb = *sim.getHybridModel();
    for (auto& patch :
         hyb.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(1), hyb.state.ions))
        for (auto const& pop : hyb.state.ions)
            for (auto const& particle : pop.domainParticles())
                atStart.push_back(particle.v);
    std::sort(atStart.begin(), atStart.end());

    sim.advance();

    double constexpr tolerance = 1e-12;
    auto const isOneOfTheStart = [&](Vec const& v) {
        auto it
            = std::lower_bound(atStart.begin(), atStart.end(), Vec{v[0] - tolerance, -1e10, -1e10});
        for (; it != atStart.end() and (*it)[0] <= v[0] + tolerance; ++it)
            if (std::abs((*it)[1] - v[1]) < tolerance and std::abs((*it)[2] - v[2]) < tolerance)
                return true;
        return false;
    };

    std::size_t leaving = 0, found = 0;
    coupledStrategy(sim).forEachBoundaryCrossing([&](auto const& crossing) {
        bool const outwardIsUp = crossing.face[crossing.direction] == hi + 1;
        if ((crossing.mass > 0) != outwardIsUp)
            return;
        ++leaving;
        if (isOneOfTheStart(crossing.v))
            ++found;
    });
    std::cout << leaving << " particles left level 1, " << found
              << " with a velocity of the start\n";
    EXPECT_GT(leaving, 40u);
    EXPECT_GT(found, leaving / 8); // four steps of level 1 per step of level 0
}


// strong at the border of level 1, which goes from 4 to 12: |B0| = 2 or more next to the middle of
// its sides, 8 in the cylinder
DipoleLattice const lattice{{8.06, 7.93}, {120., -160.}, 2.};


TEST(MHDHybridExternalField, WithoutB1TheFacesOfLevel1HaveNoMagneticStress)
{
    JobDict const job{PHARE_TEST_JOB};
    setExternalField(lattice);
    CoupledSimulator sim{PHARE_TEST_JOB};

    double const h     = 0.25;
    double stress      = 0;
    double error       = 0;
    double smallestB02 = 1e10;
    double largestB02  = 0;
    coupledStrategy(sim).forEachFacePoint(
        *sim.getHybridModel(), *sim.hierarchy->getPatchLevel(1), sim.currentTime(),
        [&](auto const direction, auto const& face, auto const& point) {
            constexpr std::size_t d = direction;
            auto const magnetic
                = PHARE::core::fluidFluxFromMoments<d>(point, 5. / 3.).momentumMagnetic;
            for (auto const& component : magnetic)
                stress = std::max(stress, std::abs(component));

            // B0 on level 1: its normal component is on the face, the other the mean of the four
            // faces around
            ASSERT_TRUE(point.B0);
            double const x = (face[0] + (d == 0 ? 0. : 0.5)) * h;
            double const y = (face[1] + (d == 0 ? 0.5 : 0.)) * h;
            Vec expected{};
            expected[d] = curlOf(lattice, x, y, h)[d];
            for (double const dx : {-0.5 * h, 0.5 * h})
                for (double const dy : {-0.5 * h, 0.5 * h})
                    expected[1 - d] += 0.25 * curlOf(lattice, x + dx, y + dy, h)[1 - d];
            for (std::size_t c = 0; c < 3; ++c)
                error = std::max(error, std::abs((*point.B0)[c] - expected[c]));
            smallestB02 = std::min(smallestB02, dot(expected, expected));
            largestB02  = std::max(largestB02, dot(expected, expected));
        });
    EXPECT_EQ(stress, 0.);
    EXPECT_LT(error, 1e-10);
    EXPECT_GT(largestB02, 10 * smallestB02);
}


TEST(MHDHybridExternalField, APlasmaAtRestFeelsNoForceAtTheBorderBeyondTheNoise)
{
    // the change of the momentum of the cells of level 0 next to the border of level 1
    auto const kicks = []() {
        CoupledSimulator sim{PHARE_TEST_JOB};
        auto const before = level0Cells(sim);
        sim.advance();
        auto const after = level0Cells(sim);

        std::vector<double> values;
        for (auto const& [cell, state] : after)
        {
            auto const [i, j]  = cell;
            bool const touches = covered({i - 1, j}) or covered({i + 1, j}) or covered({i, j - 1})
                                 or covered({i, j + 1});
            if (touches and !covered(cell))
                for (std::size_t c = 0; c < 3; ++c)
                    values.push_back(state.rhoV[c] - before.at(cell).rhoV[c]);
        }
        return values;
    };
    auto const rms = [](std::vector<double> const& values) {
        double sum = 0;
        for (auto const v : values)
            sum += v * v;
        return std::sqrt(sum / static_cast<double>(values.size()));
    };

    JobDict const job{PHARE_TEST_JOB};
    // the noise of the moments, not that of the few particles crossing in one step, larger
    setBoundaryFlux("moments");
    auto const noise = kicks();
    setExternalField(lattice);
    auto const withB0 = kicks();

    ASSERT_EQ(noise.size(), 3u * 4 * (hi - lo + 1) / 2);
    ASSERT_EQ(withB0.size(), noise.size());
    auto difference = withB0; // same seed: the noise is the same but for what B0 makes of it
    for (std::size_t i = 0; i < noise.size(); ++i)
        difference[i] -= noise[i];

    std::cout << "momentum given to a cell of the border, rms: " << rms(noise)
              << " without external field, changed by " << rms(difference) << " with it\n";
    EXPECT_GT(rms(noise), 0.);
    EXPECT_LT(rms(difference), rms(noise));
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    PHARE::SamraiLifeCycle samsam(argc, argv);
    return RUN_ALL_TESTS();
}
