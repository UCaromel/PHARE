#include "phare_mpi.hpp"

#include "tests/simulator/per_test.hpp"

#include "amr/resources_manager/amr_utils.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

/*
 * Two patches on either side of a periodic border see the same level ghost cell under two indices,
 * one period apart: they hold the same particles in it, on any number of ranks. The cells are at
 * a corner of level 1 on the border, where it joins across it, and all along its side, where it
 * stops before it (job_periodic_ghosts.py).
 */

namespace MHDOpts = PHARE::MHDOpts;

using CoupledSimulator = SimulatorTestParam<SimOpts{2, 3, 4, MHDOpts::ReconstructionType::WENOZ,
                                                    MHDOpts::SlopeLimiterType::None,
                                                    MHDOpts::RiemannSolverType::Rusanov}>;

int constexpr period = 64; // cells of level 1, in both directions

using Cell = std::array<int, 2>;
using Row  = std::array<double, 6>; // weight, v, delta
using Copy = std::vector<Row>;      // the particles one patch holds in a cell

Cell inBox(Cell cell)
{
    for (auto& i : cell)
        i = (i + period) % period;
    return cell;
}


// cell inside the box -> index a patch sees it under -> the copies of the patches of all ranks
using GhostCells = std::map<Cell, std::map<Cell, std::vector<Copy>>>;

template<typename Select>
GhostCells levelGhosts(CoupledSimulator& sim, Select&& select)
{
    auto& model           = *sim.getHybridModel();
    auto constexpr nbrCol = 3 + std::tuple_size_v<Row>; // patch, index, particle
    std::vector<double> local;
    double patchNbr = 0;
    for (auto& patch :
         model.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(1), model.state.ions))
    {
        for (auto const& p : select(*model.state.ions.begin()))
            for (double const value :
                 {patchNbr, double(p.iCell[0]), double(p.iCell[1]), p.weight, p.v[0], p.v[1],
                  p.v[2], double(p.delta[0]), double(p.delta[1])})
                local.push_back(value);
        ++patchNbr;
    }

    int nbrRanks = 0, size = static_cast<int>(local.size());
    MPI_Comm_size(MPI_COMM_WORLD, &nbrRanks);
    std::vector<int> sizes(nbrRanks), starts(nbrRanks + 1, 0);
    MPI_Allgather(&size, 1, MPI_INT, sizes.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for (int rank = 0; rank < nbrRanks; ++rank)
        starts[rank + 1] = starts[rank] + sizes[rank];
    std::vector<double> all(starts.back());
    MPI_Allgatherv(local.data(), size, MPI_DOUBLE, all.data(), sizes.data(), starts.data(),
                   MPI_DOUBLE, MPI_COMM_WORLD);

    std::map<std::array<int, 4>, Copy> copies; // index, rank, patch
    for (int rank = 0; rank < nbrRanks; ++rank)
        for (int at = starts[rank]; at < starts[rank + 1]; at += nbrCol)
        {
            Row row;
            std::copy_n(all.begin() + at + 3, row.size(), row.begin());
            copies[{int(all[at + 1]), int(all[at + 2]), rank, int(all[at])}].push_back(row);
        }

    GhostCells ghosts;
    for (auto& [key, copy] : copies)
    {
        std::sort(copy.begin(), copy.end());
        Cell const seen{key[0], key[1]};
        ghosts[inBox(seen)][seen].push_back(copy);
    }
    return ghosts;
}


bool hybrid(std::string const& testCase, int const i, int const j)
{
    auto const within = [&](int const i0, int const j0, int const i1, int const j1) {
        return i >= 2 * i0 and i < 2 * (i1 + 1) and j >= 2 * j0 and j < 2 * (j1 + 1);
    };
    if (testCase == "one_direction")
        return within(4, 0, 11, 7) or within(4, 24, 11, 31) or within(18, 0, 25, 7)
               or within(18, 24, 25, 30);
    return within(0, 0, 7, 7) or within(24, 0, 31, 7) or within(0, 24, 7, 31)
           or within(0, 12, 7, 19) or within(24, 12, 30, 19);
}


void expectSameParticles(GhostCells const& ghosts, std::string const& testCase,
                         std::string const& when)
{
    ASSERT_GT(ghosts.size(), 0u) << when;

    // cells seen under several indices: with two hybrid cells facing each other on both sides of
    // them, or not; one period apart along both directions
    int side = 0, corner = 0, bothDirections = 0, differing = 0;
    for (auto const& [cell, images] : ghosts)
    {
        auto const [i, j] = cell;
        ASSERT_FALSE(hybrid(testCase, i, j)) << when << ": not the level of this test";

        auto const& reference = images.begin()->second.front();
        EXPECT_EQ(reference.size(), 10u) << when;
        bool same = true;
        for (auto const& [_, copies] : images)
            for (auto const& copy : copies)
                same = same and copy == reference;
        differing += !same;

        if (images.size() < 2)
            continue;
        auto const isHybrid = [&](int const di, int const dj) {
            auto const [ii, jj] = inBox({i + di, j + dj});
            return hybrid(testCase, ii, jj);
        };
        bool const facing
            = (isHybrid(-2, 0) and isHybrid(2, 0)) or (isHybrid(0, -2) and isHybrid(0, 2));
        ++(facing ? side : corner);
        std::set<int> x, y;
        for (auto const& [seen, _] : images)
            x.insert(seen[0]), y.insert(seen[1]);
        bothDirections += x.size() > 1 and y.size() > 1;
    }
    std::cout << when << ": " << ghosts.size() << " level ghost cells, seen under several indices "
              << side << " on a side, " << corner << " at a corner, " << bothDirections
              << " across both directions; " << differing << " with differing copies\n";
    EXPECT_GT(side, 0) << when;
    EXPECT_GT(corner, 0) << when;
    EXPECT_EQ(bothDirections > 0, testCase == "two_directions") << when;
    EXPECT_EQ(differing, 0) << when;
}


TEST(MHDHybridPeriodicGhosts, TheImagesOfALevelGhostCellHoldTheSameParticles)
{
    auto const* const env = std::getenv("PHARE_TEST_CASE");
    std::string const testCase{env ? env : "one_direction"};
    auto const old = [](auto& pop) -> auto& { return pop.levelGhostParticlesOld(); };

    CoupledSimulator sim{"job_periodic_ghosts"};
    expectSameParticles(levelGhosts(sim, old), testCase, "creation");

    // the new level ghost particles of the step, the old ones of the next
    sim.advance();
    expectSameParticles(levelGhosts(sim, old), testCase, "step");

    std::vector<int> const tagBuffer(sim.hierarchy->getMaxNumberOfLevels(), 1);
    sim.integrator_->griddingAlgorithm()->regridAllFinerLevels(0, tagBuffer, 0, sim.currentTime());
    expectSameParticles(levelGhosts(sim, old), testCase, "regrid");
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    PHARE::SamraiLifeCycle samsam(argc, argv);
    return RUN_ALL_TESTS();
}
