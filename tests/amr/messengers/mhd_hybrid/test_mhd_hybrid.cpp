#include "phare_mpi.hpp"

#include "tests/simulator/per_test.hpp"
#include "tests/amr/messengers/mhd_hybrid/external_field_deck.hpp"

#include "amr/messengers/hybrid_messenger.hpp"
#include "amr/messengers/mhd_hybrid_messenger_strategy.hpp"
#include "core/numerics/moments/moments.hpp"
#include "amr/messengers/mhd_messenger.hpp"
#include "amr/messengers/refinement_config.hpp"
#include "amr/data/field/field_variable_fill_pattern.hpp"
#include "amr/data/field/refine/field_refine_operator.hpp"
#include "amr/data/field/refine/magnetic_composite_refiner.hpp"
#include "amr/data/field/refine/magnetic_refine_patch_strategy.hpp"

#include <SAMRAI/xfer/RefineAlgorithm.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

/*
 * The messenger between an MHD level 0 and a hybrid level 1 (job.py), called directly:
 * - the level ghosts of the hybrid B at a time within the MHD step are the MHD B linearly
 *   interpolated in time, then refined;
 * - each coarse step makes new level ghost particles, drawn independently of the previous ones
 *   and of the neighbouring cells;
 * - a regrid keeps the particles of the cells the level already had, and makes them in the
 *   new ones, and computes the external field on all of them;
 * - the level ghosts of the hybrid E at a time within the MHD step are the E of the MHD level
 *   (the mirror, the hybrid Ohm's law on its state at the start and at the end of its step)
 *   linearly interpolated in time, then refined;
 * - the level ghost moments are the deposits of the old and new level ghost particles weighted by
 *   the fraction of the MHD step elapsed.
 */

using CoupledSimulator = SimulatorTestParam<SimOpts{2, 1, 4, MHDOpts::ReconstructionType::WENOZ,
                                                    MHDOpts::SlopeLimiterType::None,
                                                    MHDOpts::RiemannSolverType::Rusanov}>;

using HybridModel = CoupledSimulator::HybridModel;
using MHDModel    = CoupledSimulator::MHDModel;
using MHDLayout   = MHDModel::gridlayout_type;
using MHDGrid     = MHDModel::grid_type;
using MHDVecField = MHDModel::vecfield_type;
using MHDVecFieldData
    = PHARE::amr::TensorFieldData<1, MHDLayout, MHDGrid, PHARE::core::MHDQuantity>;
using HybridLayout = HybridModel::gridlayout_type;
using HybridGrid   = HybridModel::grid_type;
using HybVecField  = HybridModel::vecfield_type;
using HybVecFieldData
    = PHARE::amr::TensorFieldData<1, HybridLayout, HybridGrid, PHARE::core::HybridQuantity>;
using Strategy      = PHARE::amr::MHDHybridMessengerStrategy<MHDModel, HybridModel>;
using Cell          = std::array<int, 2>;
using Row           = std::array<double, 6>; // weight, v, delta
using CellParticles = std::map<Cell, std::vector<Row>>;

constexpr std::array components{PHARE::core::Component::X, PHARE::core::Component::Y,
                                PHARE::core::Component::Z};

double const kx = 2 * M_PI / 16., ky = 2 * M_PI / 16.;


auto& hybridMessenger(CoupledSimulator& sim)
{
    return dynamic_cast<PHARE::amr::HybridMessenger<HybridModel>&>(
        sim.getMultiPhysicsIntegrator()->messengerWithCoarser(1));
}


// per cell, the particles of a set of arrays of every patch of level 1, sorted
template<typename Select>
CellParticles particlesByCell(CoupledSimulator& sim, std::string const& popName, Select&& select)
{
    auto& model = *sim.getHybridModel();
    auto& ions  = model.state.ions;
    CellParticles cells;
    for (auto& patch : model.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(1), ions))
        for (auto& pop : ions)
            if (pop.name() == popName)
                for (auto const& p : select(pop))
                    cells[p.iCell].push_back(
                        {p.weight, p.v[0], p.v[1], p.v[2], p.delta[0], p.delta[1]});
    for (auto& [_, rows] : cells)
        std::sort(rows.begin(), rows.end());
    return cells;
}

// the same, one map per patch
template<typename Select>
std::vector<CellParticles> particlesByPatch(CoupledSimulator& sim, std::string const& popName,
                                            Select&& select)
{
    auto& model = *sim.getHybridModel();
    auto& ions  = model.state.ions;
    std::vector<CellParticles> patches;
    for (auto& patch : model.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(1), ions))
        for (auto& pop : ions)
            if (pop.name() == popName)
            {
                auto& cells = patches.emplace_back();
                for (auto const& p : select(pop))
                    cells[p.iCell].push_back(
                        {p.weight, p.v[0], p.v[1], p.v[2], p.delta[0], p.delta[1]});
                for (auto& [_, rows] : cells)
                    std::sort(rows.begin(), rows.end());
            }
    return patches;
}

auto const domain   = [](auto& pop) -> auto& { return pop.domainParticles(); };
auto const ghostOld = [](auto& pop) -> auto& { return pop.levelGhostParticlesOld(); };
auto const ghostNew = [](auto& pop) -> auto& { return pop.levelGhostParticlesNew(); };


// the mean position offset in x of the particles of a cell, independent of the fluid state:
// uniform positions make it zero-mean, of variance 1/(12 N)
double meanOffset(std::vector<Row> const& rows)
{
    double sum = 0;
    for (auto const& row : rows)
        sum += row[4] - 0.5;
    return sum / static_cast<double>(rows.size());
}

double pearson(std::vector<double> const& a, std::vector<double> const& b)
{
    auto const n = static_cast<double>(a.size());
    double ma = 0, mb = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        ma += a[i] / n, mb += b[i] / n;
    double sab = 0, saa = 0, sbb = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma) * (a[i] - ma);
        sbb += (b[i] - mb) * (b[i] - mb);
    }
    return sab / std::sqrt(saa * sbb);
}

// correlation of the mean offsets of the cells (i, j) and (i + 1, j) holding particles
void expectNoNeighbourCorrelation(CellParticles const& cells)
{
    std::vector<double> a, b;
    for (auto const& [cell, rows] : cells)
        if (auto const next = cells.find({cell[0] + 1, cell[1]}); next != cells.end())
        {
            a.push_back(meanOffset(rows));
            b.push_back(meanOffset(next->second));
        }
    ASSERT_GT(a.size(), 50u);
    EXPECT_LT(std::abs(pearson(a, b)), 4 / std::sqrt(static_cast<double>(a.size())));
}


// the B of the MHD level 0: Bold := B at t0, then B += the curl of a potential at t1
void setMHDStep(CoupledSimulator& sim, double const t0, double const t1, double const amplitude)
{
    auto& model = *sim.getMHDModel();
    auto& rm    = *model.resourcesManager;
    auto& B     = model.state.B1;
    MHDVecField Bold{PHARE::amr::MHDMessenger<MHDModel>::BOldName,
                     PHARE::core::MHDQuantity::Vector::B1};

    for (auto& patch : rm.enumerate(*sim.hierarchy->getPatchLevel(0), B, Bold))
    {
        auto const layout = PHARE::amr::layoutFromPatch<MHDLayout>(*patch);
        double const dx = layout.meshSize()[0], dy = layout.meshSize()[1];
        auto const Az = [&](int i, int j) {
            return amplitude * std::sin(kx * i * dx) * std::sin(ky * j * dy);
        };
        for (auto const c : components)
            std::copy(B(c).data(), B(c).data() + B(c).size(), Bold(c).data());
        layout.ghost_amr_lcl_idx(B(components[0]), [&](auto const& amr, auto const& lcl) {
            B(components[0])(lcl) += (Az(amr[0], amr[1] + 1) - Az(amr[0], amr[1])) / dy;
        });
        layout.ghost_amr_lcl_idx(B(components[1]), [&](auto const& amr, auto const& lcl) {
            B(components[1])(lcl) -= (Az(amr[0] + 1, amr[1]) - Az(amr[0], amr[1])) / dx;
        });
        layout.ghost_amr_lcl_idx(B(components[2]), [&](auto const& amr, auto const& lcl) {
            B(components[2])(lcl) += amplitude * std::cos(kx * (amr[0] + .5) * dx);
        });
        rm.setTime(Bold, *patch, t0);
        rm.setTime(B, *patch, t1);
    }
}

// the other MHD quantities keep their values, stamped at the end of the step
void stampMHDState(CoupledSimulator& sim, double const t1)
{
    auto& model = *sim.getMHDModel();
    auto& rm    = *model.resourcesManager;
    auto& s     = model.state;
    for (auto& patch : rm.enumerate(*sim.hierarchy->getPatchLevel(0), s.rho, s.rhoV, s.Etot1))
    {
        rm.setTime(s.rho, *patch, t1);
        rm.setTime(s.rhoV, *patch, t1);
        rm.setTime(s.Etot1, *patch, t1);
    }
}


// AMR index of a node of level 1 -> value, for the nodes no patch of level 1 has inside
using GhostValues = std::map<std::array<int, 3>, double>;

// the interiors are those of the components of the hybrid vector field `interior` (B if none)
template<typename Layout, typename VecField>
GhostValues levelGhostValues(CoupledSimulator& sim, auto& rm, VecField& B,
                             std::size_t const hybridGhosts, HybVecField* interior = nullptr)
{
    auto& level = *sim.hierarchy->getPatchLevel(1);
    std::vector<std::array<PHARE::core::Box<int, 2>, 3>> interiors;
    auto& hybV = interior ? *interior : sim.getHybridModel()->state.electromag.B;
    for (auto& patch : level)
    {
        auto const layout = PHARE::amr::layoutFromPatch<HybridLayout>(*patch);
        auto onPatch      = sim.getHybridModel()->resourcesManager->setOnPatch(*patch, hybV);
        interiors.push_back({layout.AMRBoxFor(hybV(components[0])),
                             layout.AMRBoxFor(hybV(components[1])),
                             layout.AMRBoxFor(hybV(components[2]))});
    }
    GhostValues values;
    for (auto& patch : rm.enumerate(level, B))
    {
        auto const layout = PHARE::amr::layoutFromPatch<Layout>(*patch);
        for (std::size_t c = 0; c < 3; ++c)
        {
            auto& field = B(components[c]);
            auto box    = layout.AMRBoxFor(field);
            for (std::size_t d = 0; d < 2; ++d)
            {
                box.lower[d] -= static_cast<int>(hybridGhosts);
                box.upper[d] += static_cast<int>(hybridGhosts);
            }
            layout.amr_lcl_idx(box, [&](auto const& amr, auto const& lcl) {
                for (auto const& interior : interiors)
                    if (PHARE::core::isIn(amr, interior[c]))
                        return;
                values[{static_cast<int>(c), amr[0], amr[1]}] = field(lcl);
            });
        }
    }
    return values;
}


// the shadow ghosts of level 1 refined from the MHD level 0 B as it is, no time interpolation
GhostValues refinedFromLevel0(CoupledSimulator& sim, double const time)
{
    auto& mhd     = *sim.getMHDModel();
    auto& rm      = *mhd.resourcesManager;
    auto& hyb     = *sim.getHybridModel();
    auto& level1  = *sim.hierarchy->getPatchLevel(1);
    auto& B       = mhd.state.B1;
    auto& hybB    = hyb.state.electromag.B;
    auto const id = *rm.getID(B.name());

    // the shadow interior takes the hybrid B, its ghosts are NaN, as the messenger does
    for (auto& patch : hyb.resourcesManager->enumerate(level1, hybB))
    {
        auto onPatch         = rm.setOnPatch(*patch, B);
        auto const hybLayout = PHARE::amr::layoutFromPatch<HybridLayout>(*patch);
        auto const mhdLayout = PHARE::amr::layoutFromPatch<MHDLayout>(*patch);
        for (auto const c : components)
        {
            std::fill(B(c).data(), B(c).data() + B(c).size(),
                      std::numeric_limits<double>::quiet_NaN());
            hybLayout.domain_amr_lcl_idx(hybB(c), [&](auto const& amr, auto const& lcl) {
                B(c)(mhdLayout.AMRToLocal(amr)) = hybB(c)(lcl);
            });
        }
    }

    PHARE::amr::MagneticRefinePatchStrategy<MHDVecFieldData, MHDModel::boundary_manager_type>
        strategy{*mhd.boundaryManager};
    strategy.registerIDs(id);
    SAMRAI::xfer::RefineAlgorithm algo;
    algo.registerRefine(
        id, id, id,
        std::make_shared<PHARE::amr::KernelVecFieldRefineOperator<MHDVecFieldData>>(
            PHARE::amr::makeMagneticRefineKernel<MHDLayout, MHDGrid>(
                PHARE::amr::RefinementConfig{}.order, PHARE::amr::RefinementLimiter{})),
        std::make_shared<PHARE::amr::TensorFieldFillPattern<2>>());
    algo.createSchedule(sim.hierarchy->getPatchLevel(1), 0, sim.hierarchy, &strategy)
        ->fillData(time);

    return levelGhostValues<MHDLayout>(sim, rm, B, HybridLayout::options.field_ghost_width);
}


TEST(MHDHybridMessenger, BLevelGhostsAreLinearInTimeBetweenTheMHDStates)
{
    CoupledSimulator sim;
    auto& hyb         = *sim.getHybridModel();
    auto& hybB        = hyb.state.electromag.B;
    auto& level1      = *sim.hierarchy->getPatchLevel(1);
    double const t0   = sim.currentTime();
    double const dt   = sim.timeStep();
    double const t1   = t0 + dt;
    auto& mhd         = *sim.getMHDModel();
    auto& B           = mhd.state.B1;
    auto& rm          = *mhd.resourcesManager;
    auto const ghosts = HybridLayout::options.field_ghost_width;

    setMHDStep(sim, t0, t1, 0.05);
    stampMHDState(sim, t1);

    MHDVecField Bold{PHARE::amr::MHDMessenger<MHDModel>::BOldName,
                     PHARE::core::MHDQuantity::Vector::B1};
    std::vector<GhostValues> coupledAt;
    for (double const alpha : {0., 0.5, 1.})
    {
        double const time = t0 + alpha * dt;
        hybridMessenger(sim).fillMagneticGhosts(hybB, level1, time);
        auto const coupled
            = levelGhostValues<HybridLayout>(sim, *hyb.resourcesManager, hybB, ghosts);
        coupledAt.push_back(coupled);

        // the reference: level 0 B set to the interpolated value, then refined as it is
        std::vector<std::vector<double>> saved;
        for (auto& patch : rm.enumerate(*sim.hierarchy->getPatchLevel(0), B, Bold))
            for (auto const c : components)
            {
                saved.emplace_back(B(c).data(), B(c).data() + B(c).size());
                for (std::size_t i = 0; i < B(c).size(); ++i)
                    B(c).data()[i] = (1. - alpha) * Bold(c).data()[i] + alpha * B(c).data()[i];
            }
        auto const reference = refinedFromLevel0(sim, time);
        std::size_t k        = 0;
        for (auto& patch : rm.enumerate(*sim.hierarchy->getPatchLevel(0), B))
            for (auto const c : components)
                std::copy(saved[k].begin(), saved[k].end(), B(c).data()), ++k;

        ASSERT_EQ(coupled.size(), reference.size());
        ASSERT_GT(coupled.size(), 0u);
        double maxDiff = 0;
        for (auto const& [node, value] : coupled)
        {
            ASSERT_TRUE(std::isfinite(value));
            maxDiff = std::max(maxDiff, std::abs(value - reference.at(node)));
        }
        EXPECT_LT(maxDiff, 1e-14) << "alpha = " << alpha;
    }

    double change = 0;
    for (auto const& [node, value] : coupledAt[0])
        change = std::max(change, std::abs(coupledAt[2].at(node) - value));
    EXPECT_GT(change, 1e-3);
}


TEST(MHDHybridMessenger, EachCoarseStepMakesIndependentLevelGhostParticles)
{
    CoupledSimulator sim;
    auto& hyb       = *sim.getHybridModel();
    auto& level1    = *sim.hierarchy->getPatchLevel(1);
    double const t0 = sim.currentTime();
    double const t1 = t0 + sim.timeStep();

    // the same MHD state, stamped at the end of a step
    setMHDStep(sim, t0, t1, 0.);
    stampMHDState(sim, t1);

    hybridMessenger(sim).firstStep(hyb, level1, t0, t0, t1);
    auto const firstNew = particlesByCell(sim, "protons", ghostNew);
    hybridMessenger(sim).firstStep(hyb, level1, t0, t0, t1);

    for (auto const& pop : {"protons", "heavy"})
    {
        auto const domainCells = particlesByCell(sim, pop, domain);
        auto const oldCells    = particlesByCell(sim, pop, ghostOld);
        auto const newCells    = particlesByCell(sim, pop, ghostNew);

        // the same cells, the same state, other draws
        ASSERT_EQ(oldCells.size(), newCells.size());
        std::vector<double> before, after;
        for (auto const& [cell, rows] : oldCells)
        {
            auto const& next = newCells.at(cell);
            ASSERT_EQ(rows.size(), next.size());
            EXPECT_NE(rows, next);
            before.push_back(meanOffset(rows));
            after.push_back(meanOffset(next));
        }
        EXPECT_LT(std::abs(pearson(before, after)),
                  4 / std::sqrt(static_cast<double>(before.size())));

        expectNoNeighbourCorrelation(domainCells);
        expectNoNeighbourCorrelation(oldCells);

        // two patches holding the same level ghost cell hold the same particles
        auto const patches = particlesByPatch(sim, pop, ghostNew);
        for (std::size_t a = 0; a < patches.size(); ++a)
            for (std::size_t b = a + 1; b < patches.size(); ++b)
                for (auto const& [cell, rows] : patches[a])
                    if (auto const other = patches[b].find(cell); other != patches[b].end())
                    {
                        EXPECT_EQ(rows, other->second);
                    }
    }

    // the second step draws from the next state index
    EXPECT_NE(firstNew, particlesByCell(sim, "protons", ghostNew));
}


// the generators depend on the cell and the index of the MHD state only
TEST(MHDHybridMessenger, LevelGhostParticlesDependOnTheStateIndexOnly)
{
    auto const firstStepParticles = [](double const dt) {
        CoupledSimulator sim;
        auto& hyb       = *sim.getHybridModel();
        double const t0 = sim.currentTime();
        setMHDStep(sim, t0, t0 + dt, 0.);
        stampMHDState(sim, t0 + dt);
        hybridMessenger(sim).firstStep(hyb, *sim.hierarchy->getPatchLevel(1), t0, t0, t0 + dt);
        return particlesByCell(sim, "protons", ghostNew);
    };
    auto const a = firstStepParticles(1e-3);
    auto const b = firstStepParticles(1e-3);
    ASSERT_GT(a.size(), 0u);
    EXPECT_EQ(a, b);
}


// a second bump of Bz, away from the first, is tagged: level 1 gets cells it had not
void regridOnASecondBump(CoupledSimulator& sim)
{
    auto& hierarchy = *sim.hierarchy;
    double const t0 = sim.currentTime();

    auto& model = *sim.getMHDModel();
    auto& rm    = *model.resourcesManager;
    auto& B     = model.state.B1;
    MHDVecField Bold{PHARE::amr::MHDMessenger<MHDModel>::BOldName,
                     PHARE::core::MHDQuantity::Vector::B1};
    for (auto& patch : rm.enumerate(*hierarchy.getPatchLevel(0), B, Bold))
    {
        auto const layout = PHARE::amr::layoutFromPatch<MHDLayout>(*patch);
        double const dx = layout.meshSize()[0], dy = layout.meshSize()[1];
        layout.ghost_amr_lcl_idx(B(components[2]), [&](auto const& amr, auto const& lcl) {
            double const x = (amr[0] + .5) * dx - 12., y = (amr[1] + .5) * dy - 12.;
            double const r2 = (x * x + y * y) / (1.5 * 1.5);
            if (r2 < 1)
            {
                B(components[2])(lcl) += 0.6 * (1 - r2) * (1 - r2) * (1 - r2);
                Bold(components[2])(lcl) = B(components[2])(lcl);
            }
        });
    }

    std::vector<int> const tagBuffer(hierarchy.getMaxNumberOfLevels(), 1);
    sim.integrator_->griddingAlgorithm()->regridAllFinerLevels(0, tagBuffer, 0, t0);
}


TEST(MHDHybridMessenger, RegridKeepsTheParticlesOfTheCellsTheLevelHad)
{
    CoupledSimulator sim;
    auto& hierarchy = *sim.hierarchy;

    std::map<std::string, CellParticles> domainBefore, ghostBefore;
    for (auto const& pop : {"protons", "heavy"})
    {
        domainBefore[pop] = particlesByCell(sim, pop, domain);
        // a level ghost cell is held by every patch whose ghost box covers it, all alike
        for (auto const& patch : particlesByPatch(sim, pop, ghostOld))
            ghostBefore[pop].insert(patch.begin(), patch.end());
    }

    regridOnASecondBump(sim);

    for (auto const& pop : {"protons", "heavy"})
    {
        auto const domainAfter = particlesByCell(sim, pop, domain);
        auto const ghostAfter  = particlesByPatch(sim, pop, ghostOld);

        std::size_t kept = 0, made = 0;
        for (auto const& [cell, rows] : domainAfter)
        {
            if (auto const before = domainBefore[pop].find(cell); before != domainBefore[pop].end())
            {
                EXPECT_EQ(rows, before->second);
                ++kept;
            }
            else
            {
                EXPECT_EQ(rows.size(), 20u);
                ++made;
            }
        }
        EXPECT_GT(kept, 0u);
        EXPECT_GT(made, 0u);

        // level ghost cells the level already had keep their particles
        std::size_t keptGhosts = 0, ghosts = 0;
        for (auto const& patch : ghostAfter)
            for (auto const& [cell, rows] : patch)
            {
                ++ghosts;
                if (auto const before = ghostBefore[pop].find(cell);
                    before != ghostBefore[pop].end())
                {
                    EXPECT_EQ(rows, before->second);
                    ++keptGhosts;
                }
                else
                    EXPECT_EQ(rows.size(), 20u);
            }
        EXPECT_GT(keptGhosts, 0u);
        EXPECT_GT(ghosts, keptGhosts);
    }

    // B of the regridded level: div free, its new faces matching the kept ones
    auto& hyb     = *sim.getHybridModel();
    auto& hybB    = hyb.state.electromag.B;
    double maxDiv = 0;
    for (auto& patch : hyb.resourcesManager->enumerate(*hierarchy.getPatchLevel(1), hybB))
    {
        auto const layout = PHARE::amr::layoutFromPatch<HybridLayout>(*patch);
        double const dx = layout.meshSize()[0], dy = layout.meshSize()[1];
        auto const& Bx = hybB(components[0]);
        auto const& By = hybB(components[1]);
        layout.amr_lcl_idx(layout.AMRBox(), [&](auto const& amr, auto const& lcl) {
            auto const i = lcl[0], j = lcl[1];
            maxDiv = std::max(
                maxDiv, std::abs((Bx(i + 1, j) - Bx(i, j)) / dx + (By(i, j + 1) - By(i, j)) / dy));
        });
    }
    EXPECT_LT(maxDiv, 1e-10);
}


// mass, momentum and ion energy per cell of level 0, from the particles of level 1 or from the MHD
// state; the cells level 1 covers. The same on every rank.
struct Cells
{
    static int constexpr n = 32;
    using Values           = std::array<double, 5>;

    std::vector<Values> ofParticles = std::vector<Values>(n * n);
    std::vector<Values> ofMHD       = std::vector<Values>(n * n);
    std::vector<double> covered     = std::vector<double>(n * n);
    std::vector<double> state = std::vector<double>(n * n * 8); // the MHD state itself, B1 last
    int nbrPatches            = 0;
};

Cells cellsOf(CoupledSimulator& sim)
{
    double constexpr gamma = 5. / 3., Te = 0.1; // of the job; one charge per unit mass
    auto& mhd = *sim.getMHDModel();
    auto& hyb = *sim.getHybridModel();
    Cells cells;
    auto const index = [](int const i, int const j) { return i * Cells::n + j; };

    for (auto& patch :
         hyb.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(1), hyb.state.ions))
    {
        auto const layout = PHARE::amr::layoutFromPatch<HybridLayout>(*patch);
        layout.amr_lcl_idx(layout.AMRBox(), [&](auto const& cell, auto const&) {
            cells.covered[index(cell[0] / 2, cell[1] / 2)] = 1;
        });
        for (auto const& pop : hyb.state.ions)
            for (auto const& particle : pop.domainParticles())
            {
                auto& cell = cells.ofParticles[index(particle.iCell[0] / 2, particle.iCell[1] / 2)];
                auto const& v     = particle.v;
                double const mass = pop.mass() * particle.weight * layout.cellVolume();
                cell[0] += mass;
                for (std::size_t c = 0; c < 3; ++c)
                    cell[1 + c] += mass * v[c];
                cell[4] += 0.5 * mass * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            }
    }

    auto& s = mhd.state;
    for (auto& patch : mhd.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(0), s.rho,
                                                       s.rhoV, s.Etot1, s.B1))
    {
        using MQ          = PHARE::core::MHDQuantity::Scalar;
        auto const layout = PHARE::amr::layoutFromPatch<MHDLayout>(*patch);
        layout.domain_amr_lcl_idx(s.rho, [&](auto const& amr, auto const& lcl) {
            auto const i = lcl.template as<std::size_t>();
            std::array<double, 3> const B{
                MHDLayout::project<MQ::Bx, MQ::rho>(s.B1(components[0]), i),
                MHDLayout::project<MQ::By, MQ::rho>(s.B1(components[1]), i),
                MHDLayout::project<MQ::Bz, MQ::rho>(s.B1(components[2]), i)};
            double const others
                = 0.5 * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]) + Te * s.rho(lcl) / (gamma - 1.);
            auto const at = index(amr[0], amr[1]);
            std::array<double, 8> const state{s.rho(lcl),
                                              s.rhoV(components[0])(lcl),
                                              s.rhoV(components[1])(lcl),
                                              s.rhoV(components[2])(lcl),
                                              s.Etot1(lcl),
                                              B[0],
                                              B[1],
                                              B[2]};
            std::copy(state.begin(), state.end(), cells.state.begin() + 8 * at);
            for (std::size_t q = 0; q < 5; ++q)
                cells.ofMHD[at][q] = (state[q] - (q == 4 ? others : 0.)) * layout.cellVolume();
        });
    }

    auto const sum = [](double* data, std::size_t const size) {
        MPI_Allreduce(MPI_IN_PLACE, data, static_cast<int>(size), MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
    };
    sum(cells.ofParticles.front().data(), 5 * cells.ofParticles.size());
    sum(cells.ofMHD.front().data(), 5 * cells.ofMHD.size());
    sum(cells.covered.data(), cells.covered.size());
    sum(cells.state.data(), cells.state.size());
    cells.nbrPatches = sim.hierarchy->getPatchLevel(1)->getGlobalNumberOfPatches();
    return cells;
}

// Bz of level 0 with one bump, centred on (x0, y0), then a regrid: level 1 moves there
void moveLevel1To(CoupledSimulator& sim, double const x0, double const y0)
{
    auto& model = *sim.getMHDModel();
    auto& B     = model.state.B1;
    for (auto& patch : model.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(0), B))
    {
        auto const layout = PHARE::amr::layoutFromPatch<MHDLayout>(*patch);
        double const dx = layout.meshSize()[0], dy = layout.meshSize()[1];
        layout.ghost_amr_lcl_idx(B(components[2]), [&](auto const& amr, auto const& lcl) {
            double const x        = std::remainder((amr[0] + .5) * dx - x0, 16.);
            double const y        = std::remainder((amr[1] + .5) * dy - y0, 16.);
            double const r        = 1 - (x * x + y * y) / (1.5 * 1.5);
            B(components[2])(lcl) = r > 0 ? 0.6 * r * r * r : 0.;
        });
    }
    std::vector<int> const tagBuffer(sim.hierarchy->getMaxNumberOfLevels(), 1);
    sim.integrator_->griddingAlgorithm()->regridAllFinerLevels(0, tagBuffer, 0, sim.currentTime());
}


// The cells that stop being hybrid take the mass, momentum and energy of the particles they lose:
// all of level 1 leaves; a part of it does, a block with a concave corner; it crosses the periodic
// border. In one patch and in several. B1 and the other cells do not change.
TEST(MHDHybridMessenger, CellsThatStopBeingHybridKeepTheMassMomentumAndEnergyOfTheirParticles)
{
    external_field_deck::JobDict const job{"job"};

    for (int const largest : {32, 8})
        for (auto const& [x0, y0] : {std::pair{12., 12.}, {5.2, 5.2}, {15.6, 4.4}})
        {
            PHARE::initializer::PHAREDictHandler::INSTANCE()
                .dict()["simulation"]["AMR"]["largest_patch_size"]
                = std::vector<int>{largest, largest};
            CoupledSimulator sim;
            moveLevel1To(sim, x0, y0);
            sim.advance();

            // Bz changes first: only the regrid is between `before` and `after`
            auto const target = std::pair{x0 > 8 ? 4. : x0 + 1.6, y0 > 8 ? 4. : y0 + 1.1};
            Cells before;
            {
                auto& model = *sim.getMHDModel();
                auto& B     = model.state.B1;
                for (auto& patch :
                     model.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(0), B))
                    std::fill(B(components[2]).data(),
                              B(components[2]).data() + B(components[2]).size(), 0.);
                before = cellsOf(sim);
            }
            moveLevel1To(sim, target.first, target.second);
            auto const after = cellsOf(sim);

            Cells::Values error{}, scale{}, smoothed{};
            int leaving = 0, staying = 0;
            for (std::size_t i = 0; i < before.covered.size(); ++i)
            {
                bool const was = before.covered[i] > 0, is = after.covered[i] > 0;
                staying += was and is;
                if (was and !is)
                {
                    ++leaving;
                    for (std::size_t q = 0; q < 5; ++q)
                    {
                        // the bump of Bz is in the total energy of neither state read here
                        error[q] += after.ofMHD[i][q] - before.ofParticles[i][q];
                        smoothed[q] += before.ofMHD[i][q] - before.ofParticles[i][q];
                        scale[q] += std::abs(before.ofParticles[i][q]);
                    }
                }
                else
                    for (std::size_t q = 0; q < 5; ++q)
                        EXPECT_EQ(after.state[8 * i + q], before.state[8 * i + q]);
                for (std::size_t q = 5; q < 7; ++q)
                    EXPECT_EQ(after.state[8 * i + q], before.state[8 * i + q]);
            }
            auto const label = "patches of at most " + std::to_string(largest) + ", "
                               + std::to_string(before.nbrPatches) + " of them, "
                               + std::to_string(leaving) + " cells leave, "
                               + std::to_string(staying) + " stay";
            std::cout << label << ": mass " << error[0] / scale[0] << " (smoothed "
                      << smoothed[0] / scale[0] << "), energy " << error[4] / scale[4] << "\n";
            EXPECT_GT(leaving, 0) << label;
            for (std::size_t q = 0; q < 5; ++q)
                EXPECT_LT(std::abs(error[q]), 1e-13 * std::max(scale[q], scale[0])) << label << q;
            // the values of the synchronization would not do
            EXPECT_GT(std::abs(smoothed[0]), 1e-8 * scale[0]) << label;
        }
}


// each model computes the external field on its own levels: on the cells new to level 1, which were
// on the MHD level only, the hybrid one is there too, and is that of the mesh of level 1
TEST(MHDHybridMessenger, RegridGivesTheNewCellsTheExternalFieldOfTheirLevel)
{
    using namespace external_field_deck;
    DipoleLattice const lattice{{8.06, 7.93}, {3., -4.}, 1.};
    JobDict const job{"job"};
    setExternalField(lattice);

    CoupledSimulator sim;

    // the cells of level 1, after the check of B0 on every node, ghosts included, of both levels
    auto const checkedCells = [&]() {
        std::set<Cell> cells;
        double error = 0, largest = 0;
        auto const check = [&](auto& model, int const levelNumber, auto const layoutOf) {
            auto& B0 = model.externalFieldManager.state().B0();
            for (auto& patch :
                 model.resourcesManager->enumerate(*sim.hierarchy->getPatchLevel(levelNumber), B0))
            {
                auto const layout = layoutOf(*patch);
                double const h    = layout.meshSize()[0];
                for (std::size_t c = 0; c < 3; ++c)
                    layout.ghost_amr_lcl_idx(B0[c], [&](auto const& amr, auto const& lcl) {
                        double const x        = (amr[0] + (c == 0 ? 0. : 0.5)) * h;
                        double const y        = (amr[1] + (c == 1 ? 0. : 0.5)) * h;
                        double const expected = curlOf(lattice, x, y, h)[c];
                        double const d        = std::abs(B0[c](lcl) - expected);
                        error   = std::isnan(d) ? std::numeric_limits<double>::infinity()
                                                : std::max(error, d);
                        largest = std::max(largest, std::abs(expected));
                    });
                if (levelNumber == 1)
                    layout.amr_lcl_idx(layout.AMRBox(), [&](auto const& cell, auto const&) {
                        cells.insert({cell[0], cell[1]});
                    });
            }
        };
        check(*sim.getMHDModel(), 0,
              [](auto& p) { return PHARE::amr::layoutFromPatch<MHDLayout>(p); });
        check(*sim.getHybridModel(), 1,
              [](auto& p) { return PHARE::amr::layoutFromPatch<HybridLayout>(p); });
        EXPECT_GT(largest, 0.1);
        EXPECT_LT(error, 1e-11);
        return cells;
    };

    auto const before = checkedCells();
    regridOnASecondBump(sim);
    auto const after = checkedCells();

    std::vector<Cell> made;
    std::ranges::set_difference(after, before, std::back_inserter(made));
    EXPECT_GT(made.size(), 0u);
}


// the level ghosts of the hybrid E of level 1 refined from the mirror E of level 0 set to its
// value at alpha, no time interpolation in the schedule
GhostValues refinedFromMirror(CoupledSimulator& sim, double const alpha, double const time)
{
    auto& hyb     = *sim.getHybridModel();
    auto& rm      = *hyb.resourcesManager;
    auto& E       = hyb.state.electromag.E;
    auto& level0  = *sim.hierarchy->getPatchLevel(0);
    auto& level1  = *sim.hierarchy->getPatchLevel(1);
    auto const qE = PHARE::core::HybridQuantity::Vector::E;
    HybVecField mirror{E.name(), qE}, mirrorOld{PHARE::amr::HybridSubstepStartNames::E, qE};

    std::vector<std::vector<double>> saved;
    for (auto& patch : rm.enumerate(level0, mirror, mirrorOld))
        for (auto const c : components)
        {
            saved.emplace_back(mirror(c).data(), mirror(c).data() + mirror(c).size());
            for (std::size_t i = 0; i < mirror(c).size(); ++i)
                mirror(c).data()[i]
                    = (1. - alpha) * mirrorOld(c).data()[i] + alpha * mirror(c).data()[i];
        }

    // the ghost nodes of E are NaN, the refinement fills those
    for (auto& patch : rm.enumerate(level1, E))
    {
        auto const layout = PHARE::amr::layoutFromPatch<HybridLayout>(*patch);
        for (auto const c : components)
        {
            auto const domain = layout.AMRBoxFor(E(c));
            layout.ghost_amr_lcl_idx(E(c), [&](auto const& amr, auto const& lcl) {
                if (!PHARE::core::isIn(amr, domain))
                    E(c)(lcl) = std::numeric_limits<double>::quiet_NaN();
            });
        }
    }

    auto const eId      = *rm.getID(E.name());
    auto const mirrorId = *rm.getID(mirror.name());
    SAMRAI::xfer::RefineAlgorithm algo;
    algo.registerRefine(
        eId, mirrorId, eId,
        std::make_shared<PHARE::amr::KernelVecFieldRefineOperator<HybVecFieldData>>(
            PHARE::amr::makeRefineKernel<HybridLayout, HybridGrid>(
                PHARE::amr::RefinementConfig{}.order, PHARE::amr::RefinementLimiter{})),
        std::make_shared<PHARE::amr::TensorFieldFillPattern<2>>());
    algo.createSchedule(sim.hierarchy->getPatchLevel(1), nullptr, 0, sim.hierarchy)->fillData(time);

    std::size_t k = 0;
    for (auto& patch : rm.enumerate(level0, mirror))
        for (auto const c : components)
            std::copy(saved[k].begin(), saved[k].end(), mirror(c).data()), ++k;

    return levelGhostValues<HybridLayout>(sim, rm, E, HybridLayout::options.field_ghost_width, &E);
}


TEST(MHDHybridMessenger, ELevelGhostsAreLinearInTimeBetweenTheMirrors)
{
    CoupledSimulator sim;
    auto& hyb       = *sim.getHybridModel();
    auto& E         = hyb.state.electromag.E;
    auto& level1    = *sim.hierarchy->getPatchLevel(1);
    double const t0 = sim.currentTime();
    double const dt = sim.timeStep();
    double const t1 = t0 + dt;

    // the MHD state at the start and at the end of a step, the mirrors made from them
    setMHDStep(sim, t0, t1, 0.05);
    stampMHDState(sim, t1);
    hybridMessenger(sim).firstStep(hyb, level1, t0, t0, t1);

    std::vector<GhostValues> coupledAt;
    for (double const alpha : {0., 0.5, 1.})
    {
        double const time = t0 + alpha * dt;
        hybridMessenger(sim).fillElectricGhosts(E, level1, time);
        auto const coupled = levelGhostValues<HybridLayout>(
            sim, *hyb.resourcesManager, E, HybridLayout::options.field_ghost_width, &E);
        coupledAt.push_back(coupled);
        auto const reference = refinedFromMirror(sim, alpha, time);

        ASSERT_EQ(coupled.size(), reference.size());
        ASSERT_GT(coupled.size(), 0u);
        double maxDiff = 0;
        for (auto const& [node, value] : coupled)
        {
            ASSERT_TRUE(std::isfinite(value));
            maxDiff = std::max(maxDiff, std::abs(value - reference.at(node)));
        }
        EXPECT_LT(maxDiff, 1e-14) << "alpha = " << alpha;
    }

    double change = 0;
    for (auto const& [node, value] : coupledAt[0])
        change = std::max(change, std::abs(coupledAt[2].at(node) - value));
    EXPECT_GT(change, 1e-3);
}


// the moments of each population of level 1 deposited from the level ghost particles at `time`
std::vector<double> levelGhostMoments(CoupledSimulator& sim, double const time)
{
    auto& hyb    = *sim.getHybridModel();
    auto& ions   = hyb.state.ions;
    auto& level1 = *sim.hierarchy->getPatchLevel(1);
    for (auto& patch : hyb.resourcesManager->enumerate(level1, ions))
        PHARE::core::resetMoments(ions);
    hybridMessenger(sim).fillIonPopMomentGhosts(ions, level1, time);

    std::vector<double> moments;
    for (auto& patch : hyb.resourcesManager->enumerate(level1, ions))
        for (auto& pop : ions)
        {
            auto const& n = pop.particleDensity();
            moments.insert(moments.end(), n.data(), n.data() + n.size());
            for (auto const c : components)
                moments.insert(moments.end(), pop.flux()(c).data(),
                               pop.flux()(c).data() + pop.flux()(c).size());
        }
    return moments;
}


TEST(MHDHybridMessenger, LevelGhostMomentsWeighTheOldAndNewParticlesByTheElapsedFraction)
{
    CoupledSimulator sim;
    auto& hyb       = *sim.getHybridModel();
    auto& level1    = *sim.hierarchy->getPatchLevel(1);
    double const t0 = sim.currentTime();
    double const dt = sim.timeStep();
    double const t1 = t0 + dt;

    setMHDStep(sim, t0, t1, 0.);
    stampMHDState(sim, t1);
    hybridMessenger(sim).firstStep(hyb, level1, t0, t0, t1);

    auto const old     = levelGhostMoments(sim, t0);
    auto const now     = levelGhostMoments(sim, t1);
    auto const quarter = levelGhostMoments(sim, t0 + 0.25 * dt);
    ASSERT_EQ(old.size(), quarter.size());

    double maxDiff = 0, change = 0;
    for (std::size_t i = 0; i < old.size(); ++i)
    {
        maxDiff = std::max(maxDiff, std::abs(quarter[i] - (0.75 * old[i] + 0.25 * now[i])));
        change  = std::max(change, std::abs(now[i] - old[i]));
    }
    EXPECT_LT(maxDiff, 1e-13);
    EXPECT_GT(change, 1e-3); // other draws
}


// what a run with both models does not support is refused, and not looked at with one model;
// first, ideal MHD
TEST(MHDHybridConfig, IdealMHDWithBothModelsIsRefused)
{
    using PHARE::amr::MHDHybridConfig;
    using Models = std::vector<std::string>;

    auto const dictOf = [](Models const& models, bool const hall) {
        PHARE::initializer::PHAREDict dict;
        dict["simulation"]["models"]                    = models;
        dict["simulation"]["algo"]["fv_method"]["hall"] = hall;
        return dict;
    };

    EXPECT_THROW(MHDHybridConfig::FROM(dictOf({"MHDModel", "HybridModel"}, false)),
                 std::runtime_error);
    EXPECT_NO_THROW(MHDHybridConfig::FROM(dictOf({"MHDModel", "HybridModel"}, true)));
    EXPECT_NO_THROW(MHDHybridConfig::FROM(dictOf({"MHDModel"}, false)));
    EXPECT_NO_THROW(MHDHybridConfig::FROM(dictOf({"HybridModel"}, false)));
}

TEST(MHDHybridConfig, WhatOnlyOneModelSupportsIsRefusedWithBothModels)
{
    using PHARE::amr::MHDHybridConfig;
    using PHARE::initializer::PHAREDict;
    using Models = std::vector<std::string>;

    auto const externalField
        = [](PHARE::core::ExternalFieldUpdaterType const type, bool const isTimeDependent) {
              return [=](PHAREDict& sim) {
                  sim["external_field"]["type"]              = static_cast<int>(type);
                  sim["external_field"]["is_time_dependent"] = isTimeDependent;
              };
          };
    using PHARE::core::BoundaryType;
    using PHARE::core::ExternalFieldUpdaterType;
    auto const face = [](BoundaryType const type) {
        return [=](PHAREDict& sim) {
            sim["grid"]["periodicities"]["y"]                  = false;
            sim["grid"]["domain_boundaries"]["ylower"]["type"] = static_cast<int>(type);
        };
    };

    std::map<std::string, std::function<void(PHAREDict&)>> const refused{
        {"dipole", externalField(ExternalFieldUpdaterType::Dipole, false)},
        {"time dependent external field",
         externalField(ExternalFieldUpdaterType::UserDefined, true)},
        {"planet", [](auto& sim) { sim["planet"]["radius"] = 1.; }},
        {"dipole with a periodic direction",
         [=](auto& sim) {
             externalField(ExternalFieldUpdaterType::Dipole, false)(sim);
             sim["grid"]["periodicities"]["x"] = false;
         }},
        {"reflective face", face(BoundaryType::Reflective)},
        {"hybrid inflow face", face(BoundaryType::SuperMagnetofastHybridInflow)},
        {"Hall limiter of the hybrid levels only",
         [](auto& sim) { sim["electrons"]["hall_limiter_coefficient"] = 0.1; }},
        {"other density floor in MHD",
         [](auto& sim) { sim["algo"]["fv_method"]["density_floor"] = 0.1; }},
        {"ion source",
         [](auto& sim) {
             sim["ions"]["nbrPopulations"]           = std::size_t{2};
             sim["ions"]["pop0"]["mass"]             = 1.;
             sim["ions"]["pop1"]["source"]["weight"] = 0.1;
         }},
    };

    auto const configOf = [](Models const& models, auto&& change) {
        PHAREDict dict;
        auto& sim                         = dict["simulation"];
        sim["models"]                     = models;
        sim["dimension"]                  = 2;
        sim["algo"]["fv_method"]["hall"]  = true;
        sim["grid"]["periodicities"]["x"] = true;
        sim["grid"]["periodicities"]["y"] = true;
        // what every deck gives
        for (auto* const hallTerm : {&sim["electrons"], &sim["algo"]["fv_method"]})
        {
            (*hallTerm)["density_floor"]            = 0.05;
            (*hallTerm)["hall_limiter_coefficient"] = 0.;
        }
        change(sim);
        return MHDHybridConfig::FROM(dict);
    };

    EXPECT_NO_THROW(configOf({"MHDModel", "HybridModel"}, [](auto&) {}));
    EXPECT_NO_THROW(configOf({"MHDModel", "HybridModel"},
                             externalField(ExternalFieldUpdaterType::UserDefined, false)));
    EXPECT_NO_THROW(configOf({"MHDModel", "HybridModel"}, [](auto& sim) {
        sim["electrons"]["hall_limiter_coefficient"]         = 0.1;
        sim["algo"]["fv_method"]["hall_limiter_coefficient"] = 0.1;
    }));
    for (auto const type : {BoundaryType::Open, BoundaryType::SuperMagnetofastInflow})
        EXPECT_NO_THROW(configOf({"MHDModel", "HybridModel"}, face(type)));
    EXPECT_NO_THROW(configOf({"MHDModel", "HybridModel"}, [&](auto& sim) {
        externalField(ExternalFieldUpdaterType::Dipole, false)(sim);
        sim["grid"]["periodicities"]["x"] = false;
        sim["grid"]["periodicities"]["y"] = false;
    }));
    for (auto const& [name, change] : refused)
    {
        EXPECT_THROW(configOf({"MHDModel", "HybridModel"}, change), std::runtime_error) << name;
        EXPECT_NO_THROW(configOf({"HybridModel"}, change)) << name;
    }
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    PHARE::SamraiLifeCycle samsam(argc, argv);
    return RUN_ALL_TESTS();
}
