#ifndef PHARE_FK_LEVEL_INITIALIZER_HPP
#define PHARE_FK_LEVEL_INITIALIZER_HPP

#include "core/numerics/ampere/ampere_maxwell.hpp"
#include "core/numerics/pusher/half_step_leapfrog.hpp"

#include "amr/fk/composite_levels.hpp"
#include "amr/fk/composite_operator.hpp"
#include "amr/fk/hierarchy_levels.hpp"
#include "amr/fk/new_level_fill.hpp"
#include "amr/data/field/refine/magnetic_refine_patch_strategy.hpp"
#include "amr/data/tensorfield/tensor_field_data.hpp"
#include "amr/messengers/messenger.hpp"
#include "amr/messengers/hybrid_messenger.hpp"
#include "amr/resources_manager/amr_utils.hpp"
#include "amr/solvers/solver_fk.hpp"
#include "amr/solvers/fk_particles.hpp"
#include "amr/solvers/solver_field_evolvers.hpp"
#include "amr/physical_models/physical_model.hpp"
#include "amr/level_initializer/level_initializer.hpp"

#include "initializer/data_provider.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace PHARE::solver
{
/**
 * @brief FKLevelInitializer initializes the root level of a fully kinetic model with what the
 * first step of SolverFK reads. Particles (x^0, v^0) and B^0 are loaded, E^0 = 0, then
 *  - the particles move half a step ahead, x^{1/2} = x^0 + (dt/2) v^0,
 *  - E moves half a step back, E^{-1/2} = E^0 - (dt/2) c^2 (curl B^0 - J), J being the current of
 *    the paths x^{-1/2} -> x^0.
 * The Gauss residual is then the one of t=0, minus c^2 times the charge density of the particles
 * loaded. It is zero if the species are loaded at the same positions (init "position_seed" of the
 * populations).
 *
 * SolverEcsim needs the same particles, but E and B at the same time: E stays E^0.
 *
 * With ECsim there may be finer levels. Their B comes from the coarser level, without divergence
 * and with the same flux through each coarse face; their E^0 is the user's; they have no particle.
 * Once all the levels exist (SolverEcsim::onNewLevels) the solver makes their fields agree, and
 * moves the particles of level 0 to the finest level where they are: positions and velocities at
 * t = 0 do not depend on the levels.
 *
 * During the run a new level gets E and B from the level it replaces, where that one was, and from
 * the coarser one elsewhere: B as at t = 0, E as on the borders. The solver keeps the particles.
 */
template<typename FKModel>
class FKLevelInitializer : public LevelInitializer<typename FKModel::amr_types>
{
    using amr_types                 = FKModel::amr_types;
    using level_ptr                 = amr_types::level_ptr;
    using hierarchy_ptr             = amr_types::hierarchy_ptr;
    using IPhysicalModelT           = IPhysicalModel<amr_types>;
    using Messenger                 = amr::HybridMessenger<FKModel>;
    using GridLayoutT               = FKModel::gridlayout_type;
    static constexpr auto dimension = GridLayoutT::dimension;

    double dt_;
    bool explicit_; // E half a step behind B

public:
    using model_type = FKModel;

    explicit FKLevelInitializer(PHARE::initializer::PHAREDict const& dict)
        : dt_{dict["time_step"]["value"].template to<double>()}
        , explicit_{!dict.contains("ecsim")}
    {
    }

    void initialize(hierarchy_ptr const& hierarchy, int levelNumber, level_ptr const& oldLevel,
                    IPhysicalModelT& model, amr::IMessenger<IPhysicalModelT>& messenger,
                    double initDataTime, bool isRegridding) override
    {
        PHARE_LOG_SCOPE(1, "FKLevelInitializer::initialize");

        if (isRegridding and levelNumber == 0)
            throw std::runtime_error("FKLevelInitializer: level 0 cannot be rebalanced yet");
        if (levelNumber != 0 and explicit_)
            throw std::runtime_error("FKLevelInitializer: several levels need ECsim");

        auto& fkModel     = static_cast<FKModel&>(model);
        auto& fkMessenger = dynamic_cast<Messenger&>(messenger);
        auto& rm          = *fkModel.resourcesManager;
        auto& ions        = fkModel.state.ions;
        auto& E           = fkModel.state.electromag.E;
        auto& B           = fkModel.state.electromag.B;
        auto& J           = fkModel.state.J;

        if (levelNumber != 0)
        {
            auto& level = *hierarchy->getPatchLevel(levelNumber);
            for (auto& patch : rm.enumerate(level, ions))
                core::resetMoments(ions);
            // restarts are not supported: runs start at 0
            if (initDataTime != 0.)
                rebuildOldBorders_(*hierarchy, levelNumber, oldLevel, fkModel);
            fkMessenger.initLevelMagnetic(hierarchy, level, oldLevel, initDataTime);
            if (initDataTime == 0.)
                fkModel.initializeElectric(level);
            else
                regridElectric_(*hierarchy, levelNumber, oldLevel, fkModel);
            for (auto const quantity : {amr::fk::Quantity::electric, amr::fk::Quantity::magnetic})
                copyFromOwners_(*hierarchy, levelNumber, fkModel, quantity);
            TimeSetter{level, fkModel, initDataTime}(fkModel.state.electromag);
            return;
        }

        typename SolverFK<FKModel, amr_types>::Boxings_t boxings;
        auto& level              = boxings.setup_level(*hierarchy, levelNumber);
        auto const& patchBoxings = boxings[levelNumber].patches;

        fkModel.initialize(level);
        if (fkModel.hasInitialElectric())
            copyFromOwners_(*hierarchy, levelNumber, fkModel, amr::fk::Quantity::electric);
        fkMessenger.fillRootGhosts(fkModel, level, initDataTime);

        // overlapping patches were each filled over their whole domain,
        // keep particles only on the patch owning their cell
        for (auto& patch : rm.enumerate(level, ions))
            ions.eraseDomainParticlesIn(
                patchBoxings.at(amr::to_string(patch->getGlobalId())).nonOwnedBoxes);

        auto const halfDt = 0.5 * dt_;
        moveFKParticles(
            level, fkModel, fkMessenger, patchBoxings, initDataTime,
            [&](auto const& patch, auto& pop) {
                auto const layout = amr::layoutFromPatch<GridLayoutT>(patch);
                core::HalfStepLeapfrog<dimension>{layout.meshSize(), dt_, maxFKDisplacement}.drift(
                    pop.domainParticles(), halfDt);
            });
        computeFKMoments(level, fkModel, fkMessenger, dt_, initDataTime);

        if (explicit_)
        {
            depositFKCurrent(level, fkModel, fkMessenger, dt_, /*from=*/1., /*to=*/0.5,
                             initDataTime);
            for (auto& patch : rm.enumerate(level, B, J, E))
                core::AmpereMaxwell{amr::layoutFromPatch<GridLayoutT>(*patch),
                                    fkModel.c2()}(B, J, E, -halfDt);
        }

        // E is labelled with its own time
        auto const timeOfE = explicit_ ? initDataTime - halfDt : initDataTime;
        TimeSetter{level, fkModel, timeOfE}(E);
        fkMessenger.fillElectricGhosts(E, level, timeOfE);

        fkMessenger.prepareStep(fkModel, level, initDataTime);
    }

private:
    // The normal B on the borders of the levels a new level reads, where they end inside the new
    // levels (rebuildOldBorderB), then div B = 0 again in the cells next to them. Those of the
    // coarser levels, replaced after this one, will hold it with the nesting
    static void rebuildOldBorders_(auto const& hierarchy, int const levelNumber,
                                   level_ptr const& oldLevel, FKModel& model)
    {
        using VecFieldData = amr::TensorFieldData<1, GridLayoutT, typename FKModel::grid_type,
                                                  core::HybridQuantity>;
        using DivergenceFree
            = amr::MagneticRefinePatchStrategy<VecFieldData,
                                               typename FKModel::boundary_manager_type>;
        auto& B  = model.state.electromag.B;
        auto& rm = *model.resourcesManager;
        amr::fk::Boxes<dimension> within;
        for (auto const& patch :
             amr::fk::patchesOf<dimension>(*hierarchy.getPatchLevel(levelNumber)))
            within.push_back(patch.box);

        for (int k = levelNumber; k > 0; --k)
        {
            auto const old = k == levelNumber ? oldLevel : hierarchy.getPatchLevel(k);
            if (old)
            {
                auto const l       = static_cast<std::size_t>(k);
                auto const levels  = amr::fk::compositeLevelsOf<dimension>(hierarchy, old);
                auto const viewsOf = [&](std::size_t const m, auto& level) {
                    return amr::fk::levelViews<GridLayoutT>(levels, m, level, rm, B,
                                                            amr::fk::Quantity::magnetic);
                };
                auto const corrected = amr::fk::rebuildOldBorderB(
                    levels, l, within, viewsOf(l - 1, *hierarchy.getPatchLevel(k - 1)),
                    viewsOf(l, *old));

                typename DivergenceFree::DivScratch scratch;
                amr::fk::forEachLocalPatch(
                    levels, l, *old, rm,
                    [&](auto const i, auto const& patch) {
                        auto const layout = amr::layoutFromPatch<GridLayoutT>(patch);
                        for (auto const& cell : corrected[i])
                            DivergenceFree::touchUpInteriorFaces(
                                B, layout, amr::samrai_box_from(amr::fk::refined(cell)), scratch);
                    },
                    B);
            }
            for (auto& box : within)
                box = amr::fk::grown(amr::fk::coarsened(box),
                                     amr::fk::CompositeLevels<dimension>::nestingWidth);
        }
    }

    static void regridElectric_(auto const& hierarchy, int const levelNumber,
                                level_ptr const& oldLevel, FKModel& model)
    {
        auto const l       = static_cast<std::size_t>(levelNumber);
        auto const viewsOf = [&](auto const& levels, std::size_t const k, auto& level) {
            return amr::fk::levelViews<GridLayoutT>(levels, k, level, *model.resourcesManager,
                                                    model.state.electromag.E,
                                                    amr::fk::Quantity::electric);
        };
        auto const level = hierarchy.getPatchLevel(levelNumber);
        auto const levels
            = amr::fk::compositeLevelsOf<dimension>(hierarchy, level, amr::fk::Nesting::notYet);
        auto const E = viewsOf(levels, l, *level);
        std::vector<amr::fk::LevelViews<dimension>> coarse;
        for (std::size_t k = 0; k < l; ++k)
            coarse.push_back(viewsOf(levels, k, *hierarchy.getPatchLevel(static_cast<int>(k))));
        amr::fk::fillElectricFromCoarser(levels, l, levels[l].patches, coarse, E);

        if (!oldLevel)
            return;
        auto const oldLevels = amr::fk::compositeLevelsOf<dimension>(hierarchy, oldLevel);
        amr::fk::copyFromOldLevel(levels, oldLevels, l, amr::fk::Quantity::electric,
                                  viewsOf(oldLevels, l, *oldLevel), E);
    }

    // the same bits on all the patches holding a sample
    static void copyFromOwners_(auto const& hierarchy, int const levelNumber, FKModel& model,
                                amr::fk::Quantity const quantity)
    {
        auto const levels = amr::fk::compositeLevelsOf<dimension>(
            hierarchy, hierarchy.getPatchLevel(levelNumber), amr::fk::Nesting::notYet);
        auto& em     = model.state.electromag;
        auto const l = static_cast<std::size_t>(levelNumber);
        amr::fk::copyFromOwners(
            levels, l, quantity,
            amr::fk::levelViews<GridLayoutT>(
                levels, l, *hierarchy.getPatchLevel(levelNumber), *model.resourcesManager,
                quantity == amr::fk::Quantity::electric ? em.E : em.B, quantity));
    }
};

} // namespace PHARE::solver

#endif
