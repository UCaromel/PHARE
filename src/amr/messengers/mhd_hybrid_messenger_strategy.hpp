#ifndef PHARE_MHD_HYBRID_MESSENGER_STRATEGY_HPP
#define PHARE_MHD_HYBRID_MESSENGER_STRATEGY_HPP

#include "core/def.hpp"
#include "core/boundary/boundary_defs.hpp"
#include "core/logger.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/models/external_field_updater_defs.hpp"
#include "core/models/quantities/mhd_quantities.hpp"
#include "core/numerics/ampere/ampere.hpp"
#include "core/numerics/godunov_fluxes/godunov_utils.hpp"
#include "core/numerics/interpolator/interpolator.hpp"
#include "core/numerics/moments/closed_cell_deposit.hpp"
#include "core/numerics/moments/fluid_flux_from_moments.hpp"
#include "core/numerics/moments/moments.hpp"
#include "core/numerics/primite_conservative_converter/to_conservative_converter.hpp"
#include "core/numerics/ohm/ohm_from_fluid.hpp"
#include "core/utilities/box/box_spans.hpp"
#include "core/utilities/logic.hpp"
#include "core/utilities/random.hpp"

#include "amr/messengers/hybrid_messenger_info.hpp"
#include "amr/messengers/hybrid_messenger_strategy.hpp"
#include "amr/messengers/mhd_messenger.hpp"
#include "amr/messengers/mhd_messenger_info.hpp"
#include "amr/messengers/mhd_hybrid_spawn_patch_strategy.hpp"
#include "amr/messengers/ion_pressure_refine_patch_strategy.hpp"
#include "amr/messengers/composite_refine_patch_strategy.hpp"
#include "amr/messengers/refinement_config.hpp"
#include "amr/messengers/refiner_pool.hpp"
#include "amr/messengers/cells_read_in_recursions.hpp"
#include "amr/physical_models/both_models.hpp"
#include "amr/resources_manager/amr_utils.hpp"
#include "amr/samrai.hpp"
#include "amr/data/field/field_variable_fill_pattern.hpp"
#include "amr/data/field/coarsening/default_field_coarsener.hpp"
#include "amr/data/field/coarsening/field_coarsen_operator.hpp"
#include "amr/data/field/refine/field_refine_operator.hpp"
#include "amr/data/field/refine/field_refine_patch_strategy.hpp"
#include "amr/data/field/refine/composite_field_refiner.hpp"
#include "amr/data/field/refine/magnetic_composite_refiner.hpp"
#include "amr/data/field/refine/magnetic_refine_patch_strategy.hpp"
#include "amr/data/field/time_interpolate/field_linear_time_interpolate.hpp"
#include "amr/data/particles/particles_variable_fill_pattern.hpp"

#include "mpi/mpi_utils.hpp"

#include <SAMRAI/geom/CartesianGridGeometry.h>
#include <SAMRAI/tbox/Database.h>
#include <SAMRAI/tbox/Serializable.h>
#include <SAMRAI/xfer/CoarsenAlgorithm.h>
#include <SAMRAI/xfer/CoarsenSchedule.h>
#include <SAMRAI/xfer/RefineAlgorithm.h>
#include <SAMRAI/xfer/RefineSchedule.h>
#include <SAMRAI/xfer/PatchLevelInteriorFillPattern.h>

#include "initializer/data_provider.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <memory>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHARE
{
namespace amr
{
    /**
     * @brief What the ion part of the mass, momentum and energy fluxes handed back to the MHD
     * level is built from, on the faces of the border of the first hybrid level:
     * - moments: the ion moments deposited at the substep ends (core::fluidFluxFromMoments);
     * - crossingsMass: the mass flux from the particles crossing the border during the substeps
     *   (core::BoundaryCrossings), momentum and energy as with moments;
     * - crossings, the default: the mass, the ion momentum (bulk and pressure) and the ion
     *   kinetic energy (bulk, enthalpy and heat flux) the crossing particles carry.
     * The field parts (electron pressure, magnetic stress, electron enthalpy flux, Poynting
     * flux) are those of moments in every case. The faces inside the level have the fluxes of
     * moments with the first two, and zero with crossings: they are between MHD cells that take the
     * state of the hybrid level whatever their fluxes.
     */
    enum class BoundaryFlux { moments, crossingsMass, crossings };


    //! what the messenger between the last MHD level and the first hybrid level needs to know of
    //! the coupling. FROM refuses what a run with both models does not support, as pharein does.
    struct MHDHybridConfig
    {
        //! simulation/algo/coupling/boundary_flux: "moments", "crossings_mass" or "crossings"
        BoundaryFlux boundaryFlux = BoundaryFlux::crossings;
        //! simulation/algo/coupling/crossing_velocity: "held" or "centred"
        core::CrossingVelocity crossingVelocity = core::CrossingVelocity::held;

        //! the resistivities of the Ohm's law of the hybrid levels (simulation/algo/ohm)
        double hybridEta             = 0.;
        double hybridNu              = 0.;
        core::HyperMode hybridNuMode = core::HyperMode::constant;

        core::OhmInfo hybridOhm() const { return {hybridEta, hybridNu, hybridNuMode}; }

        static MHDHybridConfig FROM(PHARE::initializer::PHAREDict const& dict)
        {
            auto const& simulation = dict["simulation"];
            if (hasBothModels(simulation))
                refuseUnsupported_(simulation);
            bool const hasOhm = simulation.contains("algo") and simulation["algo"].contains("ohm");
            auto const ohm    = hasOhm ? core::OhmInfo::FROM(simulation["algo"]["ohm"])
                                       : core::OhmInfo{0., 0., core::HyperMode::constant};
            auto const boundaryFlux = cppdict::get_value(
                dict, "simulation/algo/coupling/boundary_flux", std::string{"crossings"});
            auto const crossingVelocity = cppdict::get_value(
                dict, "simulation/algo/coupling/crossing_velocity", std::string{"held"});
            return {.boundaryFlux     = boundaryFluxFrom(boundaryFlux),
                    .crossingVelocity = crossingVelocityFrom(crossingVelocity),
                    .hybridEta        = ohm.eta,
                    .hybridNu         = ohm.nu,
                    .hybridNuMode     = ohm.hyper_mode};
        }

        static BoundaryFlux boundaryFluxFrom(std::string const& name)
        {
            if (name == "moments")
                return BoundaryFlux::moments;
            if (name == "crossings_mass")
                return BoundaryFlux::crossingsMass;
            if (name == "crossings")
                return BoundaryFlux::crossings;
            throw std::runtime_error("MHD-hybrid coupling: unknown boundary_flux " + name);
        }

        static core::CrossingVelocity crossingVelocityFrom(std::string const& name)
        {
            if (name == "held")
                return core::CrossingVelocity::held;
            if (name == "centred")
                return core::CrossingVelocity::centred;
            throw std::runtime_error("MHD-hybrid coupling: unknown crossing_velocity " + name);
        }

    private:
        static void refuseUnsupported_(PHARE::initializer::PHAREDict const& simulation)
        {
            auto const refuseIf = [](bool const isAsked, std::string const& why) {
                if (isAsked)
                    throw std::runtime_error("MHD-hybrid coupling: " + why);
            };
            refuseIf(!cppdict::get_value(simulation, "algo/fv_method/hall", false),
                     "the MHD levels of a run with both models must solve Hall MHD (hall = true), "
                     "ideal MHD below a hybrid level is not supported");
            if (simulation.contains("external_field"))
                refuseUnsupportedExternalField_(simulation);
            refuseIf(simulation.contains("planet"), "a planet is not supported with both models");
            for (std::string const direction : {"x", "y", "z"})
                for (std::string const side : {"lower", "upper"})
                    refuseIf(!isSupportedFace_(cppdict::get_value(
                                 simulation, "grid/domain_boundaries/" + direction + side + "/type",
                                 core::BoundaryType::None)),
                             "the " + direction + side
                                 + " face must be open or super-magnetofast-inflow");
            refuseIf(simulation.contains("algo") and simulation["algo"].contains("ohm")
                         and simulation["algo"]["ohm"].contains("damping_layers"),
                     "the faces belong to the MHD levels, which have no damping layer");
            for (std::string const option : {"density_floor", "hall_limiter_coefficient"})
                refuseIf(cppdict::get_value(simulation, "algo/fv_method/" + option, 0.)
                             != cppdict::get_value(simulation, "electrons/" + option, 0.),
                         "the Hall terms of the two models must have the same " + option);
            auto const te
                = cppdict::get_value(simulation, "algo/fv_method/electron_temperature", 0.);
            refuseIf(
                te != 0.
                    and te != cppdict::get_value(simulation, "electrons/pressure_closure/Te", 0.),
                "the electrons of the two models must have the same temperature, or the MHD "
                "levels none of their own (0)");
            refuseIf(te != 0.
                         and cppdict::get_value(simulation, "algo/fv_method/electron_pressure_in_E",
                                                true),
                     "the electron pressure term must be left out of the E of the MHD levels");
            refuseIf(anyIonSource_(simulation), "an ion source is not supported with both models");
        }

        // None: a periodic direction (core::validatePhysicalBoundariesDeclared)
        static bool isSupportedFace_(core::BoundaryType const type)
        {
            return type == core::BoundaryType::None or type == core::BoundaryType::Open
                   or type == core::BoundaryType::SuperMagnetofastInflow;
        }

        static void refuseUnsupportedExternalField_(PHARE::initializer::PHAREDict const& simulation)
        {
            auto const& externalField = simulation["external_field"];
            if (cppdict::get_value(externalField, "is_time_dependent", false))
                throw std::runtime_error("MHD-hybrid coupling: the external field must be static, "
                                         "the hybrid solver has no dB0/dt term");
            if (externalField["type"].template to<int>()
                    == static_cast<int>(core::ExternalFieldUpdaterType::Dipole)
                and anyPeriodicDirection_(simulation))
                throw std::runtime_error("MHD-hybrid coupling: a dipole is not periodic, it needs "
                                         "physical faces in every direction");
        }

        static bool anyPeriodicDirection_(PHARE::initializer::PHAREDict const& simulation)
        {
            std::array<std::string, 3> const directions{"x", "y", "z"};
            auto const dimension = cppdict::get_value(simulation, "dimension", 3);
            return std::any_of(
                directions.begin(), directions.begin() + dimension, [&](auto const& direction) {
                    return cppdict::get_value(simulation, "grid/periodicities/" + direction, true);
                });
        }

        static bool anyIonSource_(PHARE::initializer::PHAREDict const& simulation)
        {
            if (!simulation.contains("ions") or !simulation["ions"].contains("nbrPopulations"))
                return false;
            auto const& ions = simulation["ions"];
            auto const nbr   = ions["nbrPopulations"].template to<std::size_t>();
            for (std::size_t i = 0; i < nbr; ++i)
                if (ions["pop" + std::to_string(i)].contains("source"))
                    return true;
            return false;
        }
    };


    /**
     * @brief Messenger between the last MHD level and the first hybrid level.
     *
     * The first hybrid level carries a copy of the MHD conserved state (rho, rhoV, Etot1, B1, the
     * MHD model's own patch data), the "shadow", filled from the MHD level below by the
     * schedules and operators MHD level pairs use. With a refinement limiter, the shadow Etot1 is
     * not refined itself: it is rebuilt from the refined ion pressure P - Pe, which the ions
     * are made with (IonPressureRefinePatchStrategy). Both models evolve B1, the magnetic field
     * without the external field B0: the B of the hybrid model and "B" below are B1. B0 is never
     * exchanged: each model computes its own on its levels, and what is evaluated on a level takes
     * the B0 of that level. From the shadow:
     * - the hybrid B, same staggering as the MHD B, is copied from the shadow B: everywhere when
     *   the level is made, where the level is new at regrid, and on the level ghost nodes at each
     *   fill, the shadow ghosts being interpolated linearly in time between the MHD level's state
     *   at the start and at the end of its step;
     * - the particles are made from the shadow by the last strategy of these schedules
     *   (MHDHybridSpawnPatchStrategy), over the fill boxes SAMRAI hands it: the domain at level
     *   creation, the cells new to the level at regrid, and the level ghost cells for the old
     *   and new level ghost particles of each coarse step;
     * - the hybrid E is refined, as between two hybrid levels, from an E the last MHD level holds
     *   in the hybrid form (the "mirror"): the hybrid Ohm's law, with the resistive and
     *   hyper-resistive terms of the hybrid levels, evaluated on its state (OhmFromFluid), at the
     *   start and at the end of its step, with the Hall term: the MHD levels solve Hall
     *   MHD. With an external field it is the E of the total field. The level ghosts of E are
     *   interpolated linearly in time between the two, and the whole E of a new level, or where the
     *   level is new at regrid, is refined from the one at the time of the fill;
     * - the ghosts of the total ion charge density and charge flux, which the hybrid Ohm reads one
     *   node beyond the level (fillIonMomentGhosts), are refined, as between two hybrid levels,
     *   from those of the mirror, the MHD c rho and c rhoV on the moment nodes, interpolated in
     *   time like E.
     * Same-level communications are those of two hybrid levels.
     *
     * Where a level does not cover what the fills of the next finer one read, SAMRAI refines a
     * temporary level from the next coarser level, down to level 0 if needed (recursive coarse
     * interpolation). The fills of the finer hybrid levels, between two hybrid levels, thus read
     * the MHD levels too. The last MHD level therefore holds, under the names a hybrid level holds
     * them, what those fills read: the mirror B (the MHD B, same staggering), E, charge density and
     * charge flux, at the end of its step as those of the hybrid model, at its start as the substep
     * start copies (HybridSubstepStartNames), and empty particle arrays of each population. The
     * level ghost particles of the second hybrid level are made, in the cells the first hybrid
     * level does not cover, by the same spawn from the MHD state refined there (the level ghost
     * particle source, levelGhostParticleSource()).
     *
     * The coarser MHD levels hold the same mirror, at the start and at the end of their own step,
     * on the patches a fill of the hybrid levels reads (CellsReadInRecursions), if any
     * (computeCoarserMirrors_). A temporary MHD level holds no ions. The fills that take the MHD
     * state at one time only, for a new level, read it as those between two MHD levels do: at the
     * end of the step of the level it is on.
     *
     * Back from the first hybrid level to the last MHD level, at the end of each step of the MHD
     * level (see the integrator's standardLevelSynchronization), as between two MHD levels: the
     * MHD level redoes its step from its state at the start with, on the faces and edges under
     * the hybrid level, the fluxes and E of the hybrid level (reflux), then the cells it covers
     * take its state (synchronize):
     * - E: the E the hybrid Faraday law applied, summed over the substeps with their weights
     *   (the flux sum of the hybrid solver), so that the MHD B under and around the hybrid level
     *   is the coarsened hybrid B;
     * - mass, momentum and total energy fluxes: built from the ion moments deposited at the
     *   substep ends and the fields there (core::fluidFluxFromMoments), at the faces of the
     *   hybrid level, integrated in time by the trapezoid rule over the substeps; the Poynting
     *   flux, built with the E of each substep, by the midpoint rule. By default they are built
     *   on the border of the level only, and their ion part is that of the particles crossing it
     *   (BoundaryFlux);
     * - covered cells: rho, rhoV and Etot1 from the coarsened deposited moments
     *   (coarsenStateOntoMHD_).
     */
    template<typename MHDModel, typename HybridModel>
    class MHDHybridMessengerStrategy : public HybridMessengerStrategy<HybridModel>
    {
        using IonsT          = HybridModel::ions_type;
        using VecFieldT      = HybridModel::vecfield_type;
        using FieldT         = VecFieldT::field_type;
        using TensorFieldT   = IonsT::tensorfield_type;
        using GridLayoutT    = HybridModel::gridlayout_type;
        using GridT          = HybridModel::grid_type;
        using IPhysicalModel = HybridModel::Interface;
        using amr_types      = HybridModel::amr_types;
        using patch_t        = amr_types::patch_t;
        using level_t        = amr_types::level_t;
        using hierarchy_t    = amr_types::hierarchy_t;
        using level_ptr      = amr_types::level_ptr;
        using hierarchy_ptr  = amr_types::hierarchy_ptr;

        using MHDLayout      = MHDModel::gridlayout_type;
        using MHDGrid        = MHDModel::grid_type;
        using MHDField       = MHDModel::field_type;
        using MHDVecField    = MHDModel::vecfield_type;
        using MHDResMan      = MHDModel::resources_manager_type;
        using MHDBoundaryMan = MHDModel::boundary_manager_type;
        using HybResMan      = HybridModel::resources_manager_type;
        using HybBoundaryMan = HybridModel::boundary_manager_type;

        using HybVecFieldData = TensorFieldData<1, GridLayoutT, GridT, core::HybridQuantity>;
        using MHDLevelOhm     = core::OhmFromFluid<GridLayoutT, MHDLayout>;
        using MHDMessengerT   = MHDMessenger<MHDModel>;
        using MHDFieldData    = FieldData<MHDLayout, MHDGrid, core::MHDQuantity::Scalar>;
        using MHDVecFieldData = TensorFieldData<1, MHDLayout, MHDGrid, core::MHDQuantity>;

        using SpawnStrategy = MHDHybridSpawnPatchStrategy<MHDModel, HybridModel>;
        using IonPressureStrategy
            = IonPressureRefinePatchStrategy<MHDFieldData, MHDVecFieldData, SpawnStrategy>;
        using MHDStateT     = MHDModel::state_type;
        using MHDFluxes     = core::AllFluxes<MHDField, MHDVecField>;
        using Crossings     = HybridMessengerStrategy<HybridModel>::Crossings;

        static constexpr std::size_t dimension   = GridLayoutT::dimension;
        static constexpr std::size_t interpOrder = GridLayoutT::options.interp_order;

    public:
        static inline std::string const stratName = "MHDModel-HybridModel";

        /**
         * @brief For tests: replaces the fluxes the hybrid level hands back, the Poynting flux
         * included, by those it returns for each face at each time the fluxes are evaluated: the
         * mass, the three momentum and the total energy fluxes through the face of normal
         * `direction` of AMR index `face`, at `time`.
         */
        using FluxInjection = std::function<std::array<double, 5>(
            std::size_t direction, core::Point<int, dimension> const& face, double time)>;

        MHDHybridMessengerStrategy(MHDModel const& mhdModel, HybridModel const& hybridModel,
                                   int const firstLevel,
                                   RefinementConfig const& refinementConfig = {},
                                   MHDHybridConfig const& config            = {})
            : HybridMessengerStrategy<HybridModel>{stratName}
            , mhdRM_{mhdModel.resourcesManager}
            , hybRM_{hybridModel.resourcesManager}
            , mhdBoundaryManager_{mhdModel.boundaryManager}
            , mhdInnerBoundary_{mhdModel.innerBoundaryManager}
            , hybBoundaryManager_{hybridModel.boundaryManager}
            , firstLevel_{firstLevel}
            , hybridOhm_{config.hybridOhm()}
            , boundaryFlux_{config.boundaryFlux}
            , crossingVelocity_{config.crossingVelocity}
            , electrons_{hybridModel.state.electrons}
            , rho_{mhdModel.state.rho.name(), core::MHDQuantity::Scalar::rho}
            , rhoV_{mhdModel.state.rhoV.name(), core::MHDQuantity::Vector::rhoV}
            , Etot1_{mhdModel.state.Etot1.name(), core::MHDQuantity::Scalar::Etot1}
            , B1_{mhdModel.state.B1.name(), core::MHDQuantity::Vector::B1}
            , modelB_{hybridModel.state.electromag.B.name(), core::HybridQuantity::Vector::B}
            , modelE_{hybridModel.state.electromag.E.name(), core::HybridQuantity::Vector::E}
            , modelPressureTerm_{hybridModel.state.electrons.pressureTerm().name(),
                                 core::HybridQuantity::Vector::E}
            , modelChargeDensity_{hybridModel.state.ions.chargeDensity().name(),
                                  core::HybridQuantity::Scalar::rho}
            , modelChargeFlux_{hybridModel.state.ions.chargeFlux().name(),
                               core::HybridQuantity::Vector::V}
            , gamma_{mhdModel.gamma_}
            , te_{mhdModel.te_}
            , mhdFloors_{mhdModel.positivityFloors}
            , mhdState_{mhdModel.state}
            , mhdExternalField_{mhdModel.externalFieldManager.state()}
        {
            for (auto const& pop : hybridModel.state.ions)
                populationNames_.push_back(pop.name());

            // the shadow ghosts give the hybrid ghosts, so they must reach as far (mhd_options.hpp)
            static_assert(MHDLayout::options.field_ghost_width
                          >= GridLayoutT::options.field_ghost_width);

            makeRefineOperators_(refinementConfig);

            // Pe at the electron density, which is the ion charge density sum_s(q_s f_s n): the
            // spawn takes the ion pressure P - Pe, the E of the MHD level -grad(Pe)/ne
            auto const& electrons = hybridModel.state.electrons;
            spawn_                = std::make_shared<SpawnStrategy>(
                mhdRM_, hybRM_,
                typename SpawnStrategy::ShadowNames{rho_.name(), rhoV_.name(), Etot1_.name(),
                                                    B1_.name()},
                mhdModel.gamma_, mhdModel.te_,
                [&electrons](double const ne) { return electrons.pressureAt(ne); },
                spawnPopulations_(hybridModel.state.ions));
            spawn_->makesParticlesOn(firstLevel_);
            particleSource_ = std::make_shared<RecursionFrameSpawn>(*this);

            hybRM_->registerResources(substepStartB_);
            hybRM_->registerResources(substepStartE_);
            hybRM_->registerResources(substepStartChargeDensity_);
            hybRM_->registerResources(substepStartChargeFlux_);
            hybRM_->registerResources(mirrorJ_);
            hybRM_->registerResources(mirrorJi_);
            hybRM_->registerResources(mirrorPressureTerm_);
            hybRM_->registerResources(diagnosticsField_);
            hybRM_->registerResources(diagnosticsVec_);
            hybRM_->registerResources(diagnosticsTensor_);

            for (auto* field : {&depRho_, &depNe_})
                hybRM_->registerResources(*field);
            for (auto* vecfield :
                 {&depMassFlux_, &depChargeFlux_, &depMomentumX_, &depMomentumY_, &depJ_})
                hybRM_->registerResources(*vecfield);
            mhdRM_->registerResources(pointFlux_);
            for (auto* enthalpy : {&pointEnthalpy_, &prevEnthalpy_, &enthalpySum_})
                mhdRM_->registerResources(*enthalpy);
            mhdRM_->registerResources(prevFlux_);
            for (auto* field : {&cellRho_, &cellNe_})
                mhdRM_->registerResources(*field);
            for (auto* vecfield : {&cellMassFlux_, &cellMomentumX_, &cellMomentumY_})
                mhdRM_->registerResources(*vecfield);
        }

        virtual ~MHDHybridMessengerStrategy() = default;


        // the shadow is allocated on the first hybrid level only, the one this messenger is for.
        // The mirror is allocated on the MHD levels when first computed (computeMirror_).
        void allocate(patch_t& patch, double const allocateTime) const override
        {
            hybRM_->allocate(substepStartB_, patch, allocateTime);
            hybRM_->allocate(substepStartE_, patch, allocateTime);
            hybRM_->allocate(substepStartChargeDensity_, patch, allocateTime);
            hybRM_->allocate(substepStartChargeFlux_, patch, allocateTime);
            hybRM_->allocate(diagnosticsField_, patch, allocateTime);
            hybRM_->allocate(diagnosticsVec_, patch, allocateTime);
            hybRM_->allocate(diagnosticsTensor_, patch, allocateTime);
            mhdRM_->allocate(rho_, patch, allocateTime);
            mhdRM_->allocate(rhoV_, patch, allocateTime);
            mhdRM_->allocate(Etot1_, patch, allocateTime);
            mhdRM_->allocate(B1_, patch, allocateTime);

            for (auto* field : {&depRho_, &depNe_})
                hybRM_->allocate(*field, patch, allocateTime);
            for (auto* vecfield :
                 {&depMassFlux_, &depChargeFlux_, &depMomentumX_, &depMomentumY_, &depJ_})
                hybRM_->allocate(*vecfield, patch, allocateTime);
            mhdRM_->allocate(pointFlux_, patch, allocateTime);
            for (auto const* enthalpy : {&pointEnthalpy_, &prevEnthalpy_, &enthalpySum_})
                mhdRM_->allocate(*enthalpy, patch, allocateTime);
            mhdRM_->allocate(prevFlux_, patch, allocateTime);
            mhdRM_->allocate(*fluxSum_, patch, allocateTime);
            mhdRM_->allocate(*fluxSumE_, patch, allocateTime);
            allocateCellMoments_(patch, allocateTime);
        }


        //! the messenger of the MHD levels, which fills the ghosts of the last MHD level
        void setMHDMessenger(MHDMessengerT& messenger)
        {
            mhdMessenger_ = &messenger;
            mhdMessenger_->averageCoveredCells();
        }


        void registerQuantities(std::unique_ptr<IMessengerInfo> fromCoarserInfo,
                                std::unique_ptr<IMessengerInfo> fromFinerInfo) override
        {
            std::unique_ptr<HybridMessengerInfo> hybridInfo{
                dynamic_cast<HybridMessengerInfo*>(fromFinerInfo.release())};
            std::unique_ptr<MHDMessengerInfo> mhdInfo{
                dynamic_cast<MHDMessengerInfo*>(fromCoarserInfo.release())};

            registerShadowComms_();
            registerHybridSameLevelComms_(*hybridInfo);
            registerReturnComms_(*mhdInfo, *hybridInfo);
        }


        void registerLevel(hierarchy_ptr const& hierarchy, int const levelNumber) override
        {
            assertFirstLevel_(levelNumber);
            throwIfInMHDOnlyZones_(*hierarchy, levelNumber);
            hierarchy_ = hierarchy;
            interLevelBuiltOn_.reset();
            removeInterLevelSchedules_(levelNumber);
            buildSameLevelSchedules_(hierarchy, levelNumber);
            sameLevelBuiltOn_ = levelsOf_(hierarchy, levelNumber, levelNumber);
            // the schedules from the MHD level are built by onHierarchyChanged, once the
            // hierarchy has settled
        }


        // near the physical faces and the body; none if there is neither
        NO_DISCARD ForbiddenBoxes forbiddenBoxes(SAMRAI::hier::PatchHierarchy const& hierarchy,
                                                 int const levelNumber) const override
        {
            assertFirstLevel_(levelNumber);
            auto const period = hierarchy.getGridGeometry()->getPeriodicShift(
                SAMRAI::hier::IntVector::getOne(hierarchy.getDim()));
            bool anyFace = false;
            for (int d = 0; d < static_cast<int>(dimension); ++d)
                anyFace = anyFace or period[d] == 0;
            if (!anyFace and !mhdInnerBoundary_)
                return {};

            return [zones = mhdOnlyZones_(hierarchy, levelNumber)](auto const& box) {
                return zones.closeFace(box).has_value() or zones.closeToBody(box)
                       or zones.readBelow({coarsen(phare_box_from<dimension>(box))}).has_value();
            };
        }


        // Rebuilds the schedules built from a level since replaced. MPI-collective, see
        // HybridHybridMessengerStrategy::onHierarchyChanged.
        void onHierarchyChanged(hierarchy_ptr const& hierarchy, int const levelNumber) override
        {
            assertFirstLevel_(levelNumber);
            hierarchy_ = hierarchy;
            if (!builtOnCurrentLevels_(sameLevelBuiltOn_, hierarchy, levelNumber, levelNumber))
            {
                buildSameLevelSchedules_(hierarchy, levelNumber);
                sameLevelBuiltOn_ = levelsOf_(hierarchy, levelNumber, levelNumber);
            }
            if (!builtOnCurrentLevels_(interLevelBuiltOn_, hierarchy, 0, levelNumber))
            {
                auto const level = hierarchy->getPatchLevel(levelNumber);
                throwIfReadsMHDOnlyZones_(*hierarchy, levelNumber);
                removeInterLevelSchedules_(levelNumber);
                shadowGhostRefiners_.registerLevel(hierarchy, level);
                elecGhostsRefiners_.registerLevel(hierarchy, level);
                momentGhostsRefiners_.registerLevel(hierarchy, level);
                auto const mhdLevel = hierarchy->getPatchLevel(levelNumber - 1);
                refluxSchedule_     = mhdMessenger_->makeRefluxSchedule(mhdLevel, level);
                syncSchedule_       = syncAlgo_.createSchedule(mhdLevel, level);
                interLevelBuiltOn_  = levelsOf_(hierarchy, 0, levelNumber);
            }
        }

        // The first hybrid level is not there (yet, or in a hierarchy cut down to its MHD
        // levels): nothing built on it, or from the MHD level for it, is kept.
        void removeLevel(int const levelNumber) override
        {
            assertFirstLevel_(levelNumber);
            sameLevelBuiltOn_.reset();
            interLevelBuiltOn_.reset();

            // from the MHD levels
            removeInterLevelSchedules_(levelNumber);
            coarserMirrorPatches_.clear();
            coarserMirrorsOf_.reset();

            // same level, what buildSameLevelSchedules_ made
            levelGhostOwnership_.clear();
            inLevelBoxes_.clear();
            borderFaces_.clear();
            crossings_.clear();
            magPatchGhostsRefiners_.removeLevel(levelNumber);
            domainGhostPartRefiners_.removeLevel(levelNumber);
            for (auto& refiner : popFluxBorderSumRefiners_)
                refiner.removeLevel(levelNumber);
            for (auto& refiner : popDensityBorderSumRefiners_)
                refiner.removeLevel(levelNumber);
            for (auto& refiner : depositBorderSums_)
                refiner.removeLevel(levelNumber);
            for (auto& refiner : depositVecBorderSums_)
                refiner.removeLevel(levelNumber);
            for (auto& refiner : crossingBorderSums_)
                refiner.removeLevel(levelNumber);
            for (auto& refiner : crossingVecBorderSums_)
                refiner.removeLevel(levelNumber);
            chargeDensityPatchGhostsRefiners_.removeLevel(levelNumber);
            chargeFluxPatchGhostsRefiners_.removeLevel(levelNumber);
        }

        std::unique_ptr<IMessengerInfo> emptyInfoFromCoarser() override
        {
            return std::make_unique<MHDMessengerInfo>();
        }

        std::unique_ptr<IMessengerInfo> emptyInfoFromFiner() override
        {
            return std::make_unique<HybridMessengerInfo>();
        }

        std::string fineModelName() const override { return HybridModel::model_name; }

        std::string coarseModelName() const override { return MHDModel::model_name; }


        /**
         * @brief A new first hybrid level: the shadow refined from the MHD level, the hybrid B
         * copied from it, the domain particles made in every cell of the level, E refined from
         * the mirror of the MHD level's state at initDataTime, then the level ghost particles.
         */
        void initLevel(hierarchy_ptr const& hierarchy, IPhysicalModel& model, level_t& level,
                       double const initDataTime) override
        {
            auto& hybridModel  = dynamic_cast<HybridModel&>(model);
            auto& ions         = hybridModel.state.ions;
            auto const ln      = level.getLevelNumber();
            auto const levelPh = hierarchy->getPatchLevel(ln);
            assertFirstLevel_(ln);

            spawn_->domainFillsAreRegrids(false);
            {
                SpawnTarget target{*spawn_,        SpawnSet::domain,
                                   mhdStateIndex_, initDataTime,
                                   ions,           periodicCellsFor<dimension>(*hierarchy, level)};
                shadowInitRefiners_.fillTransient(hierarchy, levelPh, initDataTime);
            }
            copyShadowB_(level, hybridModel.state.electromag.B, /*onlyNaN=*/false);

            computeMirrorNow_(*mhdLevel_(*hierarchy), initDataTime);
            computeCoarserMirrors_(hierarchy, /*always=*/true);
            electricInitRefiners_.fillTransient(hierarchy, levelPh, initDataTime);

            spawnLevelGhosts_(hierarchy, level, hybridModel, SpawnSet::levelGhostOld, initDataTime,
                              /*transient=*/true);
            copyLevelGhostOldToPushable_(level, ions);
            levelAt_(hybridModel, initDataTime);
        }

        /**
         * @brief The first hybrid level on new boxes: what the old level covered is copied from
         * it (B, E, domain particles), the rest refined or made from the MHD level, as for a new
         * level; the level ghost particles are made again over the whole new border.
         *
         * Mass is conserved. Cells that become hybrid receive particles whose weights sum to
         * rho dV; their momentum and energy are those of the MHD state in the mean only, the
         * velocities being drawn at random. Cells that return to MHD take the mass, momentum and
         * energy of the particles they lose (giveParticlesToMHD_).
         */
        void regrid(hierarchy_ptr const& hierarchy, int const levelNumber,
                    level_ptr const& oldLevel, IPhysicalModel& model,
                    double const initDataTime) override
        {
            assertFirstLevel_(levelNumber);
            auto& hybridModel = dynamic_cast<HybridModel&>(model);
            auto& ions        = hybridModel.state.ions;
            auto& B           = hybridModel.state.electromag.B;
            auto level        = hierarchy->getPatchLevel(levelNumber);

            giveParticlesToMHD_(*hierarchy, oldLevel, *level, ions, initDataTime);

            // the old shadow takes the old hybrid B: the copy into the new level carries it, and
            // the divergence-preserving refinement of the new faces matches it at the interface
            copyHybridBToShadow_(*oldLevel, B);

            domainParticlesCopy_
                .createSchedule(std::make_shared<SAMRAI::xfer::PatchLevelInteriorFillPattern>(),
                                level, oldLevel)
                ->fillData(initDataTime);

            spawn_->domainFillsAreRegrids(true);
            {
                SpawnTarget target{*spawn_,        SpawnSet::domain,
                                   mhdStateIndex_, initDataTime,
                                   ions,           periodicCellsFor<dimension>(*hierarchy, *level)};
                shadowInitRefiners_.regrid(hierarchy, levelNumber, oldLevel, initDataTime);
            }
            copyShadowB_(*level, B, /*onlyNaN=*/false);

            computeMirrorNow_(*mhdLevel_(*hierarchy), initDataTime);
            computeCoarserMirrors_(hierarchy, /*always=*/true);
            copyElectricToStart_(*oldLevel, hybridModel.state.electromag.E, initDataTime);
            electricInitRefiners_.regrid(hierarchy, levelNumber, oldLevel, initDataTime);

            spawnLevelGhosts_(hierarchy, *level, hybridModel, SpawnSet::levelGhostOld, initDataTime,
                              /*transient=*/true);
            copyLevelGhostOldToPushable_(*level, ions);
            levelAt_(hybridModel, initDataTime);
        }


        /**
         * @brief B ghosts: patch ghosts from the same level, level ghosts from the shadow, whose
         * ghosts are refined from the MHD level at fillTime, interpolated linearly between the
         * MHD state at the start and at the end of its step.
         */
        void fillMagneticGhosts(VecFieldT& B, level_t const& level, double const fillTime) override
        {
            PHARE_LOG_SCOPE(3, "MHDHybridMessengerStrategy::fillMagneticGhosts");

            setNaNsOnVecfieldGhosts_(*hybRM_, B, level);
            magPatchGhostsRefiners_.fillByKey(B.name(), level.getLevelNumber(), fillTime);
            fillShadowGhosts_(level, B, fillTime);
            copyShadowB_(level, B, /*onlyNaN=*/true);
        }


        /**
         * @brief E ghosts as between two hybrid levels: patch ghosts from the same level, level
         * ghosts refined from the mirror of the MHD level, interpolated linearly in time between
         * the start and the end of its step. Only ghost nodes are written, the level border edges
         * keep the value the hybrid Ohm gave them.
         */
        void fillElectricGhosts(VecFieldT& E, level_t const& level, double const fillTime) override
        {
            PHARE_LOG_SCOPE(3, "MHDHybridMessengerStrategy::fillElectricGhosts");

            setNaNsOnVecfieldGhosts_(*hybRM_, E, level);
            elecGhostsRefiners_.fillByKey(E.name(), level.getLevelNumber(), fillTime);
        }


        /**
         * @brief The ghost nodes of the total ion charge density and charge flux, then this flux
         * averaged to the E nodes: Ohm reads both one node beyond the patch. As between two
         * hybrid levels (HybridHybridMessengerStrategy::fillIonMomentGhosts): patch ghosts copied
         * from the same level, level ghosts refined from the mirror of the MHD level (its charge
         * density c rho and charge flux c rhoV on the moment nodes, see OhmFromFluid) and
         * interpolated linearly in time between the start and the end of its step, like E. The
         * domain nodes, which the level ghost particles complete, are not touched.
         */
        void fillIonMomentGhosts(IonsT& ions, level_t& level, double const fillTime) override
        {
            PHARE_LOG_SCOPE(1, "MHDHybridMessengerStrategy::fillIonMomentGhosts");
            assertFirstLevel_(level.getLevelNumber());
            fillIonMomentGhosts_(ions, level, [&]() {
                momentGhostsRefiners_.fill(level.getLevelNumber(), fillTime);
            });
        }

        // same, on a level being made or regridded, whose schedules are not built yet
        void fillIonMomentGhosts(hierarchy_ptr const& hierarchy, IonsT& ions, level_t& level,
                                 double const fillTime) override
        {
            PHARE_LOG_SCOPE(1, "MHDHybridMessengerStrategy::fillIonMomentGhosts(transient)");
            assertFirstLevel_(level.getLevelNumber());
            fillIonMomentGhosts_(ions, level, [&]() {
                momentGhostsRefiners_.fillTransient(
                    hierarchy, hierarchy->getPatchLevel(level.getLevelNumber()), fillTime);
            });
        }


        // nothing to apply: no hybrid level comes near a physical face (throwIfInMHDOnlyZones_)
        void applyParticleBoundaryConditions(IonsT& /*ions*/, level_t& /*level*/,
                                             double const /*time*/,
                                             core::ParticleBoundaryStage const /*stage*/) override
        {
        }



        // particles leaving a patch into its same-level neighbours, as between hybrid levels
        void fillIonGhostParticles(IonsT& ions, level_t& level, double const fillTime) override
        {
            PHARE_LOG_SCOPE(1, "MHDHybridMessengerStrategy::fillIonGhostParticles");

            domainGhostPartRefiners_.fill(level.getLevelNumber(), fillTime);

            for (auto patch : hybRM_->enumerate(level, ions))
                for (auto& pop : ions)
                    pop.patchGhostParticles().clear();
        }


        // see HybridHybridMessengerStrategy::fillIonPopMomentGhosts
        void fillIonPopMomentGhosts(IonsT& ions, level_t& level,
                                    double const afterPushTime) override
        {
            PHARE_LOG_SCOPE(1, "MHDHybridMessengerStrategy::fillIonPopMomentGhosts");

            auto const alpha = timeInterpCoef_(afterPushTime);
            if (alpha < 0 or alpha > 1)
                throw std::runtime_error("ion moment ghost time interp coef invalid : alpha: "
                                         + std::to_string(alpha) + " afterPushTime "
                                         + std::to_string(afterPushTime) + " on level "
                                         + std::to_string(level.getLevelNumber()));

            auto const& ownership = levelGhostOwnership_;
            for (auto const& patch : hybRM_->enumerate(level, ions))
            {
                auto const layout = layoutFromPatch<GridLayoutT>(*patch);
                auto const& owned = ownership.at(patch->getGlobalId());
                for (auto& pop : ions)
                {
                    core::depositOwned(interpolate_, pop.levelGhostParticlesOld(),
                                       pop.particleDensity(), pop.flux(), layout, owned,
                                       1. - alpha);
                    core::depositOwned(interpolate_, pop.levelGhostParticlesNew(),
                                       pop.particleDensity(), pop.flux(), layout, owned, alpha);
                }
            }
        }


        // each patch deposits the old level ghost particles it owns
        void depositLevelGhostParticlesOld(IonsT& ions, level_t& level) override
        {
            for (auto& patch : hybRM_->enumerate(level, ions))
            {
                auto const layout = layoutFromPatch<GridLayoutT>(*patch);
                core::depositParticles(
                    ions, layout, interpolate_,
                    core::LevelGhostDeposit{levelGhostOwnership_.at(patch->getGlobalId())});
            }
        }


        void fillFluxBorders(IonsT& ions, level_t& level, double const fillTime) override
        {
            assert(popFluxBorderSumRefiners_.size() == ions.size());
            for (auto& refiner : popFluxBorderSumRefiners_)
                refiner.fill(level.getLevelNumber(), fillTime);
        }

        void fillDensityBorders(IonsT& ions, level_t& level, double const fillTime) override
        {
            assert(popDensityBorderSumRefiners_.size() == ions.size());
            for (auto& refiner : popDensityBorderSumRefiners_)
                refiner.fill(level.getLevelNumber(), fillTime);
        }


        /**
         * @brief The MHD level has reached the end of its step: the new level ghost particles
         * are made from its state at newCoarserTime, the mirror from its state at the start and
         * at the end of the step.
         */
        void firstStep(IPhysicalModel& model, level_t& level, double const /*currentTime*/,
                       double const prevCoarserTime, double const newCoarserTime) override
        {
            PHARE_LOG_SCOPE(3, "MHDHybridMessengerStrategy::firstStep");

            if (newCoarserTime < prevCoarserTime)
                throw std::runtime_error(
                    "Error : prevCoarserTime (" + std::to_string(prevCoarserTime)
                    + ") should be < newCoarserTime (" + std::to_string(newCoarserTime) + ")");

            // the MHD level holds the end state of one more step
            ++mhdStateIndex_;
            spawnLevelGhosts_(nullptr, level, dynamic_cast<HybridModel&>(model),
                              SpawnSet::levelGhostNew, newCoarserTime, /*transient=*/false);

            auto& mhdLevel = *mhdLevel_(levelHierarchy_(level));
            computeMirror_(mhdLevel, rhoOld_, rhoVOld_, B1Old_, mirrorAtStart_(), prevCoarserTime);
            computeMirror_(mhdLevel, rho_, rhoV_, B1_, mirrorAtEnd_(), newCoarserTime);
            computeCoarserMirrors_(hierarchy_, /*always=*/false);

            beforePushCoarseTime_ = prevCoarserTime;
            afterPushCoarseTime_  = newCoarserTime;

            // the fluxes handed back to the MHD level are summed from the next substep start
            hybridModel_        = &dynamic_cast<HybridModel&>(model);
            levelGhostsSwapped_ = false;
            startOfCoarseStep_  = true;
            clearCrossings_();
        }


        // the new level ghost particles become the old ones, see HybridHybridMessengerStrategy
        void lastStep(IPhysicalModel& model, level_t& level) override
        {
            PHARE_LOG_SCOPE(3, "MHDHybridMessengerStrategy::lastStep");

            auto& ions = static_cast<HybridModel&>(model).state.ions;
            for (auto& patch : hybRM_->enumerate(level, ions))
                for (auto& pop : ions)
                {
                    std::swap(pop.levelGhostParticlesNew(), pop.levelGhostParticlesOld());
                    pop.levelGhostParticlesNew().clear();
                    pop.levelGhostParticles() = pop.levelGhostParticlesOld();
                }
            // the old level ghost particles are now those of the end of the MHD step
            levelGhostsSwapped_ = true;
        }


        // B, E and the total ion charge density and flux at the substep start, for the time
        // interpolation of the ghosts of a finer hybrid level, as
        // HybridHybridMessengerStrategy::prepareStep
        void prepareStep(IPhysicalModel& model, level_t& level, double const currentTime) final
        {
            // the state at the substep start is the end of the previous substep, after the
            // finer levels synchronized onto it: its fluxes, with the substep start fields
            // still those of the previous substep
            hybridModel_ = &static_cast<HybridModel&>(model);
            accumulateFluxes_(*hybridModel_, level, currentTime);

            auto& electromag = hybridModel_->state.electromag;
            auto& ions       = hybridModel_->state.ions;
            for (auto& patch :
                 hybRM_->enumerate(level, electromag, ions, substepStartB_, substepStartE_,
                                   substepStartChargeDensity_, substepStartChargeFlux_))
            {
                auto const keepCopy = [&](auto& atStart, auto const& current) {
                    hybRM_->setTime(atStart, *patch, currentTime);
                    atStart.copyData(current);
                };
                keepCopy(substepStartB_, electromag.B);
                keepCopy(substepStartE_, electromag.E);
                keepCopy(substepStartChargeDensity_, ions.chargeDensity());
                keepCopy(substepStartChargeFlux_, ions.chargeFlux());
            }
        }

        void fillRootGhosts(IPhysicalModel& /*model*/, level_t& /*level*/,
                            double const /*initDataTime*/) final
        {
        }

        /**
         * @brief The cells of the MHD level the hybrid level covers take its state, at the end of
         * the MHD step, after the MHD step is redone with the fluxes of the hybrid level (the
         * integrator calls reflux first). The redone state takes its floors before anything is made
         * from it: a level ghost particle needs a positive ion pressure. Then the ghosts of the MHD
         * state are refilled, the mirror at the end of the step is computed again from the new
         * state, the old level ghost particles of the next step are made again from it, and with
         * them the moments of the hybrid level are deposited again where these particles reach, and
         * the level ghosts of its B, E and total ion charge density and flux filled again. The
         * coarser MHD levels do not change here, nor do their mirrors.
         */
        void synchronize(level_t& level) final
        {
            PHARE_LOG_SCOPE(3, "MHDHybridMessengerStrategy::synchronize");

            assertFirstLevel_(level.getLevelNumber());
            auto& model     = hybridModel_or_throw_();
            auto const time = afterPushCoarseTime_;
            auto& mhdLevel  = *mhdLevel_(levelHierarchy_(level));

            mhdMessenger_->applyFloors(mhdState_, mhdLevel, gamma_, te_, mhdFloors_);
            coarsenStateOntoMHD_(model, level, mhdLevel, time);

            mhdMessenger_->fillStateGhosts(mhdState_, mhdLevel, time);
            computeMirror_(mhdLevel, rho_, rhoV_, B1_, mirrorAtEnd_(), time);
            copyMomentMirrorToStart_(mhdLevel, time);

            // What the hybrid level holds at `time` from the MHD state before it was corrected,
            // and the next step reads before any fill: the moments of the nodes its level ghost
            // particles reach and the level ghosts of the total ones (read by the first Ohm's law
            // of the next step), and the level ghosts of B (SolverPPC::average_ averages B, ghosts
            // included, into the B that pushes the particles). All, and E, again from the
            // corrected state.
            auto& ions = model.state.ions;
            if (beforeMomentRefresh_)
                beforeMomentRefresh_(model, level);
            auto const before = saveMoments_(level, ions);
            auto reach        = levelGhostReach_(level, ions, time);

            spawnLevelGhosts_(nullptr, level, model, SpawnSet::levelGhostOld, time,
                              /*transient=*/false);
            copyLevelGhostOldToPushable_(level, ions);

            addReach_(reach, levelGhostReach_(level, ions, time));
            depositMoments_(model, level, time);
            keepRefreshedMomentsOnly_(level, ions, before, reach);
            fillIonMomentGhosts(ions, level, time);

            fillMagneticGhosts(model.state.electromag.B, level, time);
            fillElectricGhosts(model.state.electromag.E, level, time);
        }


        /**
         * @brief The MHD level coarserLevelNumber is to redo its step with, on the faces and
         * edges under the hybrid level, the fluxes and the E the hybrid level summed over its
         * substeps; the last point of the time integration of the fluxes is syncTime. As between
         * two MHD levels (MHDMessenger::reflux), the patch ghosts of the coarse fluxes and E are
         * then refilled.
         */
        void reflux(int const coarserLevelNumber, int const fineLevelNumber,
                    double const syncTime) override
        {
            PHARE_LOG_SCOPE(3, "MHDHybridMessengerStrategy::reflux");

            assertFirstLevel_(fineLevelNumber);
            auto& model = hybridModel_or_throw_();
            auto& level = *hierarchy_->getPatchLevel(fineLevelNumber);

            accumulateFluxes_(model, level, syncTime);
            if (boundaryFlux_ != BoundaryFlux::moments and !fluxInjection_)
                addCrossingFluxes_(level);
            copyFaradaySumToMHD_(level);

            refluxSchedule_->coarsenData();
            mhdMessenger_->refillRefluxedPatchGhosts(coarserLevelNumber, syncTime);
        }


        /**
         * @brief After a finer hybrid level synchronized onto the first hybrid level and that
         * level redid its Faraday step (SolverPPC::reflux), the ghosts of what changed are
         * refilled, as HybridHybridMessengerStrategy::postSynchronize does for its levels: E, and
         * the patch ghosts of the total ion charge density and flux, this flux being averaged to
         * the E nodes again.
         */
        void postSynchronize(IPhysicalModel& model, level_t& level, double const time) override
        {
            assertFirstLevel_(level.getLevelNumber());
            auto& hybridModel = static_cast<HybridModel&>(model);
            fillElectricGhosts(hybridModel.state.electromag.E, level, time);
            chargeDensityPatchGhostsRefiners_.fill(level.getLevelNumber(), time);
            chargeFluxPatchGhostsRefiners_.fill(level.getLevelNumber(), time);
            averageChargeFluxToENodes_(hybridModel.state.ions, level);
        }


        /**
         * @brief The ion moments of the populations, the electron density, J and the electron
         * pressure that the fluxes and the synchronization use, deposited at `time` on `level`
         * (depositFluidMoments_), at each face of each patch: fn(direction, face, point), with
         * `direction` an integral constant, `face` the AMR index of the face, and point a
         * core::HybridFluidPoint. Used by the fluxes handed back, and by tests.
         */
        template<typename Fn>
        void forEachFacePoint(HybridModel& model, level_t& level, double const time, Fn&& fn)
        {
            depositFluidMoments_(model, level, time);
            forEachFacePoint_(model, level,
                              [&](auto const& /*patch*/, auto const direction, auto const& face,
                                  auto const& /*mhdLocal*/,
                                  auto const& point) { fn(direction, face, point); });
        }

        //! for tests, see FluxInjection; an empty function restores the fluxes of the moments
        void setFluxInjection(FluxInjection injection) { fluxInjection_ = std::move(injection); }

        //! the particles crossing the border of the level, unless the fluxes are the moments'
        Crossings* boundaryCrossings(patch_t const& patch) override
        {
            if (boundaryFlux_ == BoundaryFlux::moments)
                return nullptr;
            auto& crossings    = crossings_[patch.getGlobalId()];
            crossings.velocity = crossingVelocity_;
            if (crossings.levelBoxes.empty())
                crossings.levelBoxes = inLevelBoxes_.at(patch.getGlobalId());
            return &crossings;
        }

        BoundaryFlux boundaryFlux() const { return boundaryFlux_; }

        //! for tests: fn(crossing) for each core::BoundaryCrossing the patches of this rank
        //! counted since the start of the MHD step (the last one after its synchronization)
        template<typename Fn>
        void forEachBoundaryCrossing(Fn&& fn) const
        {
            for (auto const& [_, crossings] : crossings_)
                for (auto const& crossing : crossings.crossings)
                    fn(crossing);
        }

        //! for tests: the mass of the crossings no border face took (core::BoundaryCrossings)
        double unattributedCrossingMass() const
        {
            double mass = 0;
            for (auto const& [_, crossings] : crossings_)
                mass += crossings.unattributed;
            return mass;
        }

        /**
         * @brief For tests: fn(direction, face, mass, momentum, energy) at each domain face of
         * each patch of `level` (inside it zero with BoundaryFlux::crossings), the fluxes handed
         * back at the last reflux (the time averages over the MHD step the MHD level redid its step
         * with), `face` its AMR index.
         */
        template<typename Fn>
        void forEachHandedFlux(level_t& level, Fn&& fn)
        {
            for (auto& patch : mhdRM_->enumerate(level, *fluxSum_))
            {
                auto const layout = layoutFromPatch<MHDLayout>(*patch);
                core::for_N<dimension>([&](auto const direction) {
                    constexpr std::size_t d = direction;
                    auto f                  = fluxOf_<d>(*fluxSum_);
                    layout.domain_amr_lcl_idx(f.rho, [&](auto const& amr, auto const& local) {
                        std::array<double, 3> momentum;
                        for (std::size_t c = 0; c < 3; ++c)
                            momentum[c] = f.rhoV(components_[c])(local);
                        fn(d, amr, f.rho(local), momentum, f.Etot(local));
                    });
                });
            }
        }

        //! for tests: called in synchronize just before the moments of the hybrid level are
        //! deposited again, with the hybrid model and level
        void setBeforeMomentRefresh(std::function<void(HybridModel&, level_t&)> fn)
        {
            beforeMomentRefresh_ = std::move(fn);
        }

        //! the adiabatic index the fluxes and the synchronization use, the MHD model's
        double gamma() const { return gamma_; }

        //! the names of the fluid moments deposited on the hybrid level, for tests
        struct DepositNames
        {
            std::string rho, massFlux, ne, chargeFlux, momentumX, momentumY;
        };
        DepositNames depositNames() const
        {
            return {depRho_.name(),        depMassFlux_.name(),  depNe_.name(),
                    depChargeFlux_.name(), depMomentumX_.name(), depMomentumY_.name()};
        }


        //! the particle source of the level ghost particle fills of the second hybrid level
        std::shared_ptr<LevelGhostParticleSource> levelGhostParticleSource() const
        {
            return particleSource_;
        }

        //! the base of the particle generators of the populations without a seed of their own,
        //! drawn once per simulation, the same on all ranks
        std::uint64_t spawnSeedBase() const { return seedBase_; }

        //! the index of the MHD state the spawn draws from, which keys its generators with the
        //! seed: the number of MHD steps made since the first hybrid level exists (the coarse
        //! step index for a level made at the start), the same on all ranks
        std::uint64_t mhdStateIndex() const { return mhdStateIndex_; }

    private:
        // sets the particles the fills make while in scope
        struct SpawnTarget
        {
            SpawnTarget(
                SpawnStrategy& spawn, SpawnSet const set, std::uint64_t const stateIndex,
                double const time, IonsT& ions, PeriodicCells<dimension> const& periodicCells,
                std::map<SAMRAI::hier::GlobalId, core::LevelGhostCells<dimension>> levelGhostCells
                = {})
                : spawn_{spawn}
            {
                spawn_.setTarget(set, stateIndex, time, &ions, periodicCells,
                                 std::move(levelGhostCells));
            }
            ~SpawnTarget() { spawn_.clearTarget(); }

            SpawnStrategy& spawn_;
        };


        // the finer hybrid levels have the messenger between two hybrid levels
        void assertFirstLevel_(int const levelNumber) const
        {
            if (levelNumber != firstLevel_)
                throw std::runtime_error(
                    "MHD-hybrid messenger used for level " + std::to_string(levelNumber)
                    + ", it handles the first hybrid level " + std::to_string(firstLevel_)
                    + " only (finer hybrid levels are not supported yet)");
        }


        /**
         * @brief Where a level of the first hybrid level's resolution comes too close to what only
         * the MHD levels can touch: the physical faces and the body, which are boundary conditions
         * of the MHD model. A cell this level reads, itself or for its ghosts, must not be beyond a
         * face, nor partly in the body.
         */
        class MHDOnlyZones
        {
            using Body       = MHDModel::inner_boundary_manager_type::geometry_type;
            using point_type = core::Point<double, dimension>;

        public:
            struct Face
            {
                std::size_t direction;
                bool upper;
                int cells; //!< of the last MHD level, between it and the box
            };

            //! cells of an MHD level below the last one that a fill reads in these zones
            struct ReadBelow
            {
                int level;
                //! the face, with whether it is the upper one, or none for the body
                std::optional<std::pair<std::size_t, bool>> face;
            };

            MHDOnlyZones(SAMRAI::hier::PatchHierarchy const& hierarchy, int const levelNumber,
                         HybridFillReach const& reach, Body const* const body)
                : cellsAsked_{reach.cells()}
                , ratioToCoarser_{hierarchy.getRatioToCoarserLevel(levelNumber)}
                , body_{body}
                , cellsRead_{std::make_shared<CellsReadInRecursions<dimension>>(
                      hierarchy, levelNumber - 1, reach)}
            {
                auto const ratio = hierarchy.getPatchLevel(levelNumber - 1)->getRatioToLevelZero()
                                   * ratioToCoarser_;
                domain_ = physicalDomainClipFor<dimension>(hierarchy, ratio);

                auto const& grid = dynamic_cast<SAMRAI::geom::CartesianGridGeometry const&>(
                    *hierarchy.getGridGeometry());
                for (std::size_t d = 0; d < dimension; ++d)
                {
                    origin_[d]   = grid.getXLower()[d];
                    meshSize_[d] = grid.getDx()[d] / ratio(static_cast<int>(d));
                }
                for (int ln = 0; ln < levelNumber; ++ln)
                {
                    auto const toLevelZero = hierarchy.getPatchLevel(ln)->getRatioToLevelZero();
                    auto& meshSize         = mhdMeshSizes_.emplace_back();
                    for (std::size_t d = 0; d < dimension; ++d)
                        meshSize[d] = grid.getDx()[d] / toLevelZero(static_cast<int>(d));
                }
            }

            //! the first face `box` is too close to
            std::optional<Face> closeFace(SAMRAI::hier::Box const& box) const
            {
                for (std::size_t i = 0; i < dimension; ++i)
                {
                    auto const d      = static_cast<int>(i);
                    int const toLower = (box.lower(d) - domain_.lower[i]) / ratioToCoarser_(d);
                    int const toUpper = (domain_.upper[i] - box.upper(d)) / ratioToCoarser_(d);
                    if (std::min(toLower, toUpper) < cellsAsked_)
                        return Face{i, toUpper <= toLower, std::min(toLower, toUpper)};
                }
                return std::nullopt;
            }

            bool closeToBody(SAMRAI::hier::Box const& box) const
            {
                auto around = box;
                around.grow(ratioToCoarser_ * cellsAsked_);
                return touchesBody_(phare_box_from<dimension>(around), meshSize_);
            }

            /**
             * @brief The first cells of the MHD levels below the last one that the fills around
             * `hybridBoxes` read in these zones, where the last MHD level does not cover what they
             * read. The boxes are those of the first hybrid level, in cells of the last MHD level.
             */
            std::optional<ReadBelow>
            readBelow(std::vector<core::Box<int, dimension>> const& hybridBoxes) const
            {
                for (auto const& [level, box] : (*cellsRead_)(hybridBoxes, /*extension=*/0))
                {
                    if (auto const face = cellsRead_->faceCrossed(level, box))
                        return ReadBelow{level, face};
                    for (auto const& image : cellsRead_->images(level, box))
                        if (touchesBody_(image, mhdMeshSizes_[level]))
                            return ReadBelow{level, std::nullopt};
                }
                return std::nullopt;
            }

        private:
            bool touchesBody_(core::Box<int, dimension> const& box,
                              point_type const& meshSize) const
            {
                if (!body_)
                    return false;
                point_type lower, upper;
                for (std::size_t i = 0; i < dimension; ++i)
                {
                    lower[i] = origin_[i] + meshSize[i] * box.lower[i];
                    upper[i] = origin_[i] + meshSize[i] * (box.upper[i] + 1);
                }
                return body_->signedDistanceToBox(lower, upper) <= 0.;
            }

            int cellsAsked_;
            SAMRAI::hier::IntVector ratioToCoarser_;
            Body const* body_;
            core::Box<int, dimension> domain_;
            point_type origin_, meshSize_;
            std::vector<point_type> mhdMeshSizes_; //!< per MHD level
            std::shared_ptr<CellsReadInRecursions<dimension> const> cellsRead_;
        };

        MHDOnlyZones mhdOnlyZones_(SAMRAI::hier::PatchHierarchy const& hierarchy,
                                   int const levelNumber) const
        {
            return {hierarchy, levelNumber, hybridFillReach_(hierarchy),
                    mhdInnerBoundary_ ? &mhdInnerBoundary_->getGeometry() : nullptr};
        }


        /**
         * @brief Throws if the first hybrid level, just made, regridded or restarted, is in the
         * MHDOnlyZones. Finer hybrid levels are nested in this one. Every rank sees the boxes of
         * all of them, so all throw or none does.
         */
        void throwIfInMHDOnlyZones_(SAMRAI::hier::PatchHierarchy const& hierarchy,
                                    int const levelNumber) const
        {
            auto const zones     = mhdOnlyZones_(hierarchy, levelNumber);
            auto const& level    = *hierarchy.getPatchLevel(levelNumber);
            auto const number    = std::to_string(levelNumber);
            auto const mhdNumber = std::to_string(levelNumber - 1);
            auto const asked     = std::to_string(cellsFromPhysicalFaces_(hierarchy));

            for (auto const& box : level.getBoxLevel()->getGlobalizedVersion().getGlobalBoxes())
            {
                if (box.isPeriodicImage())
                    continue;
                if (auto const face = zones.closeFace(box))
                    throw std::runtime_error(
                        "MHD-hybrid coupling: level " + number
                        + ", the first hybrid level, comes to " + std::to_string(face->cells)
                        + " cells of level " + mhdNumber + " from the "
                        + std::string{"xyz"[face->direction]} + (face->upper ? "upper" : "lower")
                        + " face, which only the MHD levels can touch: it must stay at least "
                        + asked + " cells away");
                if (zones.closeToBody(box))
                    throw std::runtime_error(
                        "MHD-hybrid coupling: level " + number
                        + ", the first hybrid level, comes too close to the inner boundary "
                        + mhdInnerBoundary_->getGeometry().name()
                        + ", which only the MHD levels can touch: the " + asked + " cells of level "
                        + mhdNumber + " around it must be out of the body");
            }
            throwIfReadsMHDOnlyZones_(hierarchy, levelNumber);
        }

        /**
         * @brief Throws if a fill of the hybrid levels reads, on an MHD level below the last one,
         * cells in the MHDOnlyZones: the last MHD level does not cover what is read there. Checked
         * when the first hybrid level is made and when a level below it is replaced.
         */
        void throwIfReadsMHDOnlyZones_(SAMRAI::hier::PatchHierarchy const& hierarchy,
                                       int const levelNumber) const
        {
            if (levelNumber < 2)
                return;
            auto const zones = mhdOnlyZones_(hierarchy, levelNumber);
            auto const read  = zones.readBelow(
                coarsenedBoxesOf<dimension>(*hierarchy.getPatchLevel(levelNumber)));
            if (!read)
                return;
            auto const number    = std::to_string(levelNumber);
            auto const mhdNumber = std::to_string(levelNumber - 1);
            throw std::runtime_error(
                "MHD-hybrid coupling: level " + number
                + ", the first hybrid level, comes too close to the border of level " + mhdNumber
                + " near "
                + (read->face ? "the " + std::string{"xyz"[read->face->first]}
                                    + (read->face->second ? "upper" : "lower") + " face"
                              : "the inner boundary " + mhdInnerBoundary_->getGeometry().name())
                + ", which only the MHD levels can touch: its ghosts are refined from cells of "
                  "level "
                + std::to_string(read->level) + " that reach "
                + (read->face ? "beyond this face" : "into the body") + ". Level " + mhdNumber
                + " must cover the " + std::to_string(cellsFromPhysicalFaces_(hierarchy))
                + " cells around level " + number + " there");
        }

        /**
         * @brief How far from a physical face the first hybrid level must stay, in cells of the
         * last MHD level: the ghosts of the widest field filled on it (the MHD state), in these
         * cells, and the stencil of the refinement they are filled with. The cells read are then
         * all in the domain, for E and the ion moments too, which have no boundary condition.
         *
         * A finer hybrid level whose border is that of the first one is counted too. Its level
         * ghost particles are split in the same fills as the MHD state: the stencil is then at
         * least that of the split. See HybridFillReach.
         */
        int cellsFromPhysicalFaces_(SAMRAI::hier::PatchHierarchy const& hierarchy) const
        {
            return hybridFillReach_(hierarchy).cells();
        }

        HybridFillReach hybridFillReach_(SAMRAI::hier::PatchHierarchy const& hierarchy) const
        {
            SAMRAI::tbox::Dimension const dim{static_cast<unsigned short>(dimension)};
            auto stencil = makeShadowStrategy_()->getRefineOpStencilWidth(dim);
            for (auto const& op :
                 {mhdFieldRefineOp_, mhdVecFieldRefineOp_, mhdBRefineOp_, Etot1RefineOp_,
                  EfieldRefineOp_, chargeDensityRefineOp_, chargeFluxRefineOp_})
                stencil.max(op->getStencilWidth(dim));
            int width = stencil.max();
            int const hybridLevels = hierarchy.getMaxNumberOfLevels() - firstLevel_;
            if (hybridLevels > 1)
                width = std::max(width,
                                 static_cast<int>(core::ghostWidthForParticles<interpOrder>()));

            return {.ghosts       = static_cast<int>(MHDLayout::options.field_ghost_width),
                    .stencil      = width,
                    .hybridLevels = hybridLevels};
        }


        // the populations as declared for a run with both models (pharein MHDModel)
        std::vector<SpawnPopulation> spawnPopulations_(IonsT const& ions)
        {
            std::vector<SpawnPopulation> populations;
            bool anyUnseeded = false;
            for (auto const& pop : ions)
                anyUnseeded = anyUnseeded or !hasSeed_(pop.particleInitializerInfo());

            // a restarted run goes on with the base of the run it continues
            if (anyUnseeded and !restartState_.restored())
                seedBase_ = mpi::all_get_from_rank_0([]() {
                    std::random_device device;
                    return std::size_t{(std::uint64_t{device()} << 32) ^ std::uint64_t{device()}};
                });

            for (auto const& pop : ions)
            {
                auto const& info = pop.particleInitializerInfo();
                populations.push_back(SpawnPopulation{
                    .name     = pop.name(),
                    .mass     = pop.mass(),
                    .charge   = pop.charge(),
                    .fraction = info["fraction"].template to<double>(),
                    .nbrPartPerCell
                    = static_cast<std::uint32_t>(info["nbr_part_per_cell"].template to<int>()),
                    .seed = hasSeed_(info) ? seedOf_(info) : seedBase_});
            }
            return populations;
        }

        static bool hasSeed_(auto const& info)
        {
            return info.contains("init") and info["init"].contains("seed")
                   and info["init"]["seed"].template to<std::optional<std::size_t>>().has_value();
        }

        static std::uint64_t seedOf_(auto const& info)
        {
            return *info["init"]["seed"].template to<std::optional<std::size_t>>();
        }


        // The operators of the MHD state (rho, rhoV, B1) take the refinement limiter of the run, in
        // every fill of the shadow and in the recursion frames of the second hybrid level. With a
        // limiter, Etot1 is not refined itself but rebuilt from the refined ion pressure
        // (makeIonPressureStrategy_).
        void makeRefineOperators_(RefinementConfig const& config)
        {
            refinementConfig_ = config;
            mhdFieldRefineOp_ = std::make_shared<KernelFieldRefineOperator<MHDLayout, MHDGrid>>(
                makeRefineKernel<MHDLayout, MHDGrid>(config.order, config.limiter));
            mhdVecFieldRefineOp_ = std::make_shared<KernelVecFieldRefineOperator<MHDVecFieldData>>(
                makeRefineKernel<MHDLayout, MHDGrid>(config.order, config.limiter));
            mhdBRefineOp_ = std::make_shared<KernelVecFieldRefineOperator<MHDVecFieldData>>(
                makeMagneticRefineKernel<MHDLayout, MHDGrid>(config.order, config.limiter));
            // as HybridHybridMessengerStrategy::makeRefineOperators_: not limited
            RefinementLimiter const none{};
            EfieldRefineOp_ = std::make_shared<KernelVecFieldRefineOperator<HybVecFieldData>>(
                makeRefineKernel<GridLayoutT, GridT>(config.order, none));
            chargeDensityRefineOp_
                = std::make_shared<KernelFieldRefineOperator<GridLayoutT, GridT>>(
                    makeRefineKernel<GridLayoutT, GridT>(config.order, none));
            chargeFluxRefineOp_ = std::make_shared<KernelVecFieldRefineOperator<HybVecFieldData>>(
                makeRefineKernel<GridLayoutT, GridT>(config.order, none));
        }


        // The refine operator of the shadow Etot1: without a limiter, that of the other fields.
        // With one, Etot1 is computed by ionPressureStrategy_, made here, and the message of a
        // spawn that stops names the coarse cell, or those of the stencil, without a positive ion
        // pressure.
        void makeIonPressureStrategy_()
        {
            if (refinementConfig_.limiter.rule() == FieldRefinementLimiter::None)
            {
                Etot1RefineOp_ = mhdFieldRefineOp_;
                return;
            }

            auto const [rhoId, rhoVId, Etot1Id, B1Id]
                = mhdRM_->getIDsList(rho_.name(), rhoV_.name(), Etot1_.name(), B1_.name());
            ionPressureStrategy_ = std::make_shared<IonPressureStrategy>(
                makeRefineKernel<MHDLayout, MHDGrid>(refinementConfig_.order,
                                                     refinementConfig_.limiter),
                *spawn_,
                typename IonPressureStrategy::IDs{
                    .rho = rhoId, .rhoV = rhoVId, .Etot1 = Etot1Id, .B1 = B1Id},
                firstLevel_);
            Etot1RefineOp_ = ionPressureStrategy_->etot1Operator();

            spawn_->explainInvalidCellsWith([&strategy = *ionPressureStrategy_](
                                                patch_t const& coarse, auto const& cell) {
                std::string causes;
                auto const describe = [&](auto const& coarseCell, double const rho, auto const& s) {
                    return SpawnStrategy::describeInvalidCell(
                        coarse.getPatchLevelNumber(), coarseCell,
                        coarse.getPatchData(strategy.ids().Etot1)->getTime(), rho, s);
                };
                strategy.ifInvalidParent(coarse, cell, [&](auto const&... invalid) {
                    causes += "; it is in a coarse cell no ion can be made from, "
                              + describe(invalid...);
                });
                if (causes.empty())
                    strategy.forEachInvalidNeighbour(coarse, cell, [&](auto const&... invalid) {
                        causes
                            += "; it is refined from a coarse neighbour, " + describe(invalid...);
                    });
                return causes;
            });
        }


        // the patch strategies of the MHD state, as between two MHD levels, then with a limiter
        // the rebuild of Etot1, which reads B after the divergence-preserving touch-up, then the
        // spawn, which reads the whole state
        std::shared_ptr<CompositeRefinePatchStrategy> makeShadowStrategy_() const
        {
            auto const [rhoId, rhoVId, Etot1Id, B1Id]
                = mhdRM_->getIDsList(rho_.name(), rhoV_.name(), Etot1_.name(), B1_.name());

            auto magStrat = std::make_shared<MHDMagneticStrategy>(*mhdBoundaryManager_);
            magStrat->registerIDs(B1Id);
            auto rhoStrat = std::make_shared<MHDFieldStrategy>(*mhdBoundaryManager_);
            rhoStrat->registerIDs(rhoId);
            auto rhoVStrat = std::make_shared<MHDVecFieldStrategy>(*mhdBoundaryManager_);
            rhoVStrat->registerIDs(rhoVId);
            auto Etot1Strat = std::make_shared<MHDFieldStrategy>(*mhdBoundaryManager_);
            Etot1Strat->registerIDs(Etot1Id);

            std::vector<CompositeRefinePatchStrategy::strategy_ptr> strategies{
                magStrat, rhoStrat, rhoVStrat, Etot1Strat};
            if (ionPressureStrategy_)
                strategies.push_back(ionPressureStrategy_);
            strategies.push_back(spawn_);
            return std::make_shared<CompositeRefinePatchStrategy>(std::move(strategies));
        }


        // the shadow is filled as an MHD level from the MHD level below, but for Etot1 with a
        // limiter (see MHDMessenger::registerInitComms_ and registerGhostComms_)
        void registerShadowComms_()
        {
            makeIonPressureStrategy_();
            auto const strategy = makeShadowStrategy_();

            shadowInitRefiners_.addRefiner(
                B1_.name(),
                {{.dst         = B1_.name(),
                  .src         = B1_.name(),
                  .refineOp    = mhdBRefineOp_,
                  .fillPattern = overwriteInteriorMHDTFfillPattern_},
                 {.dst = rho_.name(), .src = rho_.name(), .refineOp = mhdFieldRefineOp_},
                 {.dst = rhoV_.name(), .src = rhoV_.name(), .refineOp = mhdVecFieldRefineOp_},
                 {.dst = Etot1_.name(), .src = Etot1_.name(), .refineOp = Etot1RefineOp_}},
                strategy);

            shadowGhostRefiners_.addRefiner(B1_.name(),
                                            {{.dst         = B1_.name(),
                                              .src         = B1_.name(),
                                              .told        = MHDMessenger<MHDModel>::BOldName,
                                              .tnew        = B1_.name(),
                                              .refineOp    = mhdBRefineOp_,
                                              .timeOp      = mhdVecFieldTimeOp_,
                                              .fillPattern = nonOverwriteInteriorMHDTFfillPattern_},
                                             {.dst         = rho_.name(),
                                              .src         = rho_.name(),
                                              .told        = MHDMessenger<MHDModel>::rhoOldName,
                                              .tnew        = rho_.name(),
                                              .refineOp    = mhdFieldRefineOp_,
                                              .timeOp      = mhdFieldTimeOp_,
                                              .fillPattern = nonOverwriteMHDFieldFillPattern_},
                                             {.dst         = rhoV_.name(),
                                              .src         = rhoV_.name(),
                                              .told        = MHDMessenger<MHDModel>::rhoVOldName,
                                              .tnew        = rhoV_.name(),
                                              .refineOp    = mhdVecFieldRefineOp_,
                                              .timeOp      = mhdVecFieldTimeOp_,
                                              .fillPattern = nonOverwriteInteriorMHDTFfillPattern_},
                                             {.dst         = Etot1_.name(),
                                              .src         = Etot1_.name(),
                                              .told        = MHDMessenger<MHDModel>::EtotOldName,
                                              .tnew        = Etot1_.name(),
                                              .refineOp    = Etot1RefineOp_,
                                              .timeOp      = mhdFieldTimeOp_,
                                              .fillPattern = nonOverwriteMHDFieldFillPattern_}},
                                            strategy);
        }


        // as between two hybrid levels (HybridHybridMessengerStrategy)
        void registerHybridSameLevelComms_(HybridMessengerInfo const& info)
        {
            for (auto const& name : info.ghostMagnetic)
            {
                auto&& [id] = hybRM_->getIDsList(name);
                auto strat  = std::make_shared<HybMagneticStrategy>(*hybBoundaryManager_);
                strat->registerIDs(id);
                magPatchGhostsRefiners_.addStaticRefiner(name, nullptr, name,
                                                         nonOverwriteInteriorTFfillPattern_, strat);
            }

            // E from the mirror on the MHD level, as between two hybrid levels
            // (HybridHybridMessengerStrategy::registerGhostComms_ and registerInitComms): the
            // ghosts and a new level between its start and end of step. For a new level both are
            // at the fill time on the last MHD level (SAMRAI copies the start), not on a coarser
            // one inside its step
            elecGhostsRefiners_.addTimeRefiners(
                info.ghostElectric, info.modelElectric, substepStartE_.name(), EfieldRefineOp_,
                hybVecFieldTimeOp_, nonOverwriteInteriorTFfillPattern_);
            for (auto const& name : info.initElectric)
                electricInitRefiners_.addTimeRefiner(name, info.modelElectric,
                                                     substepStartE_.name(), EfieldRefineOp_,
                                                     hybVecFieldTimeOp_, name);
            // with it the electron pressure term it holds, which the hybrid solver takes out of the
            // E it hands back
            if (te_ > 0)
                electricInitRefiners_.addTimeRefiner(modelPressureTerm_.name(),
                                                     modelPressureTerm_.name(),
                                                     mirrorPressureTerm_.name(), EfieldRefineOp_,
                                                     hybVecFieldTimeOp_, modelPressureTerm_.name());

            // the total ion moments Ohm reads beyond the patch, from those of the mirror, as
            // between two hybrid levels (HybridHybridMessengerStrategy::registerGhostComms_)
            momentGhostsRefiners_.addTimeRefiner(
                info.modelIonDensity, info.modelIonDensity, substepStartChargeDensity_.name(),
                chargeDensityRefineOp_, hybFieldTimeOp_, info.modelIonDensity,
                nonOverwriteFieldFillPattern_);
            momentGhostsRefiners_.addTimeRefiner(
                info.modelIonChargeFlux, info.modelIonChargeFlux, substepStartChargeFlux_.name(),
                chargeFluxRefineOp_, hybVecFieldTimeOp_, info.modelIonChargeFlux,
                nonOverwriteInteriorTFfillPattern_);

            domainGhostPartRefiners_.addStaticRefiners(
                info.patchGhostParticles, nullptr, info.patchGhostParticles,
                std::make_shared<ParticleDomainFromGhostFillPattern<GridLayoutT>>());

            for (auto const& name : info.interiorParticles)
            {
                auto&& [id] = hybRM_->getIDsList(name);
                domainParticlesCopy_.registerRefine(id, id, id, nullptr);
            }

            for (auto const& vecfield : info.ghostFlux)
                popFluxBorderSumRefiners_.emplace_back(hybRM_).addStaticRefiner(
                    vecfield, nullptr, vecfield,
                    std::make_shared<
                        TensorFieldGhostInterpOverlapFillPattern<GridLayoutT, /*rank_=*/1>>());

            for (auto const& field : info.sumBorderFields)
                popDensityBorderSumRefiners_.emplace_back(hybRM_).addStaticRefiner(
                    field, nullptr, field,
                    std::make_shared<FieldGhostInterpOverlapFillPattern<GridLayoutT>>());
        }


        void buildSameLevelSchedules_(hierarchy_ptr const& hierarchy, int const levelNumber)
        {
            auto const level = hierarchy->getPatchLevel(levelNumber);

            levelGhostOwnership_.clear();
            auto const neighbors = makeLevelGhostNeighbors<GridLayoutT>(*hierarchy, levelNumber);
            for (auto const& patch : *level)
                levelGhostOwnership_.emplace(
                    patch->getGlobalId(),
                    makeLevelGhostOwnershipFor<GridLayoutT>(*patch, neighbors));

            inLevelBoxes_.clear();
            borderFaces_.clear();
            crossings_.clear();
            auto const levelBoxes = periodicImagesOfLevelBoxes<dimension>(*hierarchy, *level);
            for (auto const& patch : *level)
            {
                auto const around = core::grow(phare_box_from<dimension>(patch->getBox()),
                                               core::BorderFaceChooser<dimension>::levelWidth);
                auto& inLevel     = inLevelBoxes_[patch->getGlobalId()];
                for (auto const& [box, _] : levelBoxes)
                    if (auto const near = around * box)
                        inLevel.push_back(*near);
                borderFaces_[patch->getGlobalId()] = borderFacesOf_(*patch);
            }
            PHARE_DEBUG_DO(checkLevelGhostOwnership<GridLayoutT>(
                               *hierarchy, *level, [&](auto const& patch) -> auto const& {
                                   return levelGhostOwnership_.at(patch.getGlobalId());
                               });)

            magPatchGhostsRefiners_.registerLevel(hierarchy, level);
            domainGhostPartRefiners_.registerLevel(hierarchy, level);
            for (auto& refiner : popFluxBorderSumRefiners_)
                refiner.registerLevel(hierarchy, level);
            for (auto& refiner : popDensityBorderSumRefiners_)
                refiner.registerLevel(hierarchy, level);
            for (auto& refiner : depositBorderSums_)
                refiner.registerLevel(hierarchy, level);
            for (auto& refiner : depositVecBorderSums_)
                refiner.registerLevel(hierarchy, level);
            for (auto& refiner : crossingBorderSums_)
                refiner.registerLevel(hierarchy, level);
            for (auto& refiner : crossingVecBorderSums_)
                refiner.registerLevel(hierarchy, level);
            chargeDensityPatchGhostsRefiners_.registerLevel(hierarchy, level);
            chargeFluxPatchGhostsRefiners_.registerLevel(hierarchy, level);
        }

        // the schedules built from the MHD level
        void removeInterLevelSchedules_(int const levelNumber)
        {
            shadowGhostRefiners_.removeLevel(levelNumber);
            elecGhostsRefiners_.removeLevel(levelNumber);
            momentGhostsRefiners_.removeLevel(levelNumber);
            refluxSchedule_.reset();
            syncSchedule_.reset();
        }


        static auto levelsOf_(hierarchy_ptr const& hierarchy, int const lo, int const hi)
        {
            std::vector<std::weak_ptr<level_t>> levels;
            for (auto ilvl = lo; ilvl <= hi; ++ilvl)
                levels.emplace_back(hierarchy->getPatchLevel(ilvl));
            return levels;
        }

        static bool builtOnCurrentLevels_(auto const& builtOn, hierarchy_ptr const& hierarchy,
                                          int const lo, int const hi)
        {
            if (!builtOn)
                return false;
            for (auto ilvl = lo; ilvl <= hi; ++ilvl)
                if ((*builtOn)[ilvl - lo].lock() != hierarchy->getPatchLevel(ilvl))
                    return false;
            return true;
        }


        /**
         * @brief Makes the old or new level ghost particles of the level, replacing those it
         * holds: the shadow ghosts are filled at `time`, and the spawn strategy makes particles in
         * the level ghost cells of the fill boxes. `hierarchy` is needed for a transient
         * schedule (level creation and regrid), the stored one is used otherwise.
         */
        void spawnLevelGhosts_(hierarchy_ptr const& hierarchy, level_t& level, HybridModel& model,
                               SpawnSet const set, double const time, bool const transient)
        {
            auto const ln = level.getLevelNumber();
            auto& ions    = model.state.ions;
            for (auto& patch : hybRM_->enumerate(level, ions))
                for (auto& pop : ions)
                    (set == SpawnSet::levelGhostOld ? pop.levelGhostParticlesOld()
                                                    : pop.levelGhostParticlesNew())
                        .clear();

            prepareShadowGhostFill_(level, model.state.electromag.B);
            SpawnTarget target{*spawn_,
                               set,
                               mhdStateIndex_,
                               time,
                               ions,
                               periodicCellsFor<dimension>(levelHierarchy_(level), level),
                               levelGhostCells_(level)};
            if (transient)
                shadowGhostRefiners_.fillTransient(hierarchy, hierarchy->getPatchLevel(ln), time);
            else
                shadowGhostRefiners_.fillByKey(B1_.name(), ln, time);
        }


        // per patch, the level ghost cells inside the physical domain
        auto levelGhostCells_(level_t& level) const
        {
            std::map<SAMRAI::hier::GlobalId, core::LevelGhostCells<dimension>> cells;
            auto const& hierarchy = levelHierarchy_(level);
            auto const neighbors  = makeSameLevelNeighbors(hierarchy, level.getLevelNumber());
            auto const clip       = physicalDomainClipFor<dimension>(hierarchy, level);
            for (auto const& patch : level)
                cells.emplace(patch->getGlobalId(),
                              makeLevelGhostCellsFor<GridLayoutT>(*patch, neighbors, clip));
            return cells;
        }

        // the hierarchy the shadow ghost schedules of `level` were built on
        SAMRAI::hier::PatchHierarchy const& levelHierarchy_(level_t const& level) const
        {
            if (!hierarchy_)
                throw std::runtime_error("MHD-hybrid messenger: no hierarchy registered for level "
                                         + std::to_string(level.getLevelNumber()));
            return *hierarchy_;
        }


        /**
         * @brief The shadow ghosts of `level` at fillTime: the shadow B interior takes the
         * hybrid B (the divergence-preserving refinement of the level ghost faces matches the
         * faces of the level border), then its ghosts are refined from the MHD level.
         */
        void fillShadowGhosts_(level_t const& level, VecFieldT& hybridB, double const fillTime)
        {
            prepareShadowGhostFill_(level, hybridB);
            shadowGhostRefiners_.fillByKey(B1_.name(), level.getLevelNumber(), fillTime);
        }

        // the NaN shadow ghosts are those the fill refines (see setNaNsOnFieldGhosts_)
        void prepareShadowGhostFill_(level_t const& level, VecFieldT& hybridB)
        {
            copyHybridBToShadow_(level, hybridB);
            for (auto& patch : mhdRM_->enumerate(level, rho_, rhoV_, Etot1_, B1_))
            {
                setNaNsOnFieldGhosts_<MHDLayout>(rho_);
                setNaNsOnFieldGhosts_<MHDLayout>(Etot1_);
                for (auto& component : rhoV_)
                    setNaNsOnFieldGhosts_<MHDLayout>(component);
                for (auto& component : B1_)
                    setNaNsOnFieldGhosts_<MHDLayout>(component);
            }
        }


        //! hybrid B := shadow B on the hybrid ghost box, or on its NaN nodes only
        void copyShadowB_(level_t const& level, VecFieldT& hybridB, bool const onlyNaN)
        {
            for (auto& patch : hybRM_->enumerate(level, hybridB))
            {
                auto const onPatch   = mhdRM_->setOnPatch(*patch, B1_);
                auto const hybLayout = layoutFromPatch<GridLayoutT>(*patch);
                auto const mhdLayout = layoutFromPatch<MHDLayout>(*patch);
                for (auto const component : components_)
                {
                    auto& dst       = hybridB(component);
                    auto const& src = B1_(component);
                    hybLayout.ghost_amr_lcl_idx(dst, [&](auto const& amr, auto const& local) {
                        if (!onlyNaN or std::isnan(dst(local)))
                            dst(local) = src(mhdLayout.AMRToLocal(amr));
                    });
                }
            }
        }

        //! shadow B := hybrid B on the hybrid domain nodes, boundary faces included
        void copyHybridBToShadow_(level_t const& level, VecFieldT& hybridB)
        {
            for (auto& patch : hybRM_->enumerate(level, hybridB))
            {
                auto const onPatch   = mhdRM_->setOnPatch(*patch, B1_);
                auto const hybLayout = layoutFromPatch<GridLayoutT>(*patch);
                auto const mhdLayout = layoutFromPatch<MHDLayout>(*patch);
                for (auto const component : components_)
                {
                    auto const& src = hybridB(component);
                    auto& dst       = B1_(component);
                    hybLayout.domain_amr_lcl_idx(src, [&](auto const& amr, auto const& local) {
                        dst(mhdLayout.AMRToLocal(amr)) = src(local);
                    });
                }
            }
        }


        //! the last MHD level, below the first hybrid level
        level_ptr mhdLevel_(SAMRAI::hier::PatchHierarchy const& hierarchy) const
        {
            return hierarchy.getPatchLevel(firstLevel_ - 1);
        }


        // the hybrid fields of the mirror at one time, on an MHD level
        struct Mirror
        {
            VecFieldT& B;
            VecFieldT& E;
            FieldT& chargeDensity;
            VecFieldT& chargeFlux;
            VecFieldT& pressureTerm; //!< the electron pressure term in E
        };
        //! at the start of the step of the MHD level
        Mirror mirrorAtStart_()
        {
            return {substepStartB_, substepStartE_, substepStartChargeDensity_,
                    substepStartChargeFlux_, mirrorPressureTerm_};
        }
        //! at its end. With te_ > 0 the pressure term is kept as the E is, for a new hybrid level:
        //! its E is refined from this one, and the hybrid solver needs the pressure term that is in
        //! it. Without, it is scratch
        Mirror mirrorAtEnd_()
        {
            return {modelB_, modelE_, modelChargeDensity_, modelChargeFlux_,
                    te_ > 0 ? modelPressureTerm_ : mirrorPressureTerm_};
        }

        /**
         * @brief The mirror of the MHD state (rho, rhoV, B1) of the MHD level, stamped at `time`,
         * on each of its patches: B := the MHD B1 on the hybrid ghost box, charge density and
         * flux := those of the fluid on the domain grown by one node, E := the hybrid Ohm's law on
         * the state and the external field of the MHD level (static: the same at the start and at
         * the end of the step). The mirror, its scratch and the empty particle arrays are allocated
         * on the level's patches the first time (and on the new patches of a regridded level). An
         * error stops every rank (stopCoupledRun): the ranks fill schedules right after.
         */
        void computeMirror_(level_t& mhdLevel, MHDField& rho, MHDVecField& rhoV, MHDVecField& B1,
                            Mirror mirror, double const time)
        {
            PHARE_LOG_SCOPE(3, "MHDHybridMessengerStrategy::computeMirror_");
            for (auto& patch : mhdLevel)
                computeMirror_(*patch, rho, rhoV, B1, mirror, time);
        }

        void computeMirror_(patch_t& patch, MHDField& rho, MHDVecField& rhoV, MHDVecField& B1,
                            Mirror mirror, double const time)
        {
            for (auto* vecfield :
                 {&modelB_, &modelE_, &modelChargeFlux_, &substepStartB_, &substepStartE_,
                  &substepStartChargeFlux_, &mirrorJ_, &mirrorJi_, &mirrorPressureTerm_})
                hybRM_->allocate(*vecfield, patch, time);
            if (te_ > 0)
                hybRM_->allocate(modelPressureTerm_, patch, time);
            for (auto* field : {&modelChargeDensity_, &substepStartChargeDensity_})
                hybRM_->allocate(*field, patch, time);
            for (auto const& name : populationNames_)
                if (auto const id = *hybRM_->getID(name); !patch.checkAllocated(id))
                    patch.allocatePatchData(id, time);

            auto const pressureTerm = [this](auto const& layout, auto const& ne, auto& term) {
                electrons_.pressureTermAt(layout, ne, term);
            };
            try
            {
                auto const mirrorOnPatch = hybRM_->setOnPatch(
                    patch, mirror.B, mirror.E, mirror.chargeDensity, mirror.chargeFlux, mirrorJ_,
                    mirrorJi_, mirror.pressureTerm);
                auto const onPatch   = mhdRM_->setOnPatch(patch, rho, rhoV, B1, mhdExternalField_);
                auto const hybLayout = layoutFromPatch<GridLayoutT>(patch);
                auto const mhdLayout = layoutFromPatch<MHDLayout>(patch);
                MHDLevelOhm{hybLayout, mhdLayout, spawn_->chargePerMass(), hybridOhm_,
                            electrons_.hallDensity()}(
                    rho, rhoV, B1, mhdExternalField_, mirror.B, mirrorJ_, mirror.chargeDensity,
                    mirror.chargeFlux, mirrorJi_, mirror.pressureTerm, pressureTerm, mirror.E);
                for (auto* vecfield :
                     {&mirror.B, &mirror.E, &mirror.chargeFlux, &mirror.pressureTerm})
                    hybRM_->setTime(*vecfield, patch, time);
                hybRM_->setTime(mirror.chargeDensity, patch, time);
            }
            catch (std::exception const& e)
            {
                stopCoupledRun(std::string{e.what()} + ", time " + std::to_string(time));
            }
        }

        // the mirror at the start and at the end of the step both of the MHD state at `time`: a
        // new or regridded first hybrid level, whose fills until the next step are not
        // interpolated in time
        void computeMirrorNow_(level_t& mhdLevel, double const time)
        {
            computeMirror_(mhdLevel, rho_, rhoV_, B1_, mirrorAtStart_(), time);
            computeMirror_(mhdLevel, rho_, rhoV_, B1_, mirrorAtEnd_(), time);
        }

        /**
         * @brief The mirrors of the MHD levels below the last one, on the patches the fills of the
         * hybrid levels read (CellsReadInRecursions): none if the last MHD level covers all they
         * read. Such a level is ahead during the substeps of the next finer one: its mirror at the
         * start of its step is that of the state saved then, the other that of its current state,
         * each at the time of this state. They are computed again when these times have changed, or
         * always: a level made anew may follow a correction of the state (reflux, average).
         */
        void computeCoarserMirrors_(hierarchy_ptr const& hierarchy, bool const always)
        {
            if (firstLevel_ < 2)
                return;
            PHARE_LOG_SCOPE(3, "MHDHybridMessengerStrategy::computeCoarserMirrors_");

            if (!builtOnCurrentLevels_(coarserMirrorsOf_, hierarchy, 0, firstLevel_))
            {
                coarserMirrorPatches_ = patchesReadInRecursions_(*hierarchy);
                coarserMirrorsOf_     = levelsOf_(hierarchy, 0, firstLevel_);
            }

            auto const [startRhoId, endRhoId] = mhdRM_->getIDsList(rhoOld_.name(), rho_.name());
            auto const [startEId, endEId]
                = hybRM_->getIDsList(substepStartE_.name(), modelE_.name());
            for (auto const& patch : coarserMirrorPatches_)
            {
                auto const timeOf
                    = [&](int const id) { return patch->getPatchData(id)->getTime(); };
                auto const start = timeOf(startRhoId), end = timeOf(endRhoId);
                if (!always and patch->checkAllocated(endEId) and timeOf(startEId) == start
                    and timeOf(endEId) == end)
                    continue;
                // a level just made has no saved state yet: both are the current one
                if (start == end)
                    computeMirror_(*patch, rho_, rhoV_, B1_, mirrorAtStart_(), end);
                else
                    computeMirror_(*patch, rhoOld_, rhoVOld_, B1Old_, mirrorAtStart_(), start);
                computeMirror_(*patch, rho_, rhoV_, B1_, mirrorAtEnd_(), end);
            }
        }

        // the patches of this rank on the MHD levels below the last one that hold cells read by a
        // fill of the hybrid levels, or touch such cells: they hold the nodes of their border too
        auto patchesReadInRecursions_(SAMRAI::hier::PatchHierarchy const& hierarchy) const
        {
            CellsReadInRecursions<dimension> const cellsRead{hierarchy, firstLevel_ - 1,
                                                             hybridFillReach_(hierarchy)};
            std::vector<std::vector<core::Box<int, dimension>>> read(firstLevel_ - 1);
            for (auto const& [level, box] : cellsRead.withExtension(
                     coarsenedBoxesOf<dimension>(*hierarchy.getPatchLevel(firstLevel_))))
                for (auto const& image : cellsRead.images(level, box))
                    read[level].push_back(image);

            std::vector<std::shared_ptr<patch_t>> patches;
            for (int ln = 0; ln < firstLevel_ - 1; ++ln)
                for (auto const& patch : *hierarchy.getPatchLevel(ln))
                {
                    auto const around = core::grow(phare_box_from<dimension>(patch->getBox()), 1);
                    if (core::any(read[ln],
                                  [&](auto const& box) { return (around * box).has_value(); }))
                        patches.push_back(patch);
                }
            return patches;
        }

        // On the level a regrid replaces, E and its pressure term at the start of the substep :=
        // the current ones, at `time`: the new level copies them where the old one covers it, and
        // takes them at the time of the regrid
        void copyElectricToStart_(level_t& oldLevel, VecFieldT& E, double const time)
        {
            auto const copy = [&](VecFieldT& start, VecFieldT& current) {
                for (auto& patch : oldLevel)
                    hybRM_->allocate(start, *patch, time);
                for (auto& patch : hybRM_->enumerate(oldLevel, start, current))
                {
                    start.copyData(current);
                    hybRM_->setTime(start, *patch, time);
                }
            };
            copy(substepStartE_, E);
            if (te_ > 0)
                copy(mirrorPressureTerm_, modelPressureTerm_);
        }

        // The charge density and flux of the mirror at the start of the step := those at its end,
        // at `time`. After a synchronization those at the start are of a state the MHD level no
        // longer holds: the fills until the next step, all at the end of this one, do not read them
        void copyMomentMirrorToStart_(level_t& mhdLevel, double const time)
        {
            for (auto& patch :
                 hybRM_->enumerate(mhdLevel, modelChargeDensity_, modelChargeFlux_,
                                   substepStartChargeDensity_, substepStartChargeFlux_))
            {
                substepStartChargeDensity_.copyData(modelChargeDensity_);
                substepStartChargeFlux_.copyData(modelChargeFlux_);
                hybRM_->setTime(substepStartChargeDensity_, *patch, time);
                hybRM_->setTime(substepStartChargeFlux_, *patch, time);
            }
        }


        // `fill` writes the ghosts still NaN after its copy from the same level, as
        // HybridHybridMessengerStrategy::fillIonMomentGhostsCheckingNaN_
        void fillIonMomentGhosts_(IonsT& ions, level_t& level, auto&& fill)
        {
            for ([[maybe_unused]] auto& patch : hybRM_->enumerate(level, ions))
                for (auto* moment : ohmMoments_(ions))
                    setNaNsOnFieldGhosts_<GridLayoutT>(*moment);
            fill();
            PHARE_DEBUG_DO(throwIfNaNLeftInOhmMoments_(ions, level);)
            averageChargeFluxToENodes_(ions, level);
        }

        // the ion current Ohm reads, once the ghosts of the charge flux are filled
        void averageChargeFluxToENodes_(IonsT& ions, level_t& level)
        {
            for (auto& patch : hybRM_->enumerate(level, ions))
                ions.computeChargeFluxOnENodes(layoutFromPatch<GridLayoutT>(*patch));
        }

        // the total ion moments Ohm needs beyond the patch
        static auto ohmMoments_(IonsT& ions)
        {
            auto& flux = ions.chargeFlux();
            return std::array<FieldT*, 4>{&ions.chargeDensity(), &flux[0], &flux[1], &flux[2]};
        }

        void throwIfNaNLeftInOhmMoments_(IonsT& ions, level_t& level)
        {
            auto const hasNaN = [](FieldT const* moment) {
                return core::any(*moment, [](auto const value) { return std::isnan(value); });
            };
            for ([[maybe_unused]] auto& patch : hybRM_->enumerate(level, ions))
                if (core::any(ohmMoments_(ions), hasNaN))
                    throw std::runtime_error(
                        "fillIonMomentGhosts: NaN left in the ion moment ghosts of level "
                        + std::to_string(level.getLevelNumber()));
        }


        /**
         * @brief The level ghost particle source (LevelGhostParticleSource) of the second hybrid
         * level. Its fills register the MHD state as sources, refined as for the shadow, and
         * the spawn strategy, after the strategies of the MHD state, makes in the temporary
         * levels at the first hybrid level's resolution the particles of the cells that level
         * does not cover, from the MHD state of index mhdStateIndex_ (SpawnSet::recursionFrame).
         * The MHD state needs to be allocated on the levels the fills read, the MHD levels and
         * the first hybrid level (the shadow); SAMRAI allocates it on the temporary levels and,
         * for the time of the fill, on the second hybrid level.
         */
        class RecursionFrameSpawn : public LevelGhostParticleSource
        {
        public:
            explicit RecursionFrameSpawn(MHDHybridMessengerStrategy& messenger)
                : messenger_{messenger}
            {
            }

            int levelNumber() const override { return messenger_.firstLevel_ + 1; }

            void registerSources(SAMRAI::xfer::RefineAlgorithm& algorithm) const override
            {
                auto& m                                 = messenger_;
                auto const [rhoId, rhoVId, Etot1Id, B1Id] = m.mhdRM_->getIDsList(
                    m.rho_.name(), m.rhoV_.name(), m.Etot1_.name(), m.B1_.name());
                algorithm.registerRefine(B1Id, B1Id, B1Id, m.mhdBRefineOp_,
                                         m.nonOverwriteInteriorMHDTFfillPattern_);
                algorithm.registerRefine(rhoId, rhoId, rhoId, m.mhdFieldRefineOp_,
                                         m.nonOverwriteMHDFieldFillPattern_);
                algorithm.registerRefine(rhoVId, rhoVId, rhoVId, m.mhdVecFieldRefineOp_,
                                         m.nonOverwriteInteriorMHDTFfillPattern_);
                algorithm.registerRefine(Etot1Id, Etot1Id, Etot1Id, m.Etot1RefineOp_,
                                         m.nonOverwriteMHDFieldFillPattern_);
            }

            SAMRAI::xfer::RefinePatchStrategy* strategy() override
            {
                if (!strategy_)
                    strategy_ = messenger_.makeShadowStrategy_();
                return strategy_.get();
            }

            void beginFill(int const destinationLevel, double const time) override
            {
                auto& m = messenger_;
                if (!m.hierarchy_)
                    throw std::runtime_error("MHD-hybrid messenger: no hierarchy registered");
                auto const& level = *m.hierarchy_->getPatchLevel(m.firstLevel_);
                auto const clip   = physicalDomainClipFor<dimension>(*m.hierarchy_, level);
                m.spawn_->setRecursionFrameTarget(
                    m.mhdStateIndex_, time, m.firstLevel_, destinationLevel, clip,
                    periodicCellsFor<dimension>(*m.hierarchy_, level));
            }

            void endFill() override { messenger_.spawn_->clearTarget(); }

        private:
            MHDHybridMessengerStrategy& messenger_;
            std::shared_ptr<SAMRAI::xfer::RefinePatchStrategy> strategy_;
        };


        // the moments of the level from its domain particles and its old level ghost particles,
        // as the level initialization deposits them (HybridLevelInitializer)
        void depositMoments_(HybridModel& model, level_t& level, double const time)
        {
            auto& ions = model.state.ions;
            for (auto& patch : hybRM_->enumerate(level, ions))
            {
                auto const layout = layoutFromPatch<GridLayoutT>(*patch);
                core::resetMoments(ions);
                core::depositParticles(ions, layout, interpolate_, core::DomainDeposit{});
            }
            depositLevelGhostParticlesOld(ions, level);
            fillFluxBorders(ions, level, time);
            fillDensityBorders(ions, level, time);
            for ([[maybe_unused]] auto& patch : hybRM_->enumerate(level, ions))
                ions.computeDensitiesAndFluxes();
        }

        // the nodes of a moment the synchronization of a finer hybrid level writes: none, or
        // those of the patch (the coarsening, HybridHybridMessengerStrategy::synchronize) and its
        // patch ghost nodes (postSynchronize refills them)
        enum class FinerWrites { none, allNodes };

        // fn(field, FinerWrites) for each moment the deposit computes, populations first
        template<typename Fn>
        static void forEachMoment_(IonsT& ions, Fn&& fn)
        {
            for (auto& pop : ions)
            {
                fn(pop.particleDensity(), FinerWrites::none);
                fn(pop.chargeDensity(), FinerWrites::none);
                for (std::size_t c = 0; c < pop.flux().size(); ++c)
                    fn(pop.flux()[c], FinerWrites::none);
            }
            fn(ions.massDensity(), FinerWrites::none);
            for (std::size_t c = 0; c < ions.velocity().size(); ++c)
                fn(ions.velocity()[c], FinerWrites::none);
            fn(ions.chargeDensity(), FinerWrites::allNodes);
            for (std::size_t c = 0; c < ions.chargeFlux().size(); ++c)
                fn(ions.chargeFlux()[c], FinerWrites::allNodes);
        }

        // per patch, the values of each moment of forEachMoment_
        auto saveMoments_(level_t& level, IonsT& ions)
        {
            std::vector<std::vector<std::vector<double>>> saved;
            for (auto& patch : hybRM_->enumerate(level, ions))
            {
                auto& onPatch = saved.emplace_back();
                forEachMoment_(ions, [&](auto const& field, FinerWrites) {
                    onPatch.emplace_back(field.data(), field.data() + field.size());
                });
            }
            return saved;
        }

        // per patch, the nodes the old level ghost particles deposit onto, through the border
        // sums too; the moments are left holding that deposit only
        auto levelGhostReach_(level_t& level, IonsT& ions, double const time)
        {
            for (auto& patch : hybRM_->enumerate(level, ions))
                core::resetMoments(ions);
            depositLevelGhostParticlesOld(ions, level);
            fillDensityBorders(ions, level, time);

            std::vector<std::vector<bool>> reach;
            for (auto& patch : hybRM_->enumerate(level, ions))
            {
                auto& onPatch = reach.emplace_back(ions.chargeDensity().size(), false);
                for (auto const& pop : ions)
                {
                    auto const& n = pop.particleDensity();
                    if (n.size() != onPatch.size())
                        throw std::runtime_error("moments of different sizes");
                    for (std::size_t i = 0; i < n.size(); ++i)
                        onPatch[i] = onPatch[i] or n.data()[i] != 0.;
                }
            }
            return reach;
        }

        static void addReach_(auto& reach, auto const& more)
        {
            for (std::size_t p = 0; p < reach.size(); ++p)
                for (std::size_t i = 0; i < reach[p].size(); ++i)
                    reach[p][i] = reach[p][i] or more[p][i];
        }

        // the node boxes, in the index space of `level`, of the next finer level's boxes and
        // their periodic images; none without a finer level
        std::vector<core::Box<int, dimension>> finerNodeBoxes_(level_t const& level) const
        {
            auto const& hierarchy  = levelHierarchy_(level);
            auto const finerNumber = level.getLevelNumber() + 1;
            std::vector<core::Box<int, dimension>> boxes;
            if (finerNumber >= hierarchy.getNumberOfLevels())
                return boxes;

            auto const& finer = *hierarchy.getPatchLevel(finerNumber);
            auto const ratio  = finer.getRatioToCoarserLevel();
            auto const floorDiv
                = [](int const a, int const r) { return a >= 0 ? a / r : -((-a + r - 1) / r); };
            for (auto const& [box, id] : periodicImagesOfLevelBoxes<dimension>(hierarchy, finer))
            {
                auto& nodes = boxes.emplace_back(box);
                for (std::size_t d = 0; d < dimension; ++d)
                {
                    nodes.lower[d] = floorDiv(box.lower[d], ratio(d));
                    nodes.upper[d] = floorDiv(box.upper[d], ratio(d)) + 1;
                }
            }
            return boxes;
        }

        /*
         * Of the moments deposited again, keeps those of the nodes the level ghost particles
         * reach, except where the synchronization of the finer hybrid level wrote them: these
         * keep, as between two hybrid levels, the moments coarsened from the finer level. Every
         * other value is put back as it was.
         */
        void keepRefreshedMomentsOnly_(level_t& level, IonsT& ions, auto const& before,
                                       auto const& reach)
        {
            auto const finerBoxes = finerNodeBoxes_(level);
            std::size_t p         = 0;
            for (auto& patch : hybRM_->enumerate(level, ions))
            {
                auto const layout = layoutFromPatch<GridLayoutT>(*patch);
                auto const& rho   = ions.chargeDensity();

                std::vector<bool> underFiner(rho.size(), false); // per node, ghosts included
                layout.ghost_amr_lcl_idx(rho, [&](auto const& amr, auto const& lcl) {
                    underFiner[&rho(lcl) - rho.data()] = core::isIn(amr, finerBoxes);
                });

                auto const& reached = reach[p];
                auto const& saved   = before[p];
                ++p;
                std::size_t k = 0;
                forEachMoment_(ions, [&](auto& field, FinerWrites const writes) {
                    auto const& old = saved[k++];
                    for (std::size_t i = 0; i < field.size(); ++i)
                    {
                        bool const finerWrote = writes == FinerWrites::allNodes and underFiner[i];
                        if (!reached[i] or finerWrote)
                            field.data()[i] = old[i];
                    }
                });
            }
        }

        void copyLevelGhostOldToPushable_(level_t& level, IonsT& ions)
        {
            for (auto& patch : hybRM_->enumerate(level, ions))
                for (auto& pop : ions)
                    pop.levelGhostParticles() = pop.levelGhostParticlesOld();
        }


        double timeInterpCoef_(double const afterPushTime) const
        {
            return (afterPushTime - beforePushCoarseTime_)
                   / (afterPushCoarseTime_ - beforePushCoarseTime_);
        }


        /** NaN on every ghost node of the field, so that the refinement, which writes only NaN
         * nodes, fills those the copy from the same level did not (see
         * HybridHybridMessengerStrategy::setNaNsOnFieldGhosts).
         */
        template<typename Layout>
        static void setNaNsOnFieldGhosts_(auto& field)
        {
            auto const nGhosts = Layout::nDNbrGhosts(core::QtyCentering::primal)[0];
            field[core::NdArrayMask{0, nGhosts - 1}]
                = std::numeric_limits<typename std::decay_t<decltype(field)>::type>::quiet_NaN();
        }

        static void setNaNsOnVecfieldGhosts_(auto& rm, VecFieldT& vf, level_t const& level)
        {
            for ([[maybe_unused]] auto& patch : rm.enumerate(level, vf))
                for (auto& field : vf)
                    setNaNsOnFieldGhosts_<GridLayoutT>(field);
        }



        // ------------------------------------------------------------------------------------
        //  back to the MHD level: fluxes, E, state of the covered cells
        // ------------------------------------------------------------------------------------

        HybridModel& hybridModel_or_throw_() const
        {
            if (!hybridModel_)
                throw std::runtime_error("MHD-hybrid messenger: no hybrid model seen yet");
            return *hybridModel_;
        }

        // the level was made or regridded at `time`: its old level ghost particles are those of
        // that time and it has not stepped yet
        void levelAt_(HybridModel& model, double const time)
        {
            hybridModel_          = &model;
            beforePushCoarseTime_ = time;
            afterPushCoarseTime_  = time;
            levelGhostsSwapped_   = true;
            startOfCoarseStep_    = true;
            clearCrossings_();
        }


        // the MHD solver's flux sums and E sum, which the reflux between two MHD levels
        // coarsens, are allocated on this level too and receive the fluxes and the E sum of the
        // hybrid level (MHDMessenger::makeRefluxSchedule). The deposited moments are summed over
        // the patch borders as the population moments are.
        void registerReturnComms_(MHDMessengerInfo const& mhdInfo,
                                  HybridMessengerInfo const& hybridInfo)
        {
            if (mhdInfo.fluxSum.rho_fx.empty() or mhdInfo.fluxSumElectric.empty())
                throw std::runtime_error("MHD-hybrid messenger: the MHD solver gave no flux sums");
            if (hybridInfo.refluxElectric.empty() or hybridInfo.fluxSumElectric.empty())
                throw std::runtime_error("MHD-hybrid messenger: the hybrid solver gave no E sum");

            fluxSum_.emplace(fluxViews_(mhdInfo.fluxSum));
            fluxSumE_.emplace(mhdInfo.fluxSumElectric, core::MHDQuantity::Vector::E);
            faradayE_.emplace(hybridInfo.refluxElectric, core::HybridQuantity::Vector::E);
            faradaySum_.emplace(hybridInfo.fluxSumElectric, core::HybridQuantity::Vector::E);
            if (te_ > 0)
            {
                if (hybridInfo.refluxPressureTerm.empty() or hybridInfo.fluxSumPressureTerm.empty())
                    throw std::runtime_error(
                        "MHD-hybrid messenger: the hybrid solver gave no electron pressure term");
                pressureTermE_.emplace(hybridInfo.refluxPressureTerm,
                                       core::HybridQuantity::Vector::E);
                pressureTermSum_.emplace(hybridInfo.fluxSumPressureTerm,
                                         core::HybridQuantity::Vector::E);
            }

            depositBorderSums_.clear();
            depositVecBorderSums_.clear();
            for (auto const* field : {&depRho_, &depNe_})
                depositBorderSums_.emplace_back(hybRM_).addStaticRefiner(
                    field->name(), nullptr, field->name(),
                    std::make_shared<FieldGhostInterpOverlapFillPattern<GridLayoutT>>());
            for (auto const* vecfield :
                 {&depMassFlux_, &depChargeFlux_, &depMomentumX_, &depMomentumY_})
                depositVecBorderSums_.emplace_back(hybRM_).addStaticRefiner(
                    vecfield->name(), nullptr, vecfield->name(),
                    std::make_shared<
                        TensorFieldGhostInterpOverlapFillPattern<GridLayoutT, /*rank_=*/1>>());

            // the moments of the particles of cells that leave the level (giveParticlesToMHD_)
            cellBorderSums_.clear();
            cellVecBorderSums_.clear();
            for (auto const* field : {&cellRho_, &cellNe_})
                cellBorderSums_.emplace_back(mhdRM_).addStaticRefiner(
                    field->name(), nullptr, field->name(),
                    std::make_shared<FieldGhostInterpOverlapFillPattern<MHDLayout>>());
            for (auto const* vecfield : {&cellMassFlux_, &cellMomentumX_, &cellMomentumY_})
                cellVecBorderSums_.emplace_back(mhdRM_).addStaticRefiner(
                    vecfield->name(), nullptr, vecfield->name(),
                    std::make_shared<
                        TensorFieldGhostInterpOverlapFillPattern<MHDLayout, /*rank_=*/1>>());

            // the fluxes of the particles crossing the border on the face of a neighbour patch
            crossingBorderSums_.clear();
            crossingVecBorderSums_.clear();
            core::for_N<dimension>([&](auto const direction) {
                auto const flux = fluxOf_<direction>(pointFlux_);
                for (auto const* field : {&flux.rho, &flux.Etot})
                    crossingBorderSums_.emplace_back(mhdRM_).addStaticRefiner(
                        field->name(), nullptr, field->name(),
                        std::make_shared<FieldGhostInterpOverlapFillPattern<MHDLayout>>());
                crossingVecBorderSums_.emplace_back(mhdRM_).addStaticRefiner(
                    flux.rhoV.name(), nullptr, flux.rhoV.name(),
                    std::make_shared<
                        TensorFieldGhostInterpOverlapFillPattern<MHDLayout, /*rank_=*/1>>());
            });

            // as HybridHybridMessengerStrategy, after a finer hybrid level synchronized
            chargeDensityPatchGhostsRefiners_.addStaticRefiner(hybridInfo.modelIonDensity, nullptr,
                                                               hybridInfo.modelIonDensity,
                                                               nonOverwriteFieldFillPattern_);
            chargeFluxPatchGhostsRefiners_.addStaticRefiner(hybridInfo.modelIonChargeFlux, nullptr,
                                                            hybridInfo.modelIonChargeFlux,
                                                            nonOverwriteInteriorTFfillPattern_);

            // the cell averages of the moments, coarsened as cell averages
            for (auto const* field : {&cellRho_, &cellNe_})
            {
                auto const id = *mhdRM_->getID(field->name());
                syncAlgo_.registerCoarsen(id, id, cellCoarsenOp_);
            }
            for (auto const* vecfield : {&cellMassFlux_, &cellMomentumX_, &cellMomentumY_})
            {
                auto const id = *mhdRM_->getID(vecfield->name());
                syncAlgo_.registerCoarsen(id, id, cellVecCoarsenOp_);
            }
        }


        // te (ln(rho) + 1), the electron energy a unit of mass carries when the MHD energy carries
        // the electrons apart, on the faces normal to each direction: that of the border of the
        // level, zero on the others. No field for te = 0
        struct BorderEnthalpy
        {
            BorderEnthalpy(std::string const& prefix, double const te)
            {
                using S = core::MHDQuantity::Scalar;
                if (te > 0)
                    for (std::size_t d = 0; d < dimension; ++d)
                        faces.emplace_back(
                            prefix + "_" + "xyz" [d],
                            std::array { S::ScalarFlux_x, S::ScalarFlux_y, S::ScalarFlux_z }[d]);
            }

            NO_DISCARD auto& getRunTimeResourcesViewList() { return faces; }
            NO_DISCARD auto const& getRunTimeResourcesViewList() const { return faces; }

            void zero()
            {
                for (auto& field : faces)
                    field.zero();
            }
            void copy(BorderEnthalpy const& other)
            {
                for (std::size_t d = 0; d < faces.size(); ++d)
                    faces[d].copyData(other.faces[d]);
            }
            void add(BorderEnthalpy const& other, double const weight)
            {
                for (std::size_t d = 0; d < faces.size(); ++d)
                    core::operate<core::PlusEqualsProduct>(faces[d], other.faces[d], weight);
            }

            std::vector<MHDField> faces;
        };


        static MHDFluxes fluxViews_(core::AllFluxesNames const& n)
        {
            using S = core::MHDQuantity::Scalar;
            using V = core::MHDQuantity::Vector;
            return MHDFluxes{{n.rho_fx, S::ScalarFlux_x},  {n.rhoV_fx, V::VecFlux_x},
                             {n.Etot_fx, S::ScalarFlux_x}, {n.rho_fy, S::ScalarFlux_y},
                             {n.rhoV_fy, V::VecFlux_y},    {n.Etot_fy, S::ScalarFlux_y},
                             {n.rho_fz, S::ScalarFlux_z},  {n.rhoV_fz, V::VecFlux_z},
                             {n.Etot_fz, S::ScalarFlux_z}};
        }

        static MHDFluxes fluxViews_(std::string const& prefix)
        {
            core::AllFluxesNames n;
            for (auto [name, flux] : {std::pair{&n.rho_fx, "rho_fx"},
                                      {&n.rhoV_fx, "rhoV_fx"},
                                      {&n.Etot_fx, "Etot_fx"},
                                      {&n.rho_fy, "rho_fy"},
                                      {&n.rhoV_fy, "rhoV_fy"},
                                      {&n.Etot_fy, "Etot_fy"},
                                      {&n.rho_fz, "rho_fz"},
                                      {&n.rhoV_fz, "rhoV_fz"},
                                      {&n.Etot_fz, "Etot_fz"}})
                *name = prefix + "_" + flux;
            return fluxViews_(n);
        }


        // the mass, momentum and energy fluxes of direction d
        template<std::size_t d>
        static auto fluxOf_(MHDFluxes& fluxes)
        {
            struct
            {
                MHDField& rho;
                MHDVecField& rhoV;
                MHDField& Etot;
            } of{d == 0   ? fluxes.rho_fx
                 : d == 1 ? fluxes.rho_fy
                          : fluxes.rho_fz,
                 d == 0   ? fluxes.rhoV_fx
                 : d == 1 ? fluxes.rhoV_fy
                          : fluxes.rhoV_fz,
                 d == 0   ? fluxes.Etot_fx
                 : d == 1 ? fluxes.Etot_fy
                          : fluxes.Etot_fz};
            return of;
        }

        template<std::size_t d>
        static constexpr auto faceQuantity_()
        {
            using S = core::MHDQuantity::Scalar;
            return d == 0 ? S::ScalarFlux_x : d == 1 ? S::ScalarFlux_y : S::ScalarFlux_z;
        }

        // the hybrid field of quantity Q, linearly interpolated at the face of normal d whose
        // index, local to the hybrid layout, is i
        template<auto Q, std::size_t d>
        static double toFace_(auto const& field, core::MeshIndex<dimension> const& i)
        {
            return core::project<GridLayoutT::centering(Q),
                                 MHDLayout::centering(faceQuantity_<d>())>(field, i);
        }

        template<auto Qx, auto Qy, auto Qz, std::size_t d>
        static std::array<double, 3> toFace3_(auto const& vecfield,
                                              core::MeshIndex<dimension> const& i)
        {
            return {toFace_<Qx, d>(vecfield(core::Component::X), i),
                    toFace_<Qy, d>(vecfield(core::Component::Y), i),
                    toFace_<Qz, d>(vecfield(core::Component::Z), i)};
        }

        // the mean of the hybrid field of quantity Q (a moment, on the nodes) over the corners
        // of the cell whose index, local to the hybrid layout, is i
        template<auto Q>
        static double toCell_(auto const& field, core::MeshIndex<dimension> const& i)
        {
            return core::project<GridLayoutT::centering(Q),
                                 MHDLayout::centering(core::MHDQuantity::Scalar::rho)>(field, i);
        }


        // the six components of the momentum flux deposit, as core::MomentumTensorInterpolator
        // reads them: xx, xy, xz in depMomentumX_, yy, yz, zz in depMomentumY_
        struct MomentumRows
        {
            VecFieldT& x;
            VecFieldT& y;

            auto operator()()
            {
                return std::forward_as_tuple(x(core::Component::X), x(core::Component::Y),
                                             x(core::Component::Z), y(core::Component::X),
                                             y(core::Component::Y), y(core::Component::Z));
            }
        };

        // the weights of the old and new level ghost particles at `time`, as the moments of the
        // level ghost nodes (fillIonPopMomentGhosts): once lastStep made the new ones old, or
        // before the first step, the old ones are those of the time of the level
        std::array<double, 2> levelGhostWeights_(double const time) const
        {
            if (levelGhostsSwapped_)
                return {1., 0.};
            auto const alpha = timeInterpCoef_(time);
            return {1. - alpha, alpha};
        }

        static auto ownedBy_(auto& particles, auto const& ownership)
        {
            return particles | std::views::filter([&ownership](auto const& particle) {
                       return ownership.owns(particle.iCell);
                   });
        }

        /**
         * @brief Deposits, from the particles of `level` at `time`, the sums over the
         * populations of m_s n_s, m_s F_s, q_s n_s, q_s F_s and m_s sum_p w v v (see
         * core::HybridFluidPoint): the domain particles of each patch, the level ghost particles
         * it owns weighted in time, then the sums over the patch borders, as the population
         * moments of the hybrid solver are. J, for the electron velocity, is the curl of B1.
         */
        void depositFluidMoments_(HybridModel& model, level_t& level, double const time)
        {
            auto& ions                        = model.state.ions;
            auto& B                           = model.state.electromag.B;
            auto const [oldWeight, newWeight] = levelGhostWeights_(time);

            for (auto& patch :
                 hybRM_->enumerate(level, ions, B, depRho_, depNe_, depMassFlux_, depChargeFlux_,
                                   depMomentumX_, depMomentumY_, depJ_))
            {
                depRho_.zero();
                depNe_.zero();
                for (auto* vecfield :
                     {&depMassFlux_, &depChargeFlux_, &depMomentumX_, &depMomentumY_})
                    vecfield->zero();

                auto const layout = layoutFromPatch<GridLayoutT>(*patch);
                auto const& owned = levelGhostOwnership_.at(patch->getGlobalId());
                MomentumRows momentum{depMomentumX_, depMomentumY_};
                for (auto& pop : ions)
                {
                    auto const deposit = [&](auto&& particles, double const weight) {
                        if (weight == 0.)
                            return;
                        interpolate_(particles, depRho_, depMassFlux_, layout, pop.mass() * weight);
                        interpolate_(particles, depNe_, depChargeFlux_, layout,
                                     pop.charge() * weight);
                        momentumInterpolate_(particles, momentum, layout, pop.mass() * weight);
                    };
                    deposit(pop.domainParticles(), 1.);
                    deposit(ownedBy_(pop.levelGhostParticlesOld(), owned), oldWeight);
                    deposit(ownedBy_(pop.levelGhostParticlesNew(), owned), newWeight);
                }
                core::Ampere<GridLayoutT>{layout}(B, depJ_);
            }

            for (auto& sum : depositBorderSums_)
                sum.fill(level.getLevelNumber(), time);
            for (auto& sum : depositVecBorderSums_)
                sum.fill(level.getLevelNumber(), time);
        }


        /**
         * @brief fn(patch, direction, face, mhdLocal, point) at each face of each patch of `level`,
         * from the deposited moments (depositFluidMoments_), B1 and the external field of the
         * hybrid level: `direction` an integral
         * constant, `face` the AMR index of the face, mhdLocal its index local to the MHD layout,
         * point the core::HybridFluidPoint there, every quantity linearly interpolated from its
         * own staggering. The flux views of pointFlux_ are set on the patch.
         */
        template<typename Fn>
        void forEachFacePoint_(HybridModel& model, level_t& level, Fn&& fn)
        {
            using HQ = core::HybridQuantity::Scalar;
            auto& B1            = model.state.electromag.B;
            auto& externalField = model.externalFieldManager.state();

            for (auto& patch :
                 hybRM_->enumerate(level, B1, externalField, depRho_, depNe_, depMassFlux_,
                                   depChargeFlux_, depMomentumX_, depMomentumY_, depJ_))
            {
                auto const onPatch   = mhdRM_->setOnPatch(*patch, pointFlux_, pointEnthalpy_);
                auto const mhdLayout = layoutFromPatch<MHDLayout>(*patch);
                auto const hybLayout = layoutFromPatch<GridLayoutT>(*patch);

                core::for_N<dimension>([&](auto const direction) {
                    constexpr std::size_t d = direction;
                    auto const& faces       = fluxOf_<d>(pointFlux_).rho;
                    mhdLayout.domain_amr_lcl_idx(faces, [&](auto const& amr, auto const& local) {
                        auto const i = hybLayout.AMRToLocal(amr).template as<std::size_t>();
                        core::HybridFluidPoint p;
                        p.rho          = toFace_<HQ::rho, d>(depRho_, i);
                        p.ne           = toFace_<HQ::rho, d>(depNe_, i);
                        p.massFlux     = toFace3_<HQ::Vx, HQ::Vy, HQ::Vz, d>(depMassFlux_, i);
                        p.chargeFlux   = toFace3_<HQ::Vx, HQ::Vy, HQ::Vz, d>(depChargeFlux_, i);
                        auto const Mx  = toFace3_<HQ::Vx, HQ::Vy, HQ::Vz, d>(depMomentumX_, i);
                        auto const My  = toFace3_<HQ::Vx, HQ::Vy, HQ::Vz, d>(depMomentumY_, i);
                        p.momentumFlux = {Mx[0], Mx[1], Mx[2], My[0], My[1], My[2]};
                        setFieldsOf_<d>(p, B1, externalField, i);
                        fn(*patch, direction, amr, local, p);
                    });
                });
            }
        }


        // pointFlux_ := the mass, momentum and energy fluxes of the hybrid level at `time`,
        // without the Poynting flux, at every face
        void evaluatePointFluxes_(HybridModel& model, level_t& level, double const time)
        {
            for ([[maybe_unused]] auto& patch :
                 mhdRM_->enumerate(level, pointFlux_, pointEnthalpy_))
            {
                pointFlux_.zero();
                pointEnthalpy_.zero();
            }

            if (fluxInjection_)
            {
                for (auto& patch : mhdRM_->enumerate(level, pointFlux_))
                {
                    auto const layout = layoutFromPatch<MHDLayout>(*patch);
                    core::for_N<dimension>([&](auto const direction) {
                        constexpr std::size_t d = direction;
                        auto f                  = fluxOf_<d>(pointFlux_);
                        layout.domain_amr_lcl_idx(f.rho, [&](auto const& amr, auto const& local) {
                            auto const v = fluxInjection_(d, amr, time);
                            f.rho(local) = v[0];
                            for (std::size_t c = 0; c < 3; ++c)
                                f.rhoV(components_[c])(local) = v[1 + c];
                            f.Etot(local) = v[4];
                        });
                    });
                }
                return;
            }

            if (borderFluxesOnly_())
            {
                evaluateBorderFluxes_(model, level);
                return;
            }

            depositFluidMoments_(model, level, time);
            forEachFacePoint_(model, level,
                              [&](auto const& patch, auto const direction, auto const& amr,
                                  auto const& local, auto const& point) {
                                  constexpr std::size_t d = direction;
                                  auto terms = core::fluidFluxFromMoments<d>(point, gamma_, te_);
                                  if (boundaryFlux_ != BoundaryFlux::moments
                                      and onLevelBorder_<d>(patch.getGlobalId(), amr))
                                  {
                                      dropCrossingTerms_(terms);
                                      if (te_ > 0)
                                          pointEnthalpy_.faces[d](local)
                                              = core::isothermalElectronEnthalpy(te_, point.rho);
                                  }
                                  auto const momentum = terms.momentum();
                                  auto f              = fluxOf_<d>(pointFlux_);
                                  f.rho(local)        = terms.mass;
                                  for (std::size_t c = 0; c < 3; ++c)
                                      f.rhoV(components_[c])(local) = momentum[c];
                                  f.Etot(local) = terms.energy();
                              });
        }


        // the crossings give the ion part of the fluxes of the border: what is left takes only
        // the densities, the charge flux and the fields
        bool borderFluxesOnly_() const
        {
            return boundaryFlux_ == BoundaryFlux::crossings and !fluxInjection_;
        }

        /**
         * @brief pointFlux_ := the fluxes at the border faces of the level, less the terms of the
         * crossings and the Poynting flux. The faces inside the level stay at zero: they are
         * between MHD cells that take the state of the hybrid level (synchronize) whatever their
         * redone step gave. The densities and charge flux are those of the populations, complete
         * at the end of a substep, and not deposited again.
         */
        void evaluateBorderFluxes_(HybridModel& model, level_t& level)
        {
            using HQ            = core::HybridQuantity::Scalar;
            auto& ions          = model.state.ions;
            auto& B1            = model.state.electromag.B;
            auto& externalField = model.externalFieldManager.state();

            for (auto& patch : hybRM_->enumerate(level, ions, B1, externalField, depJ_))
            {
                auto const onPatch   = mhdRM_->setOnPatch(*patch, pointFlux_, pointEnthalpy_);
                auto const mhdLayout = layoutFromPatch<MHDLayout>(*patch);
                auto const hybLayout = layoutFromPatch<GridLayoutT>(*patch);
                if (te_ == 0)
                    core::Ampere<GridLayoutT>{hybLayout}(B1, depJ_);

                forEachBorderFace_(
                    patch->getGlobalId(), [&](auto const direction, auto const& amr) {
                        constexpr std::size_t d = direction;
                        auto const i     = hybLayout.AMRToLocal(amr).template as<std::size_t>();
                        auto const local = mhdLayout.AMRToLocal(amr);

                        core::HybridFluidPoint p;
                        for (auto const& pop : ions)
                        {
                            auto const n = toFace_<HQ::rho, d>(pop.particleDensity(), i);
                            p.rho += pop.mass() * n;
                            p.ne += pop.charge() * n;
                            if (te_ > 0)
                                continue;
                            auto const F = toFace3_<HQ::Vx, HQ::Vy, HQ::Vz, d>(pop.flux(), i);
                            for (std::size_t c = 0; c < 3; ++c)
                                p.chargeFlux[c] += pop.charge() * F[c];
                        }
                        setFieldsOf_<d>(p, B1, externalField, i);

                        auto terms = core::fluidFluxFromMoments<d>(p, gamma_, te_);
                        dropCrossingTerms_(terms);
                        if (te_ > 0)
                            pointEnthalpy_.faces[d](local)
                                = core::isothermalElectronEnthalpy(te_, p.rho);
                        auto const momentum = terms.momentum();
                        auto f              = fluxOf_<d>(pointFlux_);
                        for (std::size_t c = 0; c < 3; ++c)
                            f.rhoV(components_[c])(local) = momentum[c];
                        f.Etot(local) = terms.energy();
                    });
            }
        }

        // fn(direction, face) at each face of the patch on the border of the level
        template<typename Fn>
        void forEachBorderFace_(SAMRAI::hier::GlobalId const& id, Fn&& fn) const
        {
            auto const& faces = borderFaces_.at(id);
            core::for_N<dimension>([&](auto const direction) {
                for (auto const& face : faces[direction])
                    fn(direction, face);
            });
        }

        // B1, B0, J, Pe and nHall of the point p of density p.ne, at the face of index i
        template<std::size_t d>
        void setFieldsOf_(core::HybridFluidPoint& p, auto const& B1, auto const& externalField,
                          core::MeshIndex<dimension> const& i) const
        {
            using HQ = core::HybridQuantity::Scalar;
            p.B1     = toFace3_<HQ::Bx, HQ::By, HQ::Bz, d>(B1, i);
            if (externalField.isEnabled())
                p.B0 = toFace3_<HQ::Bx, HQ::By, HQ::Bz, d>(externalField.B0(), i);
            p.J          = toFace3_<HQ::Jx, HQ::Jy, HQ::Jz, d>(depJ_, i);
            p.Pe         = electrons_.pressureAt(p.ne);
            auto const b = p.B();
            p.nHall      = electrons_.hallDensity()(p.ne,
                                               std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]));
        }


        void clearCrossings_()
        {
            for (auto& [_, crossings] : crossings_)
                crossings.clear();
        }


        // the face of normal d and AMR index `face`, of the domain of the patch `id`, is on the
        // border of the level: one of its two cells is in the level, the other is not
        template<std::size_t d>
        bool onLevelBorder_(SAMRAI::hier::GlobalId const& id, auto const& face) const
        {
            auto const& inLevel = inLevelBoxes_.at(id);
            core::Point<int, dimension> above, below;
            for (std::size_t i = 0; i < dimension; ++i)
                above[i] = below[i] = face[i];
            below[d] -= 1;
            return core::isIn(above, inLevel) != core::isIn(below, inLevel);
        }


        // the faces of the domain of the patch on the border of the level, per normal direction
        auto borderFacesOf_(patch_t const& patch) const
        {
            BorderFaces faces;
            auto const box = phare_box_from<dimension>(patch.getBox());
            core::for_N<dimension>([&](auto const direction) {
                constexpr std::size_t d = direction;
                auto facesOfPatch       = box;
                facesOfPatch.upper[d] += 1;
                core::for_each_point(facesOfPatch, [&](auto const& face) {
                    if (onLevelBorder_<d>(patch.getGlobalId(), face))
                        faces[d].push_back(core::Point<int, dimension>{face});
                });
            });
            return faces;
        }


        // the terms of the fluxes the crossings give (addCrossingFluxes_) set to zero
        void dropCrossingTerms_(core::FluidFluxTerms& terms) const
        {
            terms.mass = 0;
            // the electron energy follows the mass, or their difference would heat the ions
            if (te_ > 0)
                terms.energyElectronEnthalpy = 0;
            if (boundaryFlux_ != BoundaryFlux::crossings)
                return;
            terms.momentumBulk        = {};
            terms.momentumIonPressure = {};
            terms.energyKinetic       = 0;
            terms.energyIonEnthalpy   = 0;
        }


        /**
         * @brief Adds to the flux sums, on the border faces of the level, the fluxes of the
         * particles that crossed them during the MHD step, those a patch counted on the face of
         * a neighbour included (addNeighbourCrossings_): a crossing of m w (w the weight, the
         * density per particle) through a face of normal d moves m w dV, dV the cell volume,
         * through dV / dl_d of face area over the duration dt of the step: m w dl_d / dt for the
         * mass, times v for the momentum, times v^2 / 2 for the energy (crossings only). The
         * kinetic energy of the ions crossing is their bulk kinetic energy, enthalpy and heat
         * flux at once: (m/2) |v|^2 v_d = rho u^2/2 u_d + (P.u)_d + tr(P)/2 u_d + q_d with
         * v = u + c, and tr(P)/2 = Pi/(gamma - 1) at gamma = 5/3, the MHD ion internal energy.
         * Where the MHD energy carries the electrons apart (te_ > 0), a crossing mass also carries
         * their energy te (ln(rho) + 1) per unit mass, the time average of the face.
         */
        void addCrossingFluxes_(level_t& level)
        {
            double const dt = afterPushCoarseTime_ - beforePushCoarseTime_;
            // pointFlux_ is free until the next evaluation of the fluxes
            auto& sum = *fluxSum_;
            for (auto& patch : mhdRM_->enumerate(level, sum, pointFlux_))
            {
                pointFlux_.zero();
                auto const it = crossings_.find(patch->getGlobalId());
                if (it == crossings_.end())
                    continue;
                auto const layout = layoutFromPatch<MHDLayout>(*patch);
                auto const dl     = layout.meshSize();
                auto const domain   = layout.AMRBox();
                auto const& inLevel = inLevelBoxes_.at(patch->getGlobalId());
                for (auto const& crossing : it->second.crossings)
                    core::for_N<dimension>([&](auto const direction) {
                        constexpr std::size_t d = direction;
                        if (crossing.direction != d)
                            return;
                        // the cell of the level beside the face: of this patch alone, or not
                        // (patches may overlap)
                        auto inside = crossing.face;
                        if (!core::isIn(inside, inLevel))
                            inside[d] -= 1;
                        bool const ofThisPatchOnly
                            = core::isIn(inside, domain)
                              and std::ranges::count_if(inLevel, [&](auto const& box) {
                                      return core::isIn(inside, box);
                                  }) == 1;
                        auto f           = fluxOf_<d>(ofThisPatchOnly ? sum : pointFlux_);
                        auto const local = layout.AMRToLocal(crossing.face);
                        double const m   = crossing.mass * dl[d] / dt;
                        f.rho(local) += m;
                        if (boundaryFlux_ != BoundaryFlux::crossings)
                            return;
                        auto const& v = crossing.v;
                        for (std::size_t c = 0; c < 3; ++c)
                            f.rhoV(components_[c])(local) += m * v[c];
                        f.Etot(local) += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    });
            }
            addNeighbourCrossings_(level);
            if (te_ > 0)
                addElectronEnergyOfCrossings_(level);
        }


        // pointFlux_ holds on each patch the fluxes of the particles it counted on faces that are
        // not its own only, most in its ghosts, and zero elsewhere: their sum over the patches is
        // added to the flux sums of those with these faces in their domain.
        void addNeighbourCrossings_(level_t& level)
        {
            for (auto& border : crossingBorderSums_)
                border.fill(level.getLevelNumber(), afterPushCoarseTime_);
            for (auto& border : crossingVecBorderSums_)
                border.fill(level.getLevelNumber(), afterPushCoarseTime_);

            for (auto& patch : mhdRM_->enumerate(level, *fluxSum_, pointFlux_))
            {
                auto const layout = layoutFromPatch<MHDLayout>(*patch);
                core::for_N<dimension>([&](auto const direction) {
                    constexpr std::size_t d = direction;
                    auto to                 = fluxOf_<d>(*fluxSum_);
                    auto const from         = fluxOf_<d>(pointFlux_);
                    layout.evalOnBox(to.rho, [&](auto const&... ijk) {
                        to.rho(ijk...) += from.rho(ijk...);
                        for (auto const c : components_)
                            to.rhoV(c)(ijk...) += from.rhoV(c)(ijk...);
                        to.Etot(ijk...) += from.Etot(ijk...);
                    });
                });
            }
        }


        // The mass flux of a border face is that of all the particles that crossed it, whatever the
        // patch that counted them, so this comes after addNeighbourCrossings_. The enthalpy is zero
        // on the other faces: their fluxes hold the electron energy already.
        void addElectronEnergyOfCrossings_(level_t& level)
        {
            for (auto& patch : mhdRM_->enumerate(level, *fluxSum_, enthalpySum_))
            {
                auto const layout = layoutFromPatch<MHDLayout>(*patch);
                core::for_N<dimension>([&](auto const direction) {
                    constexpr std::size_t d = direction;
                    auto flux               = fluxOf_<d>(*fluxSum_);
                    layout.evalOnBox(flux.rho, [&](auto const&... ijk) {
                        flux.Etot(ijk...) += enthalpySum_.faces[d](ijk...) * flux.rho(ijk...);
                    });
                });
            }
        }


        /**
         * @brief Adds to the flux sums the fluxes of the hybrid level at `time`, a substep end,
         * so that at the end of the MHD step they hold the time average of the fluxes over the
         * MHD step: the trapezoid rule over each substep, weighted by its duration over the MHD
         * step's, for the mass, momentum and energy fluxes, and for the Poynting flux the E the
         * substep's Faraday law applied (the hybrid solver's E average) times the mean of B at
         * the substep start and end. The first call of an MHD step, at its start, zeroes the
         * sums.
         */
        void accumulateFluxes_(HybridModel& model, level_t& level, double const time)
        {
            evaluatePointFluxes_(model, level, time);

            if (startOfCoarseStep_)
            {
                for ([[maybe_unused]] auto& patch :
                     mhdRM_->enumerate(level, *fluxSum_, pointFlux_, prevFlux_, enthalpySum_,
                                       pointEnthalpy_, prevEnthalpy_))
                {
                    fluxSum_->zero();
                    core::operate<core::SetEqual>(prevFlux_, pointFlux_);
                    enthalpySum_.zero();
                    prevEnthalpy_.copy(pointEnthalpy_);
                }
                startOfCoarseStep_ = false;
                prevPointTime_     = time;
                return;
            }

            auto const weight
                = (time - prevPointTime_) / (afterPushCoarseTime_ - beforePushCoarseTime_);
            for ([[maybe_unused]] auto& patch :
                 mhdRM_->enumerate(level, *fluxSum_, pointFlux_, prevFlux_, enthalpySum_,
                                   pointEnthalpy_, prevEnthalpy_))
            {
                core::operate<core::PlusEqualsProduct>(*fluxSum_, prevFlux_, 0.5 * weight);
                core::operate<core::PlusEqualsProduct>(*fluxSum_, pointFlux_, 0.5 * weight);
                core::operate<core::SetEqual>(prevFlux_, pointFlux_);
                enthalpySum_.add(prevEnthalpy_, 0.5 * weight);
                enthalpySum_.add(pointEnthalpy_, 0.5 * weight);
                prevEnthalpy_.copy(pointEnthalpy_);
            }
            if (!fluxInjection_)
                addPoyntingFlux_(model, level, weight);
            prevPointTime_ = time;
        }


        // the energy flux sums += weight (E x (B1_start + B1_end) / 2), E the E the hybrid Faraday
        // law of the substep applied, without its electron pressure term when the MHD energy
        // carries the electrons apart (fluidFluxFromMoments). An external field is in E and nowhere
        // else: this is the flux of Etot1
        void addPoyntingFlux_(HybridModel& model, level_t& level, double const weight)
        {
            using HQ  = core::HybridQuantity::Scalar;
            auto& B   = model.state.electromag.B;
            auto& E   = *faradayE_;
            auto& sum = *fluxSum_;
            for (auto& patch : hybRM_->enumerate(level, E, B, substepStartB_))
            {
                auto const onPatch   = mhdRM_->setOnPatch(*patch, sum);
                auto const mhdLayout = layoutFromPatch<MHDLayout>(*patch);
                auto const hybLayout = layoutFromPatch<GridLayoutT>(*patch);
                auto const pressureOnPatch = setPressureTermOnPatch_(*patch, pressureTermE_);
                core::for_N<dimension>([&](auto const direction) {
                    constexpr std::size_t d = direction;
                    auto& Etot              = fluxOf_<d>(sum).Etot;
                    auto const addAt        = [&](auto const& amr, auto const& local) {
                        auto const i  = hybLayout.AMRToLocal(amr).template as<std::size_t>();
                        auto e        = toFace3_<HQ::Ex, HQ::Ey, HQ::Ez, d>(E, i);
                        if (pressureTermE_)
                        {
                            auto const ePe
                                = toFace3_<HQ::Ex, HQ::Ey, HQ::Ez, d>(*pressureTermE_, i);
                            for (std::size_t c = 0; c < 3; ++c)
                                e[c] -= ePe[c];
                        }
                        auto const start = toFace3_<HQ::Bx, HQ::By, HQ::Bz, d>(substepStartB_, i);
                        auto const end   = toFace3_<HQ::Bx, HQ::By, HQ::Bz, d>(B, i);
                        std::array<double, 3> const b{0.5 * (start[0] + end[0]),
                                                      0.5 * (start[1] + end[1]),
                                                      0.5 * (start[2] + end[2])};
                        Etot(local) += weight * core::poyntingFlux<d>(e, b);
                    };
                    if (borderFluxesOnly_())
                        for (auto const& face : borderFaces_.at(patch->getGlobalId())[d])
                            addAt(face, mhdLayout.AMRToLocal(face));
                    else
                        mhdLayout.domain_amr_lcl_idx(Etot, addAt);
                });
            }
        }


        using OptionalVecField = std::optional<VecFieldT>;
        // the guard of `term` on the patch, if there is a term
        auto setPressureTermOnPatch_(patch_t& patch, OptionalVecField& term) const
        {
            using Guard = decltype(hybRM_->setOnPatch(patch, *term));
            std::unique_ptr<Guard> guard;
            if (term)
                guard.reset(new Guard(hybRM_->setOnPatch(patch, *term)));
            return guard;
        }


        // the E sum of the hybrid solver, copied into the MHD solver's E sum allocated on this
        // level, which the reflux coarsens (same staggering). When the MHD energy carries the
        // electrons apart, without the electron pressure term, on the edges of the level: the E of
        // the MHD level has none. It is a gradient, so the B under the level does not depend on it,
        // but on the border the other edges of the MHD cell outside would lack it
        void copyFaradaySumToMHD_(level_t& level)
        {
            using HQ = core::HybridQuantity::Scalar;
            using MQ = core::MHDQuantity::Scalar;
            static_assert(GridLayoutT::centering(HQ::Ex) == MHDLayout::centering(MQ::Ex)
                          and GridLayoutT::centering(HQ::Ey) == MHDLayout::centering(MQ::Ey)
                          and GridLayoutT::centering(HQ::Ez) == MHDLayout::centering(MQ::Ez));

            for (auto& patch : hybRM_->enumerate(level, *faradaySum_))
            {
                auto const onPatch   = mhdRM_->setOnPatch(*patch, *fluxSumE_);
                auto const pressureOnPatch = setPressureTermOnPatch_(*patch, pressureTermSum_);
                auto const hybLayout = layoutFromPatch<GridLayoutT>(*patch);
                auto const mhdLayout = layoutFromPatch<MHDLayout>(*patch);
                for (auto const component : components_)
                {
                    auto const& src = (*faradaySum_)(component);
                    auto& dst       = (*fluxSumE_)(component);
                    hybLayout.ghost_amr_lcl_idx(src, [&](auto const& amr, auto const& local) {
                        dst(mhdLayout.AMRToLocal(amr)) = src(local);
                    });
                    if (pressureTermSum_)
                    {
                        auto const& term = (*pressureTermSum_)(component);
                        hybLayout.domain_amr_lcl_idx(src, [&](auto const& amr, auto const& local) {
                            dst(mhdLayout.AMRToLocal(amr)) -= term(local);
                        });
                    }
                }
            }
        }


        void allocateCellMoments_(SAMRAI::hier::Patch& patch, double const time) const
        {
            for (auto* field : {&cellRho_, &cellNe_})
                mhdRM_->allocate(*field, patch, time);
            for (auto* vecfield : {&cellMassFlux_, &cellMomentumX_, &cellMomentumY_})
                mhdRM_->allocate(*vecfield, patch, time);
        }


        /**
         * @brief The cells of mhdLevel under `level` take the state of the hybrid level at
         * `time`. The deposited moments (depositFluidMoments_) are averaged over each cell of
         * the hybrid level (the mean of its corner nodes) then over the hybrid cells of each MHD
         * cell, which gives, in the covered MHD cells, rho, rhoV = sum_s m_s F_s, the momentum
         * flux tensor M and the electron density ne. Then, as the MHD model defines Etot1 from
         * primitive quantities (core::eosPToEtot1, B1 the mean of the face values of the MHD
         * level, B1 under the hybrid level being the coarsened hybrid one after the reflux),
         * Etot1 = rhoV^2 / (2 rho) + (Pi + Pe(ne)) / (gamma - 1) + B1^2 / 2, with
         * Pi = tr(M - rhoV rhoV / rho) / 3 the ion pressure; or, when the MHD energy carries the
         * electrons apart, Pi / (gamma - 1) + te rho ln(rho) for the internal energy.
         */
        void coarsenStateOntoMHD_(HybridModel& model, level_t& level, level_t& mhdLevel,
                                  double const time)
        {
            using HQ = core::HybridQuantity::Scalar;

            depositFluidMoments_(model, level, time);

            for (auto& patch : hybRM_->enumerate(level, depRho_, depNe_, depMassFlux_,
                                                 depMomentumX_, depMomentumY_))
            {
                auto const onPatch   = mhdRM_->setOnPatch(*patch, cellRho_, cellNe_, cellMassFlux_,
                                                          cellMomentumX_, cellMomentumY_);
                auto const mhdLayout = layoutFromPatch<MHDLayout>(*patch);
                auto const hybLayout = layoutFromPatch<GridLayoutT>(*patch);
                mhdLayout.domain_amr_lcl_idx(cellRho_, [&](auto const& amr, auto const& local) {
                    auto const i    = hybLayout.AMRToLocal(amr).template as<std::size_t>();
                    cellRho_(local) = toCell_<HQ::rho>(depRho_, i);
                    cellNe_(local)  = toCell_<HQ::rho>(depNe_, i);
                    for (auto const c : components_)
                    {
                        cellMassFlux_(c)(local)  = toCell_<HQ::Vx>(depMassFlux_(c), i);
                        cellMomentumX_(c)(local) = toCell_<HQ::Vx>(depMomentumX_(c), i);
                        cellMomentumY_(c)(local) = toCell_<HQ::Vx>(depMomentumY_(c), i);
                    }
                });
            }

            coarsenCellMoments_(*syncSchedule_, mhdLevel, time);
            takeCellMoments_(mhdLevel, [](double const rho) { return !std::isnan(rho); });
        }


        // the cell moments of a hybrid level coarsened onto mhdLevel, NaN in the cells it does not
        // cover
        void coarsenCellMoments_(SAMRAI::xfer::CoarsenSchedule& schedule, level_t& mhdLevel,
                                 double const time)
        {
            for (auto& patch : mhdLevel)
                allocateCellMoments_(*patch, time);
            auto const nan = std::numeric_limits<double>::quiet_NaN();
            for ([[maybe_unused]] auto& patch : mhdRM_->enumerate(
                     mhdLevel, cellRho_, cellNe_, cellMassFlux_, cellMomentumX_, cellMomentumY_))
            {
                for (auto* field : {&cellRho_, &cellNe_})
                    std::fill(field->data(), field->data() + field->size(), nan);
                for (auto* vecfield : {&cellMassFlux_, &cellMomentumX_, &cellMomentumY_})
                    for (auto& field : *vecfield)
                        std::fill(field.data(), field.data() + field.size(), nan);
            }
            schedule.coarsenData();
        }


        // the cells of mhdLevel whose coarsened density satisfies `taken` take the state of the
        // coarsened cell moments, see coarsenStateOntoMHD_; B1 is not changed
        void takeCellMoments_(level_t& mhdLevel, auto&& taken)
        {
            using MQ = core::MHDQuantity::Scalar;

            for (auto& patch :
                 mhdRM_->enumerate(mhdLevel, cellRho_, cellNe_, cellMassFlux_, cellMomentumX_,
                                   cellMomentumY_, rho_, rhoV_, Etot1_, B1_))
            {
                auto const layout = layoutFromPatch<MHDLayout>(*patch);
                layout.domain_amr_lcl_idx(cellRho_, [&](auto const& /*amr*/, auto const& lcl) {
                    if (!taken(cellRho_(lcl)))
                        return;
                    auto const index = lcl.template as<std::size_t>();
                    double const r   = cellRho_(lcl);
                    std::array<double, 3> const G{cellMassFlux_(components_[0])(lcl),
                                                  cellMassFlux_(components_[1])(lcl),
                                                  cellMassFlux_(components_[2])(lcl)};
                    double const traceM = cellMomentumX_(components_[0])(lcl)
                                          + cellMomentumY_(components_[0])(lcl)
                                          + cellMomentumY_(components_[2])(lcl);
                    double const Pi = (traceM - (G[0] * G[0] + G[1] * G[1] + G[2] * G[2]) / r) / 3.;
                    double const Pe = electrons_.pressureAt(cellNe_(lcl));
                    auto const b1x
                        = MHDLayout::template project<MQ::Bx, MQ::rho>(B1_(components_[0]), index);
                    auto const b1y
                        = MHDLayout::template project<MQ::By, MQ::rho>(B1_(components_[1]), index);
                    auto const b1z
                        = MHDLayout::template project<MQ::Bz, MQ::rho>(B1_(components_[2]), index);

                    rho_(lcl) = r;
                    for (std::size_t c = 0; c < 3; ++c)
                        rhoV_(components_[c])(lcl) = G[c];
                    Etot1_(lcl) = core::eosPToEtot1(gamma_, te_, r, G[0] / r, G[1] / r, G[2] / r,
                                                    b1x, b1y, b1z, te_ > 0 ? Pi : Pi + Pe);
                });
            }
        }

        /**
         * @brief The cells of the old hybrid level the new one does not cover give their particles
         * to the MHD level, at a regrid.
         *
         * These MHD cells hold the moments of the last synchronization: averages of the node
         * deposit, in which each particle is spread over the cells around its own, on both sides
         * of the edge of the block of cells that leave. Once its particles are gone the block
         * would keep what came in through its edge and lack what went out. The same spread
         * is therefore made again with nothing going through the edge (core::forEachShareInBlock):
         * the mass, momentum and kinetic energy of the block are those of its own particles, to
         * round-off.
         *
         * Pe, a function of the density, follows from the new one, and B1 is not changed. Without
         * a cell that leaves, nothing is done. A cell with no particle in reach keeps its state,
         * and so do the cells that leave the last MHD level at the same regrid.
         */
        void giveParticlesToMHD_(SAMRAI::hier::PatchHierarchy const& hierarchy,
                                 level_ptr const& oldLevel, level_t const& newLevel, IonsT& ions,
                                 double const time)
        {
            auto const mhdLevel = mhdLevel_(hierarchy);
            auto const leaving  = cellsLeaving_(hierarchy, *oldLevel, newLevel, *mhdLevel);
            if (leaving.empty())
                return;

            for (auto& patch : hybRM_->enumerate(*oldLevel, ions))
            {
                auto const onPatch = mhdRM_->setOnPatch(*patch, cellRho_, cellNe_, cellMassFlux_,
                                                        cellMomentumX_, cellMomentumY_);
                for (auto* field : {&cellRho_, &cellNe_})
                    field->zero();
                for (auto* vecfield : {&cellMassFlux_, &cellMomentumX_, &cellMomentumY_})
                    vecfield->zero();

                auto const layout = layoutFromPatch<MHDLayout>(*patch);
                auto const around
                    = core::grow(layout.AMRBox(), core::nbrPointsSupport(interpOrder));
                std::vector<core::Box<int, dimension>> near;
                for (auto const& box : leaving)
                    if (auto const overlap = around * box)
                        near.push_back(*overlap);
                auto const inBlock = [&](auto const& cell) { return core::isIn(cell, near); };

                for (auto& pop : ions)
                    for (auto const& particle : pop.domainParticles())
                        if (inBlock(core::Point{particle.iCell}))
                            core::forEachShareInBlock<interpOrder>(
                                particle, inBlock, [&](auto const& cell, double const share) {
                                    addToCell_(layout.AMRToLocal(cell), particle.v,
                                               pop.mass() * particle.weight * share,
                                               pop.charge() * particle.weight * share);
                                });
            }

            // what the particles of a patch give to the cells of its neighbours
            for (auto& sum : cellBorderSums_)
                sum.fillTransient(hierarchy_, oldLevel, time);
            for (auto& sum : cellVecBorderSums_)
                sum.fillTransient(hierarchy_, oldLevel, time);

            coarsenCellMoments_(*syncAlgo_.createSchedule(mhdLevel, oldLevel), *mhdLevel, time);
            takeCellMoments_(*mhdLevel, [](double const rho) { return rho > 0; });
            mhdMessenger_->refillStateGhostsAtRegrid(mhdState_, *mhdLevel, time);
        }

        // a particle of momentum flux trace m v^2, all takeCellMoments_ needs of this tensor
        void addToCell_(auto const& index, std::array<double, 3> const& v, double const mass,
                        double const charge)
        {
            cellRho_(index) += mass;
            cellNe_(index) += charge;
            for (std::size_t c = 0; c < 3; ++c)
                cellMassFlux_(components_[c])(index) += mass * v[c];
            cellMomentumX_(components_[0])(index) += mass * v[0] * v[0];
            cellMomentumY_(components_[0])(index) += mass * v[1] * v[1];
            cellMomentumY_(components_[2])(index) += mass * v[2] * v[2];
        }

        // the cells of oldLevel newLevel does not cover, in mhdLevel, periodic images included:
        // the same boxes on every rank
        static auto cellsLeaving_(SAMRAI::hier::PatchHierarchy const& hierarchy,
                                  level_t const& oldLevel, level_t const& newLevel,
                                  level_t const& mhdLevel)
        {
            auto const boxesOf = [&](level_t const& level) {
                SAMRAI::hier::BoxContainer boxes;
                for (auto const& [box, _] : periodicImagesOfLevelBoxes<dimension>(hierarchy, level))
                    boxes.pushBack(samrai_box_from(box));
                return boxes;
            };
            auto leaving = boxesOf(oldLevel);
            leaving.removeIntersections(boxesOf(newLevel));
            auto mhdBoxes = boxesOf(mhdLevel);
            mhdBoxes.refine(newLevel.getRatioToCoarserLevel());
            leaving.intersectBoxes(mhdBoxes);

            std::vector<core::Box<int, dimension>> cells;
            for (auto const& box : leaving)
                cells.push_back(phare_box_from<dimension>(box));
            return cells;
        }

        using MHDFieldStrategy    = FieldRefinePatchStrategy<MHDFieldData, MHDBoundaryMan>;
        using MHDVecFieldStrategy = FieldRefinePatchStrategy<MHDVecFieldData, MHDBoundaryMan>;
        using MHDMagneticStrategy = MagneticRefinePatchStrategy<MHDVecFieldData, MHDBoundaryMan>;
        using HybMagneticStrategy = MagneticRefinePatchStrategy<HybVecFieldData, HybBoundaryMan>;

        using ElectronsT = std::decay_t<decltype(std::declval<HybridModel>().state.electrons)>;

        static constexpr std::array components_{core::Component::X, core::Component::Y,
                                                core::Component::Z};

        std::shared_ptr<MHDResMan> mhdRM_;
        std::shared_ptr<HybResMan> hybRM_;
        std::shared_ptr<MHDBoundaryMan> mhdBoundaryManager_;
        std::shared_ptr<typename MHDModel::inner_boundary_manager_type const> mhdInnerBoundary_;
        std::shared_ptr<HybBoundaryMan> hybBoundaryManager_;
        int const firstLevel_;
        core::OhmInfo const hybridOhm_;
        BoundaryFlux const boundaryFlux_;
        core::CrossingVelocity const crossingVelocity_;
        ElectronsT const& electrons_; //!< the hybrid electron closure

        // the shadow: views of the MHD model's conserved state, allocated on this level
        MHDField rho_;
        MHDVecField rhoV_;
        MHDField Etot1_;
        MHDVecField B1_;

        // the MHD state at the start of the step of the MHD level (MHDMessenger::prepareStep)
        MHDField rhoOld_{MHDMessengerT::rhoOldName, core::MHDQuantity::Scalar::rho};
        MHDVecField rhoVOld_{MHDMessengerT::rhoVOldName, core::MHDQuantity::Vector::rhoV};
        MHDVecField B1Old_{MHDMessengerT::BOldName, core::MHDQuantity::Vector::B1};

        // the fields at the substep start, for a finer hybrid level
        VecFieldT substepStartB_{HybridSubstepStartNames::B, core::HybridQuantity::Vector::B};
        VecFieldT substepStartE_{HybridSubstepStartNames::E, core::HybridQuantity::Vector::E};
        FieldT substepStartChargeDensity_{HybridSubstepStartNames::chargeDensity,
                                          core::HybridQuantity::Scalar::rho};
        VecFieldT substepStartChargeFlux_{HybridSubstepStartNames::chargeFlux,
                                          core::HybridQuantity::Vector::V};

        // on the MHD levels, the mirror: the hybrid model's B, E, charge density and charge
        // flux (the end of their step) and the substep start copies above (its start), and the
        // hybrid fields the evaluation of E works with (OhmFromFluid)
        VecFieldT modelB_;
        VecFieldT modelE_;
        VecFieldT modelPressureTerm_; //!< the electron pressure term of modelE_
        FieldT modelChargeDensity_;
        VecFieldT modelChargeFlux_;

        double const gamma_; //!< the MHD model's, which coupled runs require to be the particles'
        //! temperature of the isothermal electrons the MHD energy carries apart, 0 if it does not
        double const te_;
        core::PositivityFloors const& mhdFloors_; //!< of the MHD model
        MHDStateT mhdState_; //!< views of the MHD model's state, for the ghost fills of its level
        core::ExternalFieldState<MHDVecField> mhdExternalField_; //!< same, for the mirror
        VecFieldT mirrorJ_{stratName + "_mirrorJ", core::HybridQuantity::Vector::J};
        VecFieldT mirrorJi_{stratName + "_mirrorJi", core::HybridQuantity::Vector::J};
        //! the electron pressure term of substepStartE_
        VecFieldT mirrorPressureTerm_{stratName + "_mirrorPressureTerm",
                                      core::HybridQuantity::Vector::E};
        //! the patches of the coarser MHD levels with a mirror, and the levels they were found with
        std::vector<std::shared_ptr<patch_t>> coarserMirrorPatches_;
        std::optional<std::vector<std::weak_ptr<level_t>>> coarserMirrorsOf_;

        /**
         * @brief What a restarted run needs from the messenger that no patch data holds: the
         * two numbers that key the generators of the spawned particles. SAMRAI writes them in
         * the restart files with the hierarchy, and a messenger made in a restarted run starts
         * from them.
         *
         * Nothing else is needed: restarts are written between two steps of the coarsest level,
         * where the rest of the messenger's state is either patch data (the shadow, the mirror,
         * the level ghost particles, the flux sums: all read back), rebuilt from the hierarchy
         * when the level is registered (ownership of the level ghost cells, schedules), or set
         * again by firstStep before it is read (the times of the MHD step, the crossings).
         */
        class RestartState : public SAMRAI::tbox::Serializable
        {
        public:
            RestartState(std::uint64_t& seedBase, std::uint64_t& mhdStateIndex)
                : seedBase_{seedBase}
                , mhdStateIndex_{mhdStateIndex}
            {
                auto* manager = SamraiLifeCycle::getRestartManager();
                if (manager->isFromRestart())
                {
                    auto const root = manager->getRootDatabase();
                    if (!root or !root->isDatabase(name_))
                        throw std::runtime_error(
                            "restart file without the state of the MHD-hybrid messenger: it "
                            "was not written by a run with both models");
                    auto const db  = root->getDatabase(name_);
                    seedBase_      = std::stoull(db->getString(seedBaseKey_));
                    mhdStateIndex_ = std::stoull(db->getString(mhdStateIndexKey_));
                    restored_      = true;
                }
                manager->registerRestartItem(name_, this);
            }

            ~RestartState() { SamraiLifeCycle::getRestartManager()->unregisterRestartItem(name_); }

            RestartState(RestartState const&)            = delete;
            RestartState& operator=(RestartState const&) = delete;

            // as text: a SAMRAI database has no 64-bit integer
            void putToRestart(std::shared_ptr<SAMRAI::tbox::Database> const& db) const override
            {
                db->putString(seedBaseKey_, std::to_string(seedBase_));
                db->putString(mhdStateIndexKey_, std::to_string(mhdStateIndex_));
            }

            bool restored() const { return restored_; }

        private:
            static inline std::string const name_             = stratName + "_messenger";
            static inline std::string const seedBaseKey_      = "seed_base";
            static inline std::string const mhdStateIndexKey_ = "mhd_state_index";

            std::uint64_t& seedBase_;
            std::uint64_t& mhdStateIndex_;
            bool restored_ = false;
        };

        std::uint64_t seedBase_      = 0;
        std::uint64_t mhdStateIndex_ = 0;
        RestartState restartState_{seedBase_, mhdStateIndex_};
        std::shared_ptr<SpawnStrategy> spawn_;
        RefinementConfig refinementConfig_;
        std::shared_ptr<IonPressureStrategy> ionPressureStrategy_; //!< with a limiter only
        std::vector<std::string> populationNames_;
        std::shared_ptr<LevelGhostParticleSource> particleSource_;

        double beforePushCoarseTime_ = 0;
        double afterPushCoarseTime_  = 0;

        core::Interpolator<dimension, interpOrder> interpolate_;

        using RefOp_ptr  = std::shared_ptr<SAMRAI::hier::RefineOperator>;
        using TimeOp_ptr = std::shared_ptr<SAMRAI::hier::TimeInterpolateOperator>;

        RefOp_ptr mhdFieldRefineOp_;
        RefOp_ptr mhdVecFieldRefineOp_;
        RefOp_ptr mhdBRefineOp_;
        RefOp_ptr Etot1RefineOp_; //!< set by makeIonPressureStrategy_
        RefOp_ptr EfieldRefineOp_;
        RefOp_ptr chargeDensityRefineOp_;
        RefOp_ptr chargeFluxRefineOp_; //!< same weights as chargeDensityRefineOp_
        TimeOp_ptr hybFieldTimeOp_{
            std::make_shared<FieldLinearTimeInterpolate<GridLayoutT, GridT>>()};
        TimeOp_ptr hybVecFieldTimeOp_{std::make_shared<
            VecFieldLinearTimeInterpolate<GridLayoutT, GridT, core::HybridQuantity>>()};
        TimeOp_ptr mhdFieldTimeOp_{
            std::make_shared<FieldLinearTimeInterpolate<MHDLayout, MHDGrid>>()};
        TimeOp_ptr mhdVecFieldTimeOp_{std::make_shared<
            VecFieldLinearTimeInterpolate<MHDLayout, MHDGrid, core::MHDQuantity>>()};

        std::shared_ptr<FieldFillPattern<dimension>> nonOverwriteMHDFieldFillPattern_
            = std::make_shared<FieldFillPattern<dimension>>();
        std::shared_ptr<FieldFillPattern<dimension>> nonOverwriteFieldFillPattern_
            = std::make_shared<FieldFillPattern<dimension>>();
        std::shared_ptr<TensorFieldFillPattern<dimension>> nonOverwriteInteriorMHDTFfillPattern_
            = std::make_shared<TensorFieldFillPattern<dimension>>();
        std::shared_ptr<TensorFieldFillPattern<dimension, 1, /*overwrite_interior=*/true>>
            overwriteInteriorMHDTFfillPattern_
            = std::make_shared<TensorFieldFillPattern<dimension, 1, true>>();
        std::shared_ptr<TensorFieldFillPattern<dimension>> nonOverwriteInteriorTFfillPattern_
            = std::make_shared<TensorFieldFillPattern<dimension>>();

        // shadow fills from the MHD level
        RefinerPool<MHDResMan, RefinerType::InitField> shadowInitRefiners_{mhdRM_};
        RefinerPool<MHDResMan, RefinerType::GhostField> shadowGhostRefiners_{mhdRM_};

        // E and the total ion charge density and flux from the mirror on the MHD level: ghosts
        // (with the same-level copy), new level (E)
        RefinerPool<HybResMan, RefinerType::GhostField> elecGhostsRefiners_{hybRM_};
        RefinerPool<HybResMan, RefinerType::GhostField> momentGhostsRefiners_{hybRM_};
        RefinerPool<HybResMan, RefinerType::InitField> electricInitRefiners_{hybRM_};

        // same level
        RefinerPool<HybResMan, RefinerType::PatchGhostField> magPatchGhostsRefiners_{hybRM_};
        RefinerPool<HybResMan, RefinerType::ExteriorGhostParticles> domainGhostPartRefiners_{
            hybRM_};
        std::vector<RefinerPool<HybResMan, RefinerType::PatchVecFieldBorderSum>>
            popFluxBorderSumRefiners_;
        std::vector<RefinerPool<HybResMan, RefinerType::PatchFieldBorderSum>>
            popDensityBorderSumRefiners_;
        // regrid: the domain particles of the old level, copied where it covers the new one
        SAMRAI::xfer::RefineAlgorithm domainParticlesCopy_;

        std::map<SAMRAI::hier::GlobalId, core::LevelGhostOwnership<dimension>> levelGhostOwnership_;
        //! per patch, the cells of the level up to BorderFaceChooser::levelWidth cells from it,
        //! periodic images included: there, a cell outside these boxes is outside the level
        std::map<SAMRAI::hier::GlobalId, std::vector<core::Box<int, dimension>>> inLevelBoxes_;
        //! per patch, the faces of its domain on the border of the level, per normal direction
        using BorderFaces = std::array<std::vector<core::Point<int, dimension>>, dimension>;
        std::map<SAMRAI::hier::GlobalId, BorderFaces> borderFaces_;
        //! per patch, the particles crossing the border of the level since the MHD step start
        std::map<SAMRAI::hier::GlobalId, Crossings> crossings_;

        // back to the MHD level
        MHDMessengerT* mhdMessenger_ = nullptr;
        HybridModel* hybridModel_    = nullptr;
        bool levelGhostsSwapped_     = true; //!< the old level ghost particles are of the step end
        bool startOfCoarseStep_      = true; //!< the next flux evaluation is at the MHD step start
        double prevPointTime_        = 0;    //!< time of the last flux evaluation
        FluxInjection fluxInjection_;
        std::function<void(HybridModel&, level_t&)> beforeMomentRefresh_;

        // The work fields of the hybrid diagnostics (diagnostic::ModelView), which the messenger
        // of a hybrid level registers and allocates on its level: under their names, shared with
        // HybridHybridMessengerStrategy, for the first hybrid level.
        FieldT diagnosticsField_{"PHARE_sumField", core::HybridQuantity::Scalar::rho};
        VecFieldT diagnosticsVec_{"PHARE_sumVec", core::HybridQuantity::Vector::V};
        TensorFieldT diagnosticsTensor_{"PHARE_sumTensor", core::HybridQuantity::Tensor::M};

        // the moments deposited from the particles, on the hybrid level (depositFluidMoments_)
        FieldT depRho_{stratName + "_depositRho", core::HybridQuantity::Scalar::rho};
        FieldT depNe_{stratName + "_depositNe", core::HybridQuantity::Scalar::rho};
        VecFieldT depMassFlux_{stratName + "_depositMassFlux", core::HybridQuantity::Vector::V};
        VecFieldT depChargeFlux_{stratName + "_depositChargeFlux", core::HybridQuantity::Vector::V};
        VecFieldT depMomentumX_{stratName + "_depositMomentumX", core::HybridQuantity::Vector::V};
        VecFieldT depMomentumY_{stratName + "_depositMomentumY", core::HybridQuantity::Vector::V};
        VecFieldT depJ_{stratName + "_depositJ", core::HybridQuantity::Vector::J};
        core::MomentumTensorInterpolator<dimension, interpOrder> momentumInterpolate_;
        std::vector<RefinerPool<HybResMan, RefinerType::PatchFieldBorderSum>> depositBorderSums_;
        std::vector<RefinerPool<HybResMan, RefinerType::PatchVecFieldBorderSum>>
            depositVecBorderSums_;
        // the cell moments over the patch borders of a level being replaced (giveParticlesToMHD_)
        std::vector<RefinerPool<MHDResMan, RefinerType::PatchFieldBorderSum>> cellBorderSums_;
        std::vector<RefinerPool<MHDResMan, RefinerType::PatchVecFieldBorderSum>> cellVecBorderSums_;
        // the fluxes of the crossings counted on faces of neighbour patches (addCrossingFluxes_)
        std::vector<RefinerPool<MHDResMan, RefinerType::PatchFieldBorderSum>> crossingBorderSums_;
        std::vector<RefinerPool<MHDResMan, RefinerType::PatchVecFieldBorderSum>>
            crossingVecBorderSums_;

        // fluxes at the last and at the previous evaluation, the MHD solver's flux sums and E
        // sum (on this level, see registerReturnComms_), the hybrid solver's E and E sum
        MHDFluxes pointFlux_{fluxViews_(stratName + "_point")};
        MHDFluxes prevFlux_{fluxViews_(stratName + "_previous")};
        // the same three of the electron enthalpy on the border faces, empty when te_ is 0
        BorderEnthalpy pointEnthalpy_{stratName + "_enthalpy_point", te_};
        BorderEnthalpy prevEnthalpy_{stratName + "_enthalpy_previous", te_};
        BorderEnthalpy enthalpySum_{stratName + "_enthalpy_sum", te_};
        std::optional<MHDFluxes> fluxSum_;
        std::optional<MHDVecField> fluxSumE_;
        std::optional<VecFieldT> faradayE_;
        std::optional<VecFieldT> faradaySum_;
        //! the electron pressure term in each of the two, with te_ > 0 only
        std::optional<VecFieldT> pressureTermE_;
        std::optional<VecFieldT> pressureTermSum_;

        // cell averages of the deposited moments, on the hybrid level and coarsened onto the
        // MHD level
        MHDField cellRho_{stratName + "_cellRho", core::MHDQuantity::Scalar::rho};
        MHDField cellNe_{stratName + "_cellNe", core::MHDQuantity::Scalar::rho};
        MHDVecField cellMassFlux_{stratName + "_cellMassFlux", core::MHDQuantity::Vector::rhoV};
        MHDVecField cellMomentumX_{stratName + "_cellMomentumX", core::MHDQuantity::Vector::rhoV};
        MHDVecField cellMomentumY_{stratName + "_cellMomentumY", core::MHDQuantity::Vector::rhoV};

        std::shared_ptr<SAMRAI::hier::CoarsenOperator> cellCoarsenOp_{std::make_shared<
            FieldCoarsenOperator<MHDLayout, MHDGrid, DefaultFieldCoarsener<dimension>>>()};
        std::shared_ptr<SAMRAI::hier::CoarsenOperator> cellVecCoarsenOp_{
            std::make_shared<VecFieldCoarsenOperator<
                MHDLayout, MHDGrid, DefaultFieldCoarsener<dimension>, core::MHDQuantity>>()};
        SAMRAI::xfer::CoarsenAlgorithm syncAlgo_{SAMRAI::tbox::Dimension{dimension}};
        std::shared_ptr<SAMRAI::xfer::CoarsenSchedule> refluxSchedule_;
        std::shared_ptr<SAMRAI::xfer::CoarsenSchedule> syncSchedule_;
        RefinerPool<HybResMan, RefinerType::PatchGhostField> chargeDensityPatchGhostsRefiners_{
            hybRM_};
        RefinerPool<HybResMan, RefinerType::PatchGhostField> chargeFluxPatchGhostsRefiners_{hybRM_};

        std::optional<std::vector<std::weak_ptr<level_t>>> sameLevelBuiltOn_;
        std::optional<std::vector<std::weak_ptr<level_t>>> interLevelBuiltOn_;
        hierarchy_ptr hierarchy_;
    };


} // namespace amr
} // namespace PHARE

#endif
