#ifndef PHARE_AMR_MHD_HYBRID_SPAWN_PATCH_STRATEGY_HPP
#define PHARE_AMR_MHD_HYBRID_SPAWN_PATCH_STRATEGY_HPP

#include "core/def.hpp"
#include "core/utilities/env.hpp"
#include "core/utilities/random.hpp"
#include "core/utilities/meta/for_N.hpp"
#include "core/utilities/box/box_spans.hpp"
#include "core/utilities/index/index.hpp"
#include "core/data/particles/particle.hpp"
#include "core/models/quantities/mhd_quantities.hpp"
#include "core/numerics/ion_updater/level_ghost_cells.hpp"
#include "core/data/ions/particle_initializers/maxwellian_particle_initializer.hpp"
#include "core/numerics/primite_conservative_converter/to_primitive_converter.hpp"

#include "amr/resources_manager/amr_utils.hpp"
#include "amr/data/field/field_data.hpp"
#include "amr/data/particles/particles_data.hpp"

#include "mpi/mpi_utils.hpp"

#include "SAMRAI/hier/Box.h"
#include "SAMRAI/hier/Patch.h"
#include "SAMRAI/hier/IntVector.h"
#include "SAMRAI/xfer/RefinePatchStrategy.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHARE::amr
{
//! which particles of the first hybrid level a fill from the MHD level makes. recursionFrame:
//! those of the cells the first hybrid level does not cover, in a temporary level at its
//! resolution that a fill of the next finer level makes (see setRecursionFrameTarget)
enum class SpawnSet { none, domain, levelGhostOld, levelGhostNew, recursionFrame };


/**
 * @brief Stops the run on an error found where the ranks do not all go: inside a communication
 * schedule, or before one. A rank throwing alone there leaves the others waiting for it, so with
 * several ranks the message goes to stderr and every rank is ended (mpi::abort). With one rank,
 * the error is thrown.
 */
[[noreturn]] inline void stopCoupledRun(std::string const& message)
{
    if (mpi::size() > 1)
    {
        std::cerr << message << std::endl;
        mpi::abort(1);
    }
    throw std::runtime_error(message);
}


//! what the particles of one ion population of the first hybrid level are made with
struct SpawnPopulation
{
    std::string name;
    double mass;
    double charge;
    double fraction; //!< share of the ion number density
    std::uint32_t nbrPartPerCell;
    std::uint64_t seed;
};


/**
 * @brief The fluid state of one fine cell turned into ion populations: number density
 * n = rho / sum_s(f_s m_s), population s carrying f_s n, all with the bulk velocity rhoV / rho and
 * the temperature T = Pi / n, where Pi = P - Pe is the ion pressure, P the total pressure and Pe
 * the hybrid electron closure at the electron density sum_s(q_s f_s n). The MHD energy Etot1 gives
 * P, or directly Pi when it carries the isothermal electrons apart (te > 0).
 */
struct SpawnCellState
{
    double n;
    std::array<double, 3> V;
    double P, Pe, Pi, T;
};


/**
 * @brief Makes the particles of the first hybrid level from the MHD state refined onto it.
 *
 * It is the last strategy of the schedules that refine the MHD conserved state (rho, rhoV, Etot1,
 * B1) onto the first hybrid level. SAMRAI calls postprocessRefine once per fill box, after every
 * item of the schedule has been refined over that box, so the hook reads the refined state of
 * the cells it makes particles in. Which particles are made depends on the target set before
 * the fill:
 * - domain: the cells of the fill box inside the patch (whole level at creation, cells new to
 *   the level at regrid),
 * - levelGhostOld / levelGhostNew: the cells of the fill box that are level ghost cells of the
 *   patch (LevelGhostCells, restricted to the physical domain).
 *
 * In each cell, every population gets nbrPartPerCell particles of weight f_s n / nbrPartPerCell,
 * uniform positions and an isotropic Maxwellian of thermal velocity sqrt(T / m_s), as
 * MaxwellianParticleInitializer does. A cell draws from its own generator, keyed by the
 * population seed and name, the level, the AMR cell (core::cell_key; the one inside the domain for
 * a cell seen across a periodic border), the index of the MHD state
 * (the number of MHD steps whose end state it is, see setTarget) and whether the particles are
 * domain or level ghost ones: two patches holding the same cell hold the same particles whatever
 * the patch layout and the number of ranks, successive coarse steps draw independently, and the old
 * level ghost particles made at a regrid are the new ones the last coarse step made from the same
 * state.
 *
 * rho <= 0 or Pi <= 0 in a cell is an error, reported with the level, cell and time, which stops
 * every rank (stopCoupledRun).
 */
template<typename MHDModel, typename HybridModel>
class MHDHybridSpawnPatchStrategy : public SAMRAI::xfer::RefinePatchStrategy
{
    using MHDLayout      = MHDModel::gridlayout_type;
    using MHDField       = MHDModel::field_type;
    using MHDVecField    = MHDModel::vecfield_type;
    using MHDResMan      = MHDModel::resources_manager_type;
    using HybResMan      = HybridModel::resources_manager_type;
    using IonsT          = HybridModel::ions_type;
    using ParticlesDataT = ParticlesData<typename IonsT::particle_array_type>;
    using Scalar         = core::MHDQuantity::Scalar;

    static constexpr std::size_t dimension = MHDLayout::dimension;

    using Box_t           = core::Box<int, dimension>;
    using LevelGhosts_t   = core::LevelGhostCells<dimension>;
    using ParticleT       = core::Particle<dimension>;
    using ElectronClosed  = std::function<double(double)>;
    using PeriodicCells_t = PeriodicCells<dimension>;

public:
    struct ShadowNames
    {
        std::string rho, rhoV, Etot1, B1;
    };

    MHDHybridSpawnPatchStrategy(std::shared_ptr<MHDResMan> mhdResourcesManager,
                                std::shared_ptr<HybResMan> hybridResourcesManager,
                                ShadowNames const& shadow, double const gamma, double const te,
                                ElectronClosed electronPressure,
                                std::vector<SpawnPopulation> populations)
        : mhdRM_{std::move(mhdResourcesManager)}
        , hybRM_{std::move(hybridResourcesManager)}
        , rho_{shadow.rho, core::MHDQuantity::Scalar::rho}
        , rhoV_{shadow.rhoV, core::MHDQuantity::Vector::rhoV}
        , Etot1_{shadow.Etot1, core::MHDQuantity::Scalar::Etot1}
        , B1_{shadow.B1, core::MHDQuantity::Vector::B1}
        , gamma_{gamma}
        , te_{te}
        , electronPressure_{std::move(electronPressure)}
        , populations_{std::move(populations)}
    {
        if (populations_.empty())
            throw std::runtime_error("MHD-hybrid particle spawn: no ion population");
        meanMass_          = 0;
        chargePerNumber_   = 0;
        double fractionSum = 0;
        for (auto const& pop : populations_)
        {
            meanMass_ += pop.fraction * pop.mass;
            chargePerNumber_ += pop.fraction * pop.charge;
            fractionSum += pop.fraction;
            populationKeys_.push_back(core::fnv1a64(pop.name));
        }
        if (std::abs(fractionSum - 1.) > 1e-12)
            throw std::runtime_error("MHD-hybrid particle spawn: population fractions sum to "
                                     + std::to_string(fractionSum) + ", not 1");
        if (auto const file = core::get_env("PHARE_SPAWN_ENERGY"))
            energyMeasure_ = std::make_unique<EnergyMeasure>(*file);
    }


    /**
     * @brief What the next fills make: `set`, in the particles of `ions`, from the MHD state of
     * index `stateIndex` (the end state of the stateIndex-th MHD step, which keys the
     * generators) at `time` (for the error messages). periodicCells are those of the level the
     * particles are made on. levelGhostCells gives, per patch, the level ghost cells (needed for
     * the level ghost sets only).
     */
    void setTarget(SpawnSet const set, std::uint64_t const stateIndex, double const time,
                   IonsT* ions, PeriodicCells_t const& periodicCells,
                   std::map<SAMRAI::hier::GlobalId, LevelGhosts_t> levelGhostCells = {})
    {
        if (set != SpawnSet::none and set != SpawnSet::recursionFrame and !ions)
            throw std::runtime_error("MHD-hybrid particle spawn: no ions to spawn into");
        if (energyMeasure_ and set_ != SpawnSet::none)
            energyMeasure_->write(set_, stateIndex_, time_);
        set_             = set;
        stateIndex_      = stateIndex;
        time_            = time;
        ions_            = ions;
        periodicCells_   = periodicCells;
        levelGhostCells_ = std::move(levelGhostCells);
    }

    /**
     * @brief What the next fills of level destinationLevel make: in the temporary levels of
     * number frameLevel (the first hybrid level), the particles of the cells of the fill boxes
     * inside domainClip, into the domain particles the next split reads. They are keyed as the
     * level ghost particles of the first hybrid level from the MHD state of index stateIndex,
     * so a cell gets the particles that level's own level ghost cell gets from that state.
     * Every other frame of these fills is left as it is.
     */
    void setRecursionFrameTarget(std::uint64_t const stateIndex, double const time,
                                 int const frameLevel, int const destinationLevel,
                                 Box_t const& domainClip, PeriodicCells_t const& periodicCells)
    {
        setTarget(SpawnSet::recursionFrame, stateIndex, time, nullptr, periodicCells);
        frameLevel_       = frameLevel;
        destinationLevel_ = destinationLevel;
        domainClip_       = domainClip;
    }

    /**
     * @brief The first hybrid level, the only one particles are made on, but for the recursion
     * frames. Where the last MHD level does not cover what the refinement reads, SAMRAI makes a
     * temporary level at its resolution, from the next coarser MHD level, and refines onto it with
     * the same strategies: it holds the MHD state and no ions.
     */
    void makesParticlesOn(int const level) { particleLevel_ = level; }

    void clearTarget() { setTarget(SpawnSet::none, 0, 0, nullptr, {}); }

    SpawnSet target() const { return set_; }

    //! for the energy measure: the next domain fills are those of a level that replaces another
    void domainFillsAreRegrids(bool const areRegrids)
    {
        if (energyMeasure_)
            energyMeasure_->regrid = areRegrids;
    }

    //! the electron density (ion charge density) per unit mass density: sum_s(q_s f_s) / sum_s(f_s
    //! m_s)
    double chargePerMass() const { return chargePerNumber_ / meanMass_; }


    //! the per cell conversion, see SpawnCellState
    SpawnCellState cellState(double const rho, std::array<double, 3> const& rhoV,
                             std::array<double, 3> const& B1, double const Etot1) const
    {
        SpawnCellState s;
        s.n  = rho / meanMass_;
        s.V          = {rhoV[0] / rho, rhoV[1] / rho, rhoV[2] / rho};
        s.Pe = electronPressure_(chargePerNumber_ * s.n);
        auto const P = core::eosEtot1ToP(gamma_, te_, rho, s.V[0], s.V[1], s.V[2], B1[0], B1[1],
                                         B1[2], Etot1);
        s.Pi         = te_ > 0 ? P : P - s.Pe;
        s.P          = te_ > 0 ? P + s.Pe : P;
        s.T  = s.Pi / s.n;
        return s;
    }

    //! the inverse of cellState: the Etot1 of a cell of ion pressure Pi
    double cellEtot1(double const rho, std::array<double, 3> const& rhoV,
                     std::array<double, 3> const& B1, double const Pi) const
    {
        auto const Pe = electronPressure_(chargePerNumber_ * (rho / meanMass_));
        return core::eosPToEtot1(gamma_, te_, rho, rhoV[0] / rho, rhoV[1] / rho, rhoV[2] / rho,
                                 B1[0], B1[1], B1[2], te_ > 0 ? Pi : Pi + Pe);
    }

    //! `explain(coarse, cell)`, added to the message when the run stops on the fine `cell` refined
    //! from the patch `coarse`
    void explainInvalidCellsWith(
        std::function<std::string(SAMRAI::hier::Patch const&, core::Point<int, dimension> const&)>
            explain)
    {
        explainInvalidCell_ = std::move(explain);
    }

    //! "level l, cell (i,j), time t: what is not positive in it"
    static std::string describeInvalidCell(int const level, auto const& cell, double const time,
                                           double const rho, SpawnCellState const& s)
    {
        std::ostringstream ss;
        ss.precision(17);
        ss << "level " << level << ", cell (";
        for (std::size_t d = 0; d < dimension; ++d)
            ss << (d ? "," : "") << cell[d];
        ss << "), time " << time << ": ";
        if (!(rho > 0))
            ss << "mass density rho = " << rho << " <= 0";
        else
            ss << "ion pressure Pi = P - Pe = " << s.P << " - " << s.Pe << " = " << s.Pi << " <= 0";
        return ss.str();
    }


    void setPhysicalBoundaryConditions(SAMRAI::hier::Patch&, double,
                                       SAMRAI::hier::IntVector const&) override
    {
    }

    SAMRAI::hier::IntVector
    getRefineOpStencilWidth(SAMRAI::tbox::Dimension const& dim) const override
    {
        return SAMRAI::hier::IntVector::getZero(dim);
    }

    void preprocessRefine(SAMRAI::hier::Patch&, SAMRAI::hier::Patch const&,
                          SAMRAI::hier::Box const&, SAMRAI::hier::IntVector const&) override
    {
    }

    void postprocessRefine(SAMRAI::hier::Patch& fine, SAMRAI::hier::Patch const& coarse,
                           SAMRAI::hier::Box const& fine_box,
                           SAMRAI::hier::IntVector const& /*ratio*/) override
    {
        if (set_ == SpawnSet::none)
            return;
        if (set_ == SpawnSet::recursionFrame)
        {
            // the frames of temporary levels at the first hybrid level's resolution only
            if (fine.getPatchLevelNumber() == frameLevel_ and frameLevel_ < destinationLevel_)
                spawnInFrame_(fine, coarse, fine_box);
            return;
        }

        if (fine.getPatchLevelNumber() != particleLevel_)
            return;

        auto const fillBox  = phare_box_from<dimension>(fine_box);
        auto const isDomain = set_ == SpawnSet::domain;
        auto const patchBox = phare_box_from<dimension>(fine.getBox());

        LevelGhosts_t const* levelGhosts = nullptr;
        if (!isDomain)
        {
            auto const it = levelGhostCells_.find(fine.getGlobalId());
            if (it == levelGhostCells_.end())
                throw std::runtime_error("MHD-hybrid particle spawn: no level ghost cells for "
                                         "patch "
                                         + to_string(fine.getGlobalId()));
            levelGhosts = &it->second;
        }

        auto const mhdOnPatch = mhdRM_->setOnPatch(fine, rho_, rhoV_, Etot1_, B1_);
        auto const hybOnPatch = hybRM_->setOnPatch(fine, *ions_);
        auto const layout     = layoutFromPatch<MHDLayout>(fine);

        core::for_each_point(fillBox, [&](auto const& point) {
            auto const cell = core::Point<int, dimension>{point};
            if (isDomain ? !core::isIn(cell, patchBox) : !levelGhosts->contains(cell))
                return;
            auto pop = std::begin(*ions_);
            spawnCell_(layout, coarse, fine.getPatchLevelNumber(), cell, isDomain,
                       [&](std::size_t) -> auto& { return bucket_(*pop++); });
        });
    }

private:
    // the particles of `cell`, appended for population ipop to bucketOf(ipop), called in the
    // order of the populations; the MHD state is set on the patch
    void spawnCell_(MHDLayout const& layout, SAMRAI::hier::Patch const& coarse, int const level,
                    auto const& cell, bool const isDomain, auto&& bucketOf) const
    {
        auto const index = meshIndex_(layout.AMRToLocal(cell));
        auto const rho   = rho_(index);
        std::array<double, 3> const rhoV{rhoV_(core::Component::X)(index),
                                         rhoV_(core::Component::Y)(index),
                                         rhoV_(core::Component::Z)(index)};
        std::array<double, 3> const B1{
            MHDLayout::template project<Scalar::Bx, Scalar::rho>(B1_(core::Component::X), index),
            MHDLayout::template project<Scalar::By, Scalar::rho>(B1_(core::Component::Y), index),
            MHDLayout::template project<Scalar::Bz, Scalar::rho>(B1_(core::Component::Z), index)};

        auto const state = cellState(rho, rhoV, B1, Etot1_(index));
        if (!(rho > 0) or !(state.Pi > 0))
            stopCoupledRun("MHD-hybrid particle spawn: "
                           + describeInvalidCell(level, cell, time_, rho, state)
                           + (explainInvalidCell_ ? explainInvalidCell_(coarse, cell) : ""));

        if (energyMeasure_)
        {
            double const parent = coarseEtot1_(coarse, cell);
            energyMeasure_->add(Etot1_(index) - parent, meanOfSiblings_(layout, cell) - parent,
                                parent, layout.cellVolume());
        }

        auto const iCell = core::for_N_make_array<dimension>([&](auto i) { return int{cell[i]}; });
        // two patches on either side of a periodic border see one cell under two indices: they
        // must make the same particles in it
        auto const keyCell = periodicCells_.inDomain(iCell);

        for (std::size_t ipop = 0; ipop < populations_.size(); ++ipop)
        {
            auto const& spawnPop = populations_[ipop];
            auto& particles      = bucketOf(ipop);
            double const weight  = spawnPop.fraction * state.n / spawnPop.nbrPartPerCell;
            double const vth     = std::sqrt(state.T / spawnPop.mass);

            auto const key = core::hash_combine(
                core::hash_combine(
                    core::cell_key(spawnPop.seed, populationKeys_[ipop], level, keyCell),
                    stateIndex_),
                static_cast<std::uint64_t>(isDomain ? 0 : 1));
            core::SplitMix64 randGen{key};
            core::ParticleDeltaDistribution<double> deltaDistrib;
            std::array<double, 3> velocity;

            for (std::uint32_t ipart = 0; ipart < spawnPop.nbrPartPerCell; ++ipart)
            {
                core::maxwellianVelocity(state.V, {vth, vth, vth}, randGen, velocity);
                auto const delta = core::for_N_make_array<dimension>(
                    [&](auto) { return deltaDistrib(randGen); });
                particles.emplace_back(ParticleT{weight, iCell, delta, velocity});
            }
        }
    }

    // see setRecursionFrameTarget
    void spawnInFrame_(SAMRAI::hier::Patch& fine, SAMRAI::hier::Patch const& coarse,
                       SAMRAI::hier::Box const& fine_box)
    {
        auto const mhdOnPatch = mhdRM_->setOnPatch(fine, rho_, rhoV_, Etot1_, B1_);
        auto const layout     = layoutFromPatch<MHDLayout>(fine);
        auto const cells      = phare_box_from<dimension>(fine_box) * domainClip_;
        if (!cells)
            return;

        std::vector<ParticlesDataT*> particles;
        for (auto const& pop : populations_)
        {
            auto const id = hybRM_->getID(pop.name);
            auto data
                = id ? std::dynamic_pointer_cast<ParticlesDataT>(fine.getPatchData(*id)) : nullptr;
            if (!data)
                throw std::runtime_error("MHD-hybrid particle spawn: no particles of population "
                                         + pop.name + " in a recursion frame");
            particles.push_back(data.get());
        }

        core::for_each_point(*cells, [&](auto const& point) {
            auto const cell = core::Point<int, dimension>{point};
            spawnCell_(
                layout, coarse, frameLevel_, cell, /*isDomain=*/false,
                [&](std::size_t const ipop) -> auto& { return particles[ipop]->domainParticles; });
        });
    }

    /**
     * @brief The energy the refinement adds, a measure that changes nothing. Per fill, over the
     * cells particles are made in, times the fine cell volume, sums of
     * - added: the Etot1 of the cell minus that of the coarse cell that holds it. Where only a part
     *   of the coarse cell gets particles (level ghosts), it holds the slope of Etot1 too;
     * - nonconserved: the mean Etot1 of all the fine cells of that coarse cell minus its own, zero
     *   for a conservative refinement. Not summed (and counted in partial) where the fill does not
     *   refine all of them;
     * - coarse: the Etot1 of the coarse cell.
     * Made when the environment variable PHARE_SPAWN_ENERGY names a file: one file per rank, one
     * line per fill. A level ghost cell held by several patches counts once per patch.
     */
    struct EnergyMeasure
    {
        explicit EnergyMeasure(std::string const& file)
            : out{file + "." + std::to_string(mpi::rank())}
        {
            if (!out)
                throw std::runtime_error("PHARE_SPAWN_ENERGY: cannot write " + file);
            out.precision(17);
            out << "# time fill mhd_state_index cells partial added nonconserved coarse\n";
        }

        void add(double const cell, double const siblings, double const parent, double const volume)
        {
            ++cells;
            added += cell * volume;
            coarse += parent * volume;
            if (std::isfinite(siblings))
                nonconserved += siblings * volume;
            else
                ++partial;
        }

        void write(SpawnSet const set, std::uint64_t const stateIndex, double const time)
        {
            char const* const fill = set == SpawnSet::domain ? (regrid ? "regrid" : "creation")
                                     : set == SpawnSet::levelGhostOld ? "level_ghost_old"
                                     : set == SpawnSet::levelGhostNew ? "level_ghost_new"
                                                                      : "recursion_frame";
            out << time << " " << fill << " " << stateIndex << " " << cells << " " << partial << " "
                << added << " " << nonconserved << " " << coarse << std::endl;
            cells = partial = 0;
            added = nonconserved = coarse = 0;
        }

        std::ofstream out;
        bool regrid       = false;
        std::size_t cells = 0, partial = 0;
        double added = 0, nonconserved = 0, coarse = 0;
    };

    // the mean Etot1 of the fine cells of the coarse cell that holds `cell`, NaN if one is not
    // filled
    double meanOfSiblings_(MHDLayout const& layout, auto const& cell) const
    {
        core::Point<int, dimension> const first = toCoarseIndex<dimension>(cell) * 2;
        auto const ghostBox                     = layout.AMRGhostBoxFor(Etot1_);
        double sum                              = 0;
        core::for_each_point(Box_t{first, first + 1}, [&](auto const& point) {
            core::Point<int, dimension> const sibling{point};
            sum += core::isIn(sibling, ghostBox) ? Etot1_(meshIndex_(layout.AMRToLocal(sibling)))
                                                 : std::numeric_limits<double>::quiet_NaN();
        });
        return sum / (1 << dimension);
    }

    double coarseEtot1_(SAMRAI::hier::Patch const& coarse, auto const& cell) const
    {
        using EnergyData = FieldData<MHDLayout, typename MHDModel::grid_type, Scalar>;
        auto const id    = *mhdRM_->getID(Etot1_.name());
        return EnergyData::getField(coarse, id)(
            AMRToLocal(toCoarseIndex<dimension>(cell), coarse.getPatchData(id)->getGhostBox()));
    }

    auto& bucket_(auto& pop) const
    {
        if (set_ == SpawnSet::domain)
            return pop.domainParticles();
        if (set_ == SpawnSet::levelGhostOld)
            return pop.levelGhostParticlesOld();
        return pop.levelGhostParticlesNew();
    }

    static auto meshIndex_(auto const& local)
    {
        if constexpr (dimension == 1)
            return core::make_index(local[0]);
        else if constexpr (dimension == 2)
            return core::make_index(local[0], local[1]);
        else
            return core::make_index(local[0], local[1], local[2]);
    }

    std::shared_ptr<MHDResMan> mhdRM_;
    std::shared_ptr<HybResMan> hybRM_;
    IonsT* ions_ = nullptr;

    MHDField rho_;
    MHDVecField rhoV_;
    MHDField Etot1_;
    MHDVecField B1_;

    double gamma_;
    double te_; //!< of the electrons Etot1 carries apart, 0 if it does not
    ElectronClosed electronPressure_;
    std::vector<SpawnPopulation> populations_;
    std::vector<std::uint64_t> populationKeys_;
    double meanMass_;        //!< sum_s f_s m_s
    double chargePerNumber_; //!< sum_s f_s q_s
    std::function<std::string(SAMRAI::hier::Patch const&, core::Point<int, dimension> const&)>
        explainInvalidCell_;
    std::unique_ptr<EnergyMeasure> energyMeasure_;

    SpawnSet set_{SpawnSet::none};
    int particleLevel_    = -1; //!< see makesParticlesOn
    int frameLevel_       = -1;
    int destinationLevel_ = -1;
    Box_t domainClip_;
    PeriodicCells_t periodicCells_;
    std::uint64_t stateIndex_ = 0;
    double time_              = 0;
    std::map<SAMRAI::hier::GlobalId, LevelGhosts_t> levelGhostCells_;
};

} // namespace PHARE::amr

#endif
