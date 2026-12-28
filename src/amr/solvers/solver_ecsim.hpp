#ifndef PHARE_SOLVER_ECSIM_HPP
#define PHARE_SOLVER_ECSIM_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "core/errors.hpp"
#include "core/models/quantities/hybrid_quantities.hpp"
#include "core/numerics/differential_operators.hpp"
#include "core/numerics/ecsim/ecsim_filter.hpp"
#include "core/numerics/ecsim/mass_matrix.hpp"
#include "core/numerics/interpolator/interpolator.hpp"
#include "core/numerics/ion_updater/ion_updater.hpp"
#include "core/numerics/krylov/gmres.hpp"
#include "core/numerics/pusher/half_step_leapfrog.hpp"

#include "amr/fk/composite_gauss.hpp"
#include "amr/fk/composite_levels.hpp"
#include "amr/fk/composite_moments.hpp"
#include "amr/fk/composite_operator.hpp"
#include "amr/fk/composite_step.hpp"
#include "amr/fk/filter_bridge.hpp"
#include "amr/fk/hierarchy_levels.hpp"
#include "amr/fk/particle_regrid.hpp"
#include "amr/fk/particle_transfer.hpp"
#include "amr/messengers/hybrid_messenger.hpp"
#include "amr/messengers/hybrid_messenger_info.hpp"
#include "amr/physical_models/physical_model.hpp"
#include "amr/resources_manager/amr_utils.hpp"
#include "amr/solvers/fk_particles.hpp"
#include "amr/solvers/gauss_shift.hpp"
#include "amr/solvers/level_vector.hpp"
#include "amr/solvers/particle_level_boxings.hpp"
#include "amr/solvers/solver.hpp"
#include "amr/solvers/solver_field_evolvers.hpp"

#include "initializer/data_provider.hpp"

#include <SAMRAI/geom/CartesianGridGeometry.h>
#include <SAMRAI/hier/Patch.h>
#include <SAMRAI/hier/PatchLevel.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>


namespace PHARE::solver
{
struct EcsimOptions
{
    explicit EcsimOptions(PHARE::initializer::PHAREDict const& dict)
        : rotateInHalfStepB{dict["half_step_rotation"].template to<bool>()}
        , tolerance{dict["tolerance"].template to<double>()}
        , firstTolerance{dict["first_tolerance"].template to<double>()}
        , restart{size_(dict, "restart")}
        , maxIterations{size_(dict, "max_iterations")}
        , shiftPasses{size_(dict, "shift_passes")}
        , shiftIterations{size_(dict, "shift_iterations")}
        , reportEvery{size_(dict, "report_every")}
        , poisonGhosts{dict["poison_ghosts"].template to<int>()}
        , filter{dict["filter"].template to<std::string>()}
        , filterBlend{dict["filter_blend"].template to<double>()}
        , filterBridge{dict["filter_bridge"].template to<int>()}
        , composite{dict["composite"].template to<bool>()}
    {
    }

    bool rotateInHalfStepB; // false: B^n, unstable with a flow, a control only
    double tolerance;       // of the solve that gives E, relative to its right hand side
    double firstTolerance;  // of the solve that only gives B^{n+1/2}
    std::size_t restart, maxIterations;
    std::size_t shiftPasses, shiftIterations;
    std::size_t reportEvery; // steps, 0: never
    int poisonGhosts;        // tests: see GhostPoison
    std::string filter;      // see EcsimFilter
    double filterBlend;
    int filterBridge; // width of FilterBridge, in coarse cells. 0: none
    bool composite;   // the path over all the levels with one level too: if there may be more later

private:
    static std::size_t size_(PHARE::initializer::PHAREDict const& dict, std::string const& key)
    {
        return static_cast<std::size_t>(dict[key].template to<int>());
    }
};


/**
 * @brief SolverEcsim advances a fully kinetic model with the energy conserving semi-implicit
 * method (ECsim, Lapenta 2017), theta = 1/2. At the start of the step from n to n+1 it holds
 * E^n, B^n and the particles as (x^{n+1/2}, v^n). With beta = q dt / (2 m), alpha the rotation of
 * a particle (ecsimRotation), E' the electric field at n+1/2, and F the filter (EcsimFilter):
 *
 *  1. Jhat, M deposited with alpha(B^n), then E' solved from
 *         E' + (c dt/2)^2 curl curl E' + (c^2 dt/2) M E' = E^n + (c^2 dt/2) (curl B^n - Jhat)
 *  2. B^{n+1/2} = B^n - (dt/2) curl E'
 *  3. Jhat, M deposited again with alpha(B^{n+1/2}), the same equation solved again: E'
 *  4. B^{n+1} = B^n - dt curl E',   E^{n+1} = 2 E' - E^n
 *  5. v^{n+1} from E' and B^{n+1/2} at x^{n+1/2}, then x^{n+3/2} = x^{n+1/2} + dt v^{n+1}
 *  6. the electrons are shifted to restore Gauss's law (GaussShift)
 *
 * The particles only see F E' and F B, in the push and in alpha, and the transpose of F is applied
 * to all they deposit: Jhat, and M which is in fact F^T M F. Faraday, Ampere and the diagnostics
 * use the fields without F.
 *
 * Total energy is conserved to the tolerance of the second solve, for any time step: the particles
 * are pushed with the matrix, the rotation and the field of that solve. The first solve only
 * chooses the field they rotate in. Rotating in B^n instead needs one solve, but light waves going
 * against a flow then grow, whatever the cell size.
 *
 * On a level of uniform cells the areas that make the operator symmetric (but for the rotation)
 * are all equal: dividing by them, as above, is the scaling the solver needs.
 *
 * Nodes shared by patches: the border sums add in the same order on every patch, and the solver
 * works on all the copies with the same numbers, so they stay bitwise equal.
 *
 * Order 1 only.
 *
 * Several levels are advanced together, with one time step, by the call of advanceLevel for the
 * finest one. The equation of E is then solved over all of them at once: CompositeStep does 1.
 * to 4. A particle is on one level only, the finest where it is, and only sees the fields of that
 * level; one that crosses a border changes level, whole (ParticleTransfer). It may cross one cell
 * of its own level per step, so the finest cells set the limit. Near the border of its level it
 * reads the filtered field of the coarser one, blended in its own (FilterBridge).
 */
template<typename FKModel, typename AMR_Types>
class SolverEcsim : public ISolver<AMR_Types>
{
private:
    static constexpr auto dimension    = FKModel::dimension;
    static constexpr auto interp_order = FKModel::interp_order;

    using Electromag       = FKModel::electromag_type;
    using VecField         = FKModel::vecfield_type;
    using Ions             = FKModel::ions_type;
    using GridLayout       = FKModel::gridlayout_type;
    using IPhysicalModel_t = IPhysicalModel<AMR_Types>;
    using IMessenger       = amr::IMessenger<IPhysicalModel_t>;
    using Messenger        = amr::HybridMessenger<FKModel>;
    using Faraday_t        = FaradayLevelTransformer<FKModel>;
    using MassMatrix_t     = core::MassMatrix<GridLayout>;
    using Filter_t         = core::EcsimFilter<GridLayout>;
    using Vector           = std::vector<double>;
    using Clock            = std::chrono::steady_clock;

public:
    using patch_t     = AMR_Types::patch_t;
    using level_t     = AMR_Types::level_t;
    using hierarchy_t = AMR_Types::hierarchy_t;

    // the updater only gives the boxes their particle selectors
    using Boxings_t = ParticleLevelBoxings<core::IonUpdater<Ions, Electromag, GridLayout>,
                                           GridLayout, AMR_Types>;


    explicit SolverEcsim(PHARE::initializer::PHAREDict const& dict)
        : ISolver<AMR_Types>{"FKEcsim"}
        , dt_{dict["time_step"]["value"].template to<double>()}
        , options_{dict["ecsim"]}
        , filter_{options_.filter, options_.filterBlend}
        , poison_{options_.poisonGhosts}
        , gmres_{options_.restart, options_.maxIterations}
        , shift_{options_.shiftPasses, options_.shiftIterations, filter_, poison_}
    {
    }

    ~SolverEcsim() override = default;


    std::string modelName() const override { return FKModel::model_name; }

    void fillMessengerInfo(std::unique_ptr<amr::IMessengerInfo> const& info) const override
    {
        auto& fkInfo = dynamic_cast<amr::HybridMessengerInfo&>(*info);

        fkInfo.ghostElectric.emplace_back(electromagHalf_.E.name());
        fkInfo.ghostElectric.emplace_back(krylovE_.name());
        fkInfo.ghostMagnetic.emplace_back(electromagHalf_.B.name());
        fkInfo.sumBorderCurrents.emplace_back(massE_.name());
        shift_.fillMessengerInfo(fkInfo);

        // the messenger asks for the fields of a reflux, never done on one level
        fkInfo.refluxElectric  = electromagHalf_.E.name();
        fkInfo.fluxSumElectric = electromagHalf_.E.name();
    }

    void registerResources(IPhysicalModel_t& model) override
    {
        auto& rm = *dynamic_cast<FKModel&>(model).resourcesManager;
        rm.registerResources(electromagHalf_);
        rm.registerResources(filtered_);
        rm.registerResources(krylovE_);
        rm.registerResources(curlE_);
        rm.registerResources(massE_);
        rm.registerResources(shift_);
    }

    void allocate(IPhysicalModel_t& model, patch_t& patch, double const allocateTime) const override
    {
        auto& rm = *dynamic_cast<FKModel&>(model).resourcesManager;
        rm.allocate(electromagHalf_, patch, allocateTime);
        rm.allocate(filtered_, patch, allocateTime);
        rm.allocate(krylovE_, patch, allocateTime);
        rm.allocate(curlE_, patch, allocateTime);
        rm.allocate(massE_, patch, allocateTime);
        rm.allocate(shift_, patch, allocateTime);
    }

    void prepareStep(IPhysicalModel_t& /*model*/, level_t& /*level*/,
                     double const /*currentTime*/) override
    {
    }

    void resetFluxSum(IPhysicalModel_t& /*model*/, level_t& /*level*/) override {}

    void accumulateFluxSum(IPhysicalModel_t& /*model*/, level_t& /*level*/,
                           double const /*coef*/) override
    {
        throw std::runtime_error("SolverEcsim: refinement is not supported");
    }

    void reflux(IPhysicalModel_t& /*model*/, level_t& /*level*/, IMessenger& /*messenger*/,
                double const /*time*/) override
    {
        throw std::runtime_error("SolverEcsim: refinement is not supported");
    }

    double computeStableDt(IPhysicalModel_t& /*model*/, level_t& /*level*/,
                           CFLNumbers const& /*cflNumbers*/) override
    {
        throw std::runtime_error("SolverEcsim: adaptive time stepping is not supported");
    }

    void advanceLevel(hierarchy_t const& hierarchy, int const levelNumber, IPhysicalModel_t& model,
                      IMessenger& fromCoarserMessenger, double const currentTime,
                      double const newTime) override;

    void onRegrid() override
    {
        boxings_.clear();
        patches_.reset();
        composite_.reset();
    }

    bool advancesAllLevels() const override { return true; }

    // The particles of the refined levels wait on level 0, the only one that stays
    void beforeLevelChange(hierarchy_t const& /*hierarchy*/, IPhysicalModel_t& /*model*/) override
    {
        if (!composite_) // done, or no step yet
            return;
        timed_(regrid, [&] {
            waiting_.takeDown(composite_->levels, composite_->particles);
            composite_.reset();
        });
    }

    // E and B were given to each level on its own: average them on the coarse samples that finer
    // levels cover, fill the borders and the ghosts of these. Then give the particles, all loaded
    // on level 0 at the start, to the finest level where they are
    void onNewLevels(hierarchy_t const& hierarchy, int const nbrLevels, IPhysicalModel_t& model,
                     double const time) override
    {
        auto& fkModel = dynamic_cast<FKModel&>(model);
        timed_(regrid, [&] {
            bool const isNew = setupComposite_(hierarchy, nbrLevels, fkModel);
            composite_->step.complete(composite_->fields);
            if (isNew and composite_->hasParticles)
                computeMomentsOfAllLevels_(hierarchy, fkModel, dt_, time);
        });
    }


    NO_DISCARD auto getCompileTimeResourcesViewList()
    {
        return std::forward_as_tuple(electromagHalf_, filtered_, krylovE_, curlE_, massE_, shift_);
    }

    NO_DISCARD auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(electromagHalf_, filtered_, krylovE_, curlE_, massE_, shift_);
    }


private:
    // the time in filter is also counted in the part that uses it
    enum Part { deposit, solve, push, shift, moments, filter, regrid, nbrParts };
    static constexpr std::array<char const*, nbrParts> partNames{
        "deposit", "solve", "push", "shift", "moments", "filter", "regrid"};

    struct Counters
    {
        std::size_t steps = 0, firstIterations = 0, iterations = 0, exchanges = 0;
        std::array<double, nbrParts> seconds{};
        double largestMove    = 0; // of a particle in a step, in cells, since the last report
        std::size_t transfers = 0, shiftIterations = 0; // over all levels
    };

    using MassOfLevel = std::unordered_map<std::string, MassMatrix_t>; // by patch id

    // what depends on the patches of the level
    struct PatchData
    {
        std::weak_ptr<level_t> level;
        MassOfLevel mass;
        core::WeightedDot dot;
    };

    // what the step over all levels needs, for a given hierarchy
    struct Composite
    {
        using Step      = amr::fk::CompositeStep<dimension>;
        using Gauss     = amr::fk::CompositeGauss<dimension>;
        using Bridge    = amr::fk::FilterBridge<dimension>;
        using Views     = Step::Views;
        using Particles = Ions::particle_array_type;

        // widths: of the fills of what the particles read
        Composite(amr::fk::CompositeLevels<dimension> levels_, Step::Fields fields_,
                  std::array<double, dimension> const& meshSize, Step::Operator::Work const& work_,
                  Step::Fields const& half_, Step::Fields const& filtered_,
                  Gauss::Arrays const& gaussArrays, Views moments_,
                  amr::fk::FillWidths const widths)
            : levels{std::move(levels_)}
            , fields{std::move(fields_)}
            , work{work_}
            , half{half_}
            , filtered{filtered_}
            , charge{gaussArrays.charge}
            , step{levels, typename Step::Operator{levels, meshSize, work, widths}, half,
                   sumOverRanks, widths}
            , gauss{levels, meshSize, gaussArrays, sumOverRanks, maxOverRanks, widths}
            , moments{std::move(moments_)}
            , completeMoments{levels, nbrMoments_(moments)}
            , transfer{levels}
        {
        }
        Composite(Composite const&) = delete; // step refers to levels

        std::vector<std::weak_ptr<level_t>> hierarchy;
        amr::fk::CompositeLevels<dimension> const levels;
        Step::Fields fields; // of the model
        Step::Operator::Work work;
        Step::Fields half, filtered;
        Views charge;
        Step step;
        Gauss gauss;
        Views moments; // density and flux of each population
        amr::fk::CompositeMoments<dimension> completeMoments;
        amr::fk::ParticleTransfer<dimension> transfer;

        struct Bridges
        {
            Bridge E, B, charge;
        };
        std::unique_ptr<Bridges> bridges; // none: F alone on each level

        std::vector<MassOfLevel> mass;
        std::vector<std::vector<std::vector<Particles*>>> particles; // [population][level][patch]
        bool hasParticles = false; // on any rank: their number does not change

    private:
        // a rank may have no patch of some levels, or of any
        static std::size_t nbrMoments_(Views const& moments)
        {
            std::size_t n = 0;
            for (auto const& level : moments)
                for (auto const& patch : level)
                    n = patch.size();
            return static_cast<std::size_t>(maxOverRanks(static_cast<double>(n)));
        }
    };


    auto& massOf_(patch_t const& patch)
    {
        auto& mass = composite_ ? composite_->mass[patch.getPatchLevelNumber()] : patches_->mass;
        return mass.at(amr::to_string(patch.getGlobalId()));
    }

    static MassOfLevel massOfLevel_(level_t const& level)
    {
        MassOfLevel mass;
        for (auto& patch : level)
            mass.emplace(amr::to_string(patch->getGlobalId()),
                         MassMatrix_t{amr::layoutFromPatch<GridLayout>(*patch)});
        return mass;
    }

    void setupPatches_(std::shared_ptr<level_t> const& level, FKModel& model, Messenger& messenger,
                       double const time);

    // for the first levels of the hierarchy. false if it was made for these already
    bool setupComposite_(hierarchy_t const& hierarchy, int const nbrLevels, FKModel& model);

    // of the new levels, from level 0
    void takeParticlesUp_();

    // 1. to 4.
    void advanceFields_(level_t& level, FKModel& model, Messenger& messenger, double const dt,
                        double const currentTime, double const newTime);
    void advanceFieldsOfAllLevels_(hierarchy_t const& hierarchy, FKModel& model, double const dt,
                                   double const newTime);

    // 1. to 6. over all the levels, at least one
    void advanceAllLevels_(hierarchy_t const& hierarchy, FKModel& model, double const dt,
                           double const newTime);

    // each particle to the patch that holds it, on the finest level there
    void transferParticles_()
    {
        for (auto const& ofPopulation : composite_->particles)
        {
            composite_->transfer(ofPopulation);
            ++counters_.transfers;
        }
    }

    void computeMomentsOfAllLevels_(hierarchy_t const& hierarchy, FKModel& model, double const dt,
                                    double const time);

    // those of composite_
    void forEachLevel_(hierarchy_t const& hierarchy, auto&& fn) const
    {
        for (std::size_t l = 0; l < composite_->levels.size(); ++l)
            fn(*hierarchy.getPatchLevel(static_cast<int>(l)));
    }

    // Jhat in J and the mass matrix of each patch, from the B the particles read. J is still to go
    // through the transpose of F
    void depositOnPatches_(level_t& level, FKModel& model, VecField& seenB, VecField& J,
                           double const dt);

    void deposit_(level_t& level, FKModel& model, Messenger& messenger, VecField& B,
                  double const dt, double const time);

    void applyOperator_(level_t& level, FKModel& model, Messenger& messenger, Vector const& in,
                        Vector& out, double const dt, double const time);

    std::size_t solve_(level_t& level, FKModel& model, Messenger& messenger, double const tolerance,
                       double const dt, double const time);

    // values to E, and its ghosts, of which `read` layers will be
    void setE_(VecField& E, Vector const& values, level_t& level, FKModel& model,
               Messenger& messenger, double const time, int const read);

    // the field the particles read: `field` itself without filter, else F field in `filtered`,
    // which particles can read on the nodes they reach
    VecField& seenByParticles_(VecField& field, VecField& filtered, level_t& level, FKModel& model);

    // F^T of what the particles of each patch deposited, before the sum on borders
    void filterDeposit_(VecField& deposited, level_t& level, FKModel& model);

    // the same over all the levels, bridged at their borders. The views are those of the fields
    using Views = Composite::Views;
    VecField& seenOnAllLevels_(hierarchy_t const& hierarchy, FKModel& model, VecField& field,
                               VecField& filtered, Composite::Bridge Composite::Bridges::* bridge,
                               Views const& views, Views const& filteredViews);
    void filterDepositOfAllLevels_(hierarchy_t const& hierarchy, FKModel& model);
    void depositChargeOfAllLevels_(hierarchy_t const& hierarchy, FKModel& model, double const dt);

    void push_(patch_t const& patch, auto& pop, Electromag const& em, double const c,
               double const dt);

    void fillB_(VecField& B, level_t& level, FKModel& model, Messenger& messenger,
                double const time);

    void timed_(Part const part, auto&& fn)
    {
        auto const start = Clock::now();
        fn();
        counters_.seconds[part] += std::chrono::duration<double>(Clock::now() - start).count();
    }

    void report_(hierarchy_t const& hierarchy, FKModel& model, double const dt);


    double dt_;
    EcsimOptions options_;
    Filter_t filter_;
    GhostPoison poison_;

    Electromag electromagHalf_{"EcsimHalf"}; // E' and the B the particles rotate in, before F
    Electromag filtered_{"EcsimFiltered"};   // F of them, not used without filter
    VecField krylovE_{"ecsim_krylov_E", core::HybridQuantity::Vector::E};
    VecField curlE_{"ecsim_curl_E", core::HybridQuantity::Vector::B};
    VecField massE_{"ecsim_mass_E", core::HybridQuantity::Vector::J};

    core::Gmres gmres_;
    GaussShift<FKModel> shift_;
    Boxings_t boxings_;
    std::optional<PatchData> patches_;
    std::unique_ptr<Composite> composite_;
    amr::fk::ParticleRegrid<dimension> waiting_; // during a regrid
    std::optional<double> nbrParticles_;         // over all the ranks, it never changes

    Vector oldE_, eHalf_, source_, rhs_; // source_: the right hand side without Jhat
    Counters counters_;
};



template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::setupPatches_(std::shared_ptr<level_t> const& level,
                                                    FKModel& model, Messenger& messenger,
                                                    double const time)
{
    if (patches_ and patches_->level.lock() == level)
        return;

    auto& rm = *model.resourcesManager;
    patches_ = PatchData{level, massOfLevel_(*level), core::WeightedDot{}};

    LevelVector<GridLayout, std::decay_t<decltype(rm)>, level_t> const vectors{rm, *level};
    patches_->dot = vectors.scalarProduct(
        massE_, [&](auto& v) { messenger.fillCurrentBorders(v, *level, time); });
    shift_.reset();
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::takeParticlesUp_()
{
    waiting_.putBack(composite_->levels, composite_->particles);
    for (std::size_t l = 1; l < composite_->levels.size(); ++l) // up by one level at a time
        transferParticles_();

    std::array<double, 1> total{0.};
    for (auto const& ofPopulation : composite_->particles)
        for (auto const& ofLevel : ofPopulation)
            for (auto const* particles : ofLevel)
                total[0] += static_cast<double>(particles->size());
    sumOverRanks(total);
    if (nbrParticles_.value_or(total[0]) != total[0])
        throw std::runtime_error("SolverEcsim: " + std::to_string(total[0])
                                 + " particles after a change of levels, "
                                 + std::to_string(*nbrParticles_) + " before");
    nbrParticles_            = total[0];
    composite_->hasParticles = total[0] > 0.;
}


template<typename FKModel, typename AMR_Types>
bool SolverEcsim<FKModel, AMR_Types>::setupComposite_(hierarchy_t const& hierarchy,
                                                      int const levelsToAdvance, FKModel& model)
{
    auto const nbrLevels = static_cast<std::size_t>(levelsToAdvance);
    auto const isCurrent = [&] {
        if (!composite_ or composite_->hierarchy.size() != nbrLevels)
            return false;
        for (std::size_t l = 0; l < nbrLevels; ++l)
            if (composite_->hierarchy[l].lock() != hierarchy.getPatchLevel(static_cast<int>(l)))
                return false;
        return true;
    };
    // MPI collective: SAMRAI replaces a level on all ranks at once
    if (isCurrent())
        return false;

    using Step     = amr::fk::CompositeStep<dimension>;
    using Quantity = amr::fk::Quantity;

    composite_.reset();
    auto levels = amr::fk::compositeLevelsOf<dimension>(
        hierarchy, hierarchy.getPatchLevel(levelsToAdvance - 1));
    auto const viewsOf = [&](auto& resource, Quantity const quantity) {
        typename Step::Views views;
        for (std::size_t l = 0; l < nbrLevels; ++l)
            views.push_back(amr::fk::levelViews<GridLayout>(
                levels, l, *hierarchy.getPatchLevel(static_cast<int>(l)), *model.resourcesManager,
                resource, quantity));
        return views;
    };
    // Coarse samples too deep under a finer level for any particle are never filled, but the mass
    // matrices multiply them by 0: they must be finite
    for (int l = 0; l < levelsToAdvance; ++l)
        for (auto& patch : model.resourcesManager->enumerate(
                 *hierarchy.getPatchLevel(l), electromagHalf_, krylovE_, massE_, filtered_, shift_))
            for (auto* field : {&electromagHalf_.E, &electromagHalf_.B, &krylovE_, &massE_,
                                &filtered_.E, &filtered_.B, &shift_.displacement()})
                field->zero();

    auto const fieldsOf = [&](Electromag& em) {
        return typename Step::Fields{viewsOf(em.E, Quantity::electric),
                                     viewsOf(em.B, Quantity::magnetic)};
    };
    typename Step::Fields const fields = fieldsOf(model.state.electromag);
    typename Step::Fields const half   = fieldsOf(electromagHalf_);
    typename Step::Fields const seen   = fieldsOf(filtered_);
    typename Step::Operator::Work const work{viewsOf(krylovE_, Quantity::electric),
                                             viewsOf(massE_, Quantity::electric)};

    std::array<double, dimension> meshSize;
    auto const geometry = std::dynamic_pointer_cast<SAMRAI::geom::CartesianGridGeometry>(
        hierarchy.getGridGeometry());
    std::copy_n(geometry->getDx(), dimension, meshSize.begin());

    typename Composite::Gauss::Arrays const gauss{
        viewsOf(shift_.charge(), Quantity::node), viewsOf(shift_.electronCharge(), Quantity::node),
        viewsOf(shift_.psi(), Quantity::node), viewsOf(shift_.displacement(), Quantity::electric)};

    auto& ions = model.state.ions;
    typename Step::Views moments;
    std::vector<std::vector<std::vector<typename Composite::Particles*>>> particles(ions.size());
    for (std::size_t l = 0; l < nbrLevels; ++l)
    {
        auto const nbrPatches = levels[l].local.size();
        auto& onLevel         = moments.emplace_back(nbrPatches);
        for (auto& ofPopulation : particles)
            ofPopulation.emplace_back(nbrPatches);
        amr::fk::forEachLocalPatch(
            levels, l, *hierarchy.getPatchLevel(static_cast<int>(l)), *model.resourcesManager,
            [&](auto const i, auto const&) {
                auto const& box = levels[l].patches[levels[l].local[i]].box;
                auto const add  = [&](auto& field) {
                    onLevel[i].push_back(
                        amr::fk::viewOf<GridLayout>(field, box, Quantity::node, 0));
                };
                for (std::size_t p = 0; p < ions.size(); ++p)
                {
                    auto& pop = ions[p];
                    add(pop.particleDensity());
                    for (auto& component : pop.flux())
                        add(component);
                    particles[p][l][i] = &pop.domainParticles();
                }
            },
            ions);
    }

    bool const isBridged = options_.filterBridge > 0 and nbrLevels > 1;
    amr::fk::FillWidths widths;
    if (isBridged)
        widths.strip = Composite::Bridge::strip(options_.filterBridge);
    composite_ = std::make_unique<Composite>(std::move(levels), fields, meshSize, work, half, seen,
                                             gauss, std::move(moments), widths);
    if (isBridged)
    {
        auto const bridge = [&](Quantity const quantity) {
            return typename Composite::Bridge{composite_->levels, quantity, filter_.weights(),
                                              options_.filterBridge, meshSize};
        };
        composite_->bridges.reset(new typename Composite::Bridges{
            bridge(Quantity::electric), bridge(Quantity::magnetic), bridge(Quantity::node)});
    }
    composite_->particles = std::move(particles);
    for (std::size_t l = 0; l < nbrLevels; ++l)
    {
        auto const level = hierarchy.getPatchLevel(static_cast<int>(l));
        composite_->hierarchy.push_back(level);
        composite_->mass.push_back(massOfLevel_(*level));
    }
    takeParticlesUp_();
    return true;
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::deposit_(level_t& level, FKModel& model, Messenger& messenger,
                                               VecField& B, double const dt, double const time)
{
    auto& J = model.state.J;
    depositOnPatches_(level, model, seenByParticles_(B, filtered_.B, level, model), J, dt);
    filterDeposit_(J, level, model);

    TimeSetter{level, model, time}(J);
    messenger.fillCurrentBorders(J, level, time);
    ++counters_.exchanges;
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::depositOnPatches_(level_t& level, FKModel& model,
                                                        VecField& seenB, VecField& J,
                                                        double const dt)
{
    for (auto& patch : model.resourcesManager->enumerate(level, J))
    {
        J.zero();
        massOf_(*patch).zero();
    }

    forEachFKPopulation(
        level, model, "SolverEcsim::deposit",
        [&](auto const& patch, auto const& pop) {
            massOf_(patch).accumulate(pop.domainParticles(),
                                      amr::layoutFromPatch<GridLayout>(patch), seenB, J,
                                      pop.charge(), 0.5 * pop.charge() * dt / pop.mass());
        },
        seenB, J);
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::applyOperator_(level_t& level, FKModel& model,
                                                     Messenger& messenger, Vector const& in,
                                                     Vector& out, double const dt,
                                                     double const time)
{
    auto& rm = *model.resourcesManager;
    setE_(krylovE_, in, level, model, messenger, time, filter_.ghosts());
    auto& seenE = seenByParticles_(krylovE_, filtered_.E, level, model);

    core::Point<std::uint32_t, dimension> one;
    for (std::size_t d = 0; d < dimension; ++d)
        one[d] = 1;

    for (auto& patch : rm.enumerate(level, krylovE_, seenE, curlE_, massE_))
    {
        auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
        auto const curlOf = core::curl(layout, krylovE_);
        auto const set    = [&](auto& field, auto const& component) {
            layout.evalOnBiggerBox(
                field, one, [&](auto const&... ijk) { field(ijk...) = component({ijk...}); });
        };
        set(curlE_[0], curlOf.x);
        set(curlE_[1], curlOf.y);
        set(curlE_[2], curlOf.z);

        massOf_(*patch).apply(seenE, massE_);
    }
    filterDeposit_(massE_, level, model);
    messenger.fillCurrentBorders(massE_, level, time);
    ++counters_.exchanges;

    auto const massCoef = 0.5 * dt * model.c2();
    auto const curlCoef = 0.5 * dt * massCoef;
    std::size_t i       = 0;
    for (auto& patch : rm.enumerate(level, curlE_, massE_))
    {
        auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
        auto const curlOf = core::curl(layout, curlE_);
        auto const set    = [&](auto& mass, auto const& component) {
            layout.evalOnBox(mass, [&](auto const&... ijk) {
                double const sum = curlCoef * component({ijk...}) + massCoef * mass(ijk...);
                out[i]           = in[i] + sum;
                ++i;
            });
        };
        set(massE_[0], curlOf.x);
        set(massE_[1], curlOf.y);
        set(massE_[2], curlOf.z);
    }
}


// from the first guess in eHalf_, and leaves the solution there
template<typename FKModel, typename AMR_Types>
std::size_t SolverEcsim<FKModel, AMR_Types>::solve_(level_t& level, FKModel& model,
                                                    Messenger& messenger, double const tolerance,
                                                    double const dt, double const time)
{
    auto& rm = *model.resourcesManager;
    LevelVector<GridLayout, std::decay_t<decltype(rm)>, level_t> const vectors{rm, level};

    vectors.toVector(model.state.J, rhs_);
    auto const coef = -0.5 * dt * model.c2();
    for (std::size_t i = 0; i < rhs_.size(); ++i)
        rhs_[i] = source_[i] + coef * rhs_[i];

    TimeSetter{level, model, time}(massE_);
    auto const report = gmres_.solve(
        [&](Vector const& in, Vector& out) {
            applyOperator_(level, model, messenger, in, out, dt, time);
        },
        patches_->dot, rhs_, eHalf_, tolerance);

    if (!report.converged)
        throw std::runtime_error("SolverEcsim: no convergence in "
                                 + std::to_string(report.iterations) + " iterations, residual "
                                 + std::to_string(report.residual / tolerance)
                                 + " times the tolerance");
    return report.iterations;
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::setE_(VecField& E, Vector const& values, level_t& level,
                                            FKModel& model, Messenger& messenger, double const time,
                                            int const read)
{
    auto& rm = *model.resourcesManager;
    LevelVector<GridLayout, std::decay_t<decltype(rm)>, level_t> const vectors{rm, level};
    vectors.toFields(values, E);
    TimeSetter{level, model, time}(E);
    messenger.fillElectricGhosts(E, level, time);
    ++counters_.exchanges;
    poison_(level, model, E, read);
}


template<typename FKModel, typename AMR_Types>
SolverEcsim<FKModel, AMR_Types>::VecField&
SolverEcsim<FKModel, AMR_Types>::seenByParticles_(VecField& field, VecField& filtered,
                                                  level_t& level, FKModel& model)
{
    if (!filter_.active())
        return field;

    timed_(filter, [&] {
        for (auto& patch : model.resourcesManager->enumerate(level, field, filtered))
            filter_.apply(amr::layoutFromPatch<GridLayout>(*patch), field, filtered);
    });
    poison_(level, model, filtered, Filter_t::particleReach);
    return filtered;
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::filterDeposit_(VecField& deposited, level_t& level,
                                                     FKModel& model)
{
    if (!filter_.active())
        return;

    timed_(filter, [&] {
        for (auto& patch : model.resourcesManager->enumerate(level, deposited))
            filter_.transpose(amr::layoutFromPatch<GridLayout>(*patch), deposited);
    });
}


template<typename FKModel, typename AMR_Types>
SolverEcsim<FKModel, AMR_Types>::VecField& SolverEcsim<FKModel, AMR_Types>::seenOnAllLevels_(
    hierarchy_t const& hierarchy, FKModel& model, VecField& field, VecField& filtered,
    Composite::Bridge Composite::Bridges::* bridge, Views const& views, Views const& filteredViews)
{
    auto const filterLevel = [&](std::size_t const l) {
        seenByParticles_(field, filtered, *hierarchy.getPatchLevel(static_cast<int>(l)), model);
    };
    if (composite_->bridges)
        ((*composite_->bridges).*bridge).apply(views, filteredViews, filterLevel);
    else
        for (std::size_t l = 0; l < composite_->levels.size(); ++l)
            filterLevel(l);
    return filter_.active() ? filtered : field;
}


// of massE_, the work array of the solve
template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::filterDepositOfAllLevels_(hierarchy_t const& hierarchy,
                                                                FKModel& model)
{
    if (composite_->bridges)
        composite_->bridges->E.transpose(composite_->work.J, [&](std::size_t const l) {
            filterDeposit_(massE_, *hierarchy.getPatchLevel(static_cast<int>(l)), model);
        });
    else
        forEachLevel_(hierarchy, [&](auto& level) { filterDeposit_(massE_, level, model); });
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::depositChargeOfAllLevels_(hierarchy_t const& hierarchy,
                                                                FKModel& model, double const dt)
{
    forEachLevel_(hierarchy, [&](auto& level) { shift_.depositOnPatches(level, model, dt); });
    if (composite_->bridges)
        composite_->bridges->charge.transpose(composite_->charge, [&](std::size_t const l) {
            shift_.filterCharge(*hierarchy.getPatchLevel(static_cast<int>(l)), model);
        });
    else
        forEachLevel_(hierarchy, [&](auto& level) { shift_.filterCharge(level, model); });
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::fillB_(VecField& B, level_t& level, FKModel& model,
                                             Messenger& messenger, double const time)
{
    TimeSetter{level, model, time}(B);
    messenger.fillMagneticGhosts(B, level, time);
    ++counters_.exchanges;
    poison_(level, model, B, filter_.ghosts());
}


// v^{n+1} and x^{n+3/2} of a population of a patch
template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::push_(patch_t const& patch, auto& pop, Electromag const& em,
                                            double const c, double const dt)
{
    auto const layout   = amr::layoutFromPatch<GridLayout>(patch);
    auto const meshSize = layout.meshSize();
    core::Interpolator<dimension, interp_order> interpolator;
    try
    {
        core::HalfStepLeapfrog<dimension>{meshSize, dt, maxFKDisplacement}(
            pop.domainParticles(), em, pop.charge(), pop.mass(), interpolator, layout);
    }
    catch (core::DictionaryException& ex)
    {
        auto const speed = std::abs(std::stod(ex["v"].template to<std::string>()));
        auto const cell  = meshSize[std::stoul(ex["direction"].template to<std::string>())];
        std::stringstream why;
        why << "a particle crosses a cell of level " << patch.getPatchLevelNumber()
            << " in one step: speed " << speed / c << " c, the limit is " << cell / (c * dt)
            << " c = c (cell / d_e) / (omega_pe dt). This particle needs a time "
            << "step below " << cell / speed << ", it is " << dt;
        throw ex("too fast", why.str());
    }

    if (options_.reportEvery)
        for (auto const& particle : pop.domainParticles())
            for (std::size_t d = 0; d < dimension; ++d)
                counters_.largestMove
                    = std::max(counters_.largestMove, std::abs(particle.v[d]) * dt / meshSize[d]);
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::advanceFields_(level_t& level, FKModel& model,
                                                     Messenger& messenger, double const dt,
                                                     double const currentTime, double const newTime)
{
    auto& rm            = *model.resourcesManager;
    auto& E             = model.state.electromag.E;
    auto& B             = model.state.electromag.B;
    auto const halfTime = 0.5 * (currentTime + newTime);

    poison_(level, model, B, filter_.ghosts());

    LevelVector<GridLayout, std::decay_t<decltype(rm)>, level_t> const vectors{rm, level};

    // first guess of E': E^n. Extrapolating it with the previous steps saves no iteration
    vectors.toVector(E, oldE_);
    eHalf_ = oldE_;

    // E^n + (c^2 dt / 2) curl B^n
    source_.clear();
    auto const curlCoef = 0.5 * dt * model.c2();
    for (auto& patch : rm.enumerate(level, E, B))
    {
        auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
        auto const curlB  = core::curl(layout, B);
        auto const add    = [&](auto& field, auto const& component) {
            layout.evalOnBox(field, [&](auto const&... ijk) {
                source_.push_back(field(ijk...) + curlCoef * component({ijk...}));
            });
        };
        add(E[0], curlB.x);
        add(E[1], curlB.y);
        add(E[2], curlB.z);
    }

    // 1. and 2. the B the particles rotate in
    if (options_.rotateInHalfStepB)
    {
        timed_(deposit, [&] { deposit_(level, model, messenger, B, dt, halfTime); });
        timed_(solve, [&] {
            counters_.firstIterations
                += solve_(level, model, messenger, options_.firstTolerance, dt, halfTime);
            setE_(electromagHalf_.E, eHalf_, level, model, messenger, halfTime, /*read=*/1);
            auto const halfDt = 0.5 * dt;
            Faraday_t{level, model}(B, electromagHalf_.E, electromagHalf_.B, halfDt);
            fillB_(electromagHalf_.B, level, model, messenger, halfTime);
        });
    }
    else
    {
        for (auto& patch : rm.enumerate(level, B, electromagHalf_))
            electromagHalf_.B.copyData(B);
    }

    // 3. E'
    timed_(deposit, [&] { deposit_(level, model, messenger, electromagHalf_.B, dt, halfTime); });
    timed_(solve, [&] {
        counters_.iterations += solve_(level, model, messenger, options_.tolerance, dt, halfTime);
        setE_(electromagHalf_.E, eHalf_, level, model, messenger, halfTime, filter_.ghosts());

        // 4. fields at n+1
        Faraday_t{level, model}(B, electromagHalf_.E, B, dt);
        fillB_(B, level, model, messenger, newTime);

        for (std::size_t i = 0; i < oldE_.size(); ++i)
            oldE_[i] = 2. * eHalf_[i] - oldE_[i];
        setE_(E, oldE_, level, model, messenger, newTime, /*read=*/1);
    });
}


// ghosts and borders are filled by CompositeStep, not by the messenger
template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::advanceFieldsOfAllLevels_(hierarchy_t const& hierarchy,
                                                                FKModel& model, double const dt,
                                                                double const newTime)
{
    amr::fk::Plasma plasma;
    if (composite_->hasParticles)
        plasma
            = {[&] {
                   timed_(deposit, [&] {
                       auto& seenB = seenOnAllLevels_(hierarchy, model, electromagHalf_.B,
                                                      filtered_.B, &Composite::Bridges::B,
                                                      composite_->half.B, composite_->filtered.B);
                       forEachLevel_(hierarchy, [&](auto& level) {
                           depositOnPatches_(level, model, seenB, massE_, dt);
                       });
                       filterDepositOfAllLevels_(hierarchy, model);
                   });
               },
               [&] {
                   auto& seenE = seenOnAllLevels_(hierarchy, model, krylovE_, filtered_.E,
                                                  &Composite::Bridges::E, composite_->work.E,
                                                  composite_->filtered.E);
                   forEachLevel_(hierarchy, [&](auto& level) {
                       for (auto& patch : model.resourcesManager->enumerate(level, seenE, massE_))
                           massOf_(*patch).apply(seenE, massE_);
                   });
                   filterDepositOfAllLevels_(hierarchy, model);
               }};

    timed_(solve, [&] { // with the deposits, also counted on their own
        auto const iterations
            = composite_->step(composite_->fields,
                               {dt, model.c2(), options_.tolerance, options_.firstTolerance,
                                options_.rotateInHalfStepB},
                               plasma, gmres_);
        counters_.firstIterations += iterations.first;
        counters_.iterations += iterations.second;
    });

    forEachLevel_(hierarchy,
                  [&](auto& level) { TimeSetter{level, model, newTime}(model.state.electromag); });
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::computeMomentsOfAllLevels_(hierarchy_t const& hierarchy,
                                                                 FKModel& model, double const dt,
                                                                 double const time)
{
    forEachLevel_(hierarchy, [&](auto& level) { depositFKMoments(level, model, dt); });
    composite_->completeMoments(composite_->moments);
    forEachLevel_(hierarchy, [&](auto& level) {
        TimeSetter{level, model, time}(model.state.ions);
        sumFKMoments(level, model);
    });
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::advanceAllLevels_(hierarchy_t const& hierarchy,
                                                        FKModel& model, double const dt,
                                                        double const newTime)
{
    setupComposite_(hierarchy, hierarchy.getNumberOfLevels(), model);
    advanceFieldsOfAllLevels_(hierarchy, model, dt, newTime);
    if (!composite_->hasParticles)
        return;

    timed_(push, [&] {
        auto& seen   = filter_.active() ? filtered_ : electromagHalf_;
        auto const c = std::sqrt(model.c2());
        // filtered_.B is up to date since the last deposit
        seenOnAllLevels_(hierarchy, model, electromagHalf_.E, filtered_.E, &Composite::Bridges::E,
                         composite_->half.E, composite_->filtered.E);
        forEachLevel_(hierarchy, [&](auto& level) {
            forEachFKPopulation(
                level, model, "SolverEcsim::push",
                [&](auto const& patch, auto& pop) { push_(patch, pop, seen, c, dt); }, seen);
        });
        transferParticles_();
    });

    // the owner of a particle, from its new position, gives and reads the charge half a step back
    timed_(shift, [&] {
        for (std::size_t pass = 0; pass < shift_.passes(); ++pass)
        {
            depositChargeOfAllLevels_(hierarchy, model, dt);
            counters_.shiftIterations
                += composite_->gauss(composite_->fields.E, model.c2(), shift_.iterations());
            forEachLevel_(hierarchy, [&](auto& level) {
                forEachFKPopulation(
                    level, model, "SolverEcsim::shift",
                    [&](auto const& patch, auto& pop) { shift_.displaceElectrons(patch, pop, dt); },
                    shift_);
            });
            transferParticles_();
        }
    });

    timed_(moments, [&] { computeMomentsOfAllLevels_(hierarchy, model, dt, newTime); });
}


template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::advanceLevel(hierarchy_t const& hierarchy,
                                                   int const levelNumber,
                                                   IPhysicalModel_t& level_model,
                                                   IMessenger& fromCoarserMessenger,
                                                   double const currentTime, double const newTime)
{
    PHARE_LOG_SCOPE(1, "SolverEcsim::advanceLevel");

    // the call for the finest level advances all of them
    if (levelNumber != hierarchy.getFinestLevelNumber())
        return;

    auto& model   = dynamic_cast<FKModel&>(level_model);
    auto const dt = newTime - currentTime;

    if (levelNumber > 0 or options_.composite)
        advanceAllLevels_(hierarchy, model, dt, newTime);
    else
    {
        auto& messenger   = dynamic_cast<Messenger&>(fromCoarserMessenger);
        auto& level       = boxings_.setup_level(hierarchy, levelNumber);
        auto const& boxes = boxings_[levelNumber].patches;

        setupPatches_(hierarchy.getPatchLevel(levelNumber), model, messenger, currentTime);
        advanceFields_(level, model, messenger, dt, currentTime, newTime);

        // 5. particles
        timed_(push, [&] {
            // filtered_.B is up to date since the last deposit
            seenByParticles_(electromagHalf_.E, filtered_.E, level, model);
            auto& seen   = filter_.active() ? filtered_ : electromagHalf_;
            auto const c = std::sqrt(model.c2());
            moveFKParticles(
                level, model, messenger, boxes, newTime,
                [&](auto const& patch, auto& pop) { push_(patch, pop, seen, c, dt); }, seen);
            ++counters_.exchanges;
        });

        // 6. Gauss's law
        timed_(shift, [&] { shift_(level, model, messenger, boxes, dt, newTime); });

        timed_(moments, [&] { computeFKMoments(level, model, messenger, dt, newTime); });
    }

    ++counters_.steps;
    if (options_.reportEvery and counters_.steps % options_.reportEvery == 0)
        report_(hierarchy, model, dt);
}


// totals since the start of the run, times of the slowest rank. largest_move: since the last report
template<typename FKModel, typename AMR_Types>
void SolverEcsim<FKModel, AMR_Types>::report_(hierarchy_t const& hierarchy, FKModel& model,
                                              double const dt)
{
    auto const c2         = model.c2();
    std::size_t massBytes = 0;
    auto const addBytes   = [&](MassOfLevel const& ofLevel) {
        for (auto const& [_, mass] : ofLevel)
            massBytes += mass.bytes();
    };
    if (patches_)
        addBytes(patches_->mass);
    if (composite_)
        std::ranges::for_each(composite_->mass, addBytes);
    std::array<double, 2> bytes{static_cast<double>(massBytes),
                                static_cast<double>(gmres_.bytes())};
    sumOverRanks(bytes);

    auto seconds = counters_.seconds;
    for (auto& s : seconds)
        s = maxOverRanks(s);
    auto const largestMove = maxOverRanks(counters_.largestMove);
    counters_.largestMove  = 0.;
    std::array<double, 1> limitedShifts{static_cast<double>(shift_.counters().limited)};
    sumOverRanks(limitedShifts);

    // over the volume of a cell of level 0
    std::array<double, 2> energies{0., 0.};
    double kinetic = 0.;
    std::vector<double> nbrParticles; // by level
    std::vector<double> gauss;        // rms: all nodes, then faces and corners of each border
    if (composite_)
    {
        depositChargeOfAllLevels_(hierarchy, model, dt);
        for (auto residual : composite_->gauss.squaredResiduals(composite_->fields.E, c2))
        {
            std::array<double, 2> sums{residual.sum, residual.nodes};
            sumOverRanks(sums);
            gauss.push_back(typename Composite::Gauss::SquaredResidual{sums[0], sums[1]}.rms());
        }

        energies = composite_->step.energies(composite_->fields);
        sumOverRanks(energies);
        forEachLevel_(hierarchy, [&](auto& level) {
            auto const volume = amr::fk::cellVolume<dimension>(level.getLevelNumber());
            auto& n           = nbrParticles.emplace_back(0.);
            for (auto& patch : model.resourcesManager->enumerate(level, model.state.ions))
                for (auto& pop : model.state.ions)
                    for (auto const& particle : pop.domainParticles())
                    {
                        ++n;
                        auto const& v = particle.v;
                        kinetic += 0.5 * pop.mass() * volume * particle.weight
                                   * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    }
        });
        sumOverRanks(nbrParticles);
        sumOverRanks({&kinetic, 1});
    }

    if (mpi::rank() != 0)
        return;

    auto const& shift = shift_.counters();
    // the counts of CompositeStep start again when the levels change
    std::size_t compositeExchanges = 0, gaussExchanges = 0, gaussReductions = 0,
                bridgeExchanges = 0;
    if (composite_)
    {
        compositeExchanges
            = composite_->step.solveCount().schedules + composite_->step.stepCount().schedules;
        gaussExchanges  = composite_->gauss.count().schedules;
        gaussReductions = composite_->gauss.reductions();
        if (auto const& bridges = composite_->bridges)
            bridgeExchanges = bridges->E.count().schedules + bridges->B.count().schedules
                              + bridges->charge.count().schedules;
    }
    std::cout << "ECSIM {\"steps\": " << counters_.steps
              << ", \"first_iterations\": " << counters_.firstIterations
              << ", \"iterations\": " << counters_.iterations
              << ", \"exchanges\": " << counters_.exchanges + compositeExchanges
              << ", \"reductions\": "
              << (composite_ ? composite_->step.reductions() : patches_->dot.reductions())
              << ", \"shift_iterations\": " << shift.iterations + counters_.shiftIterations
              << ", \"shift_exchanges\": " << shift.exchanges + gaussExchanges
              << ", \"shift_reductions\": " << shift.reductions + gaussReductions
              << ", \"mass_bytes\": " << bytes[0] << ", \"krylov_bytes\": " << bytes[1]
              << ", \"largest_move\": " << largestMove
              << ", \"limited_shifts\": " << limitedShifts[0];
    for (std::size_t p = 0; p < nbrParts; ++p)
        std::cout << ", \"" << partNames[p] << "_s\": " << seconds[p];
    if (composite_)
    {
        auto const precision = std::cout.precision(17);
        std::cout << ", \"solve_exchanges\": " << composite_->step.solveCount().schedules
                  << ", \"bridge_exchanges\": " << bridgeExchanges
                  << ", \"electric_energy\": " << energies[0] / c2
                  << ", \"magnetic_energy\": " << energies[1] << ", \"kinetic_energy\": " << kinetic
                  << ", \"moment_exchanges\": " << composite_->completeMoments.count().schedules
                  << ", \"particle_transfers\": " << counters_.transfers << ", \"particles\": [";
        for (std::size_t l = 0; l < nbrParticles.size(); ++l)
            std::cout << (l ? ", " : "") << nbrParticles[l];
        std::cout << "], \"gauss_residual\": [";
        for (std::size_t i = 0; i < gauss.size(); ++i)
            std::cout << (i ? ", " : "") << gauss[i];
        std::cout << "]";
        std::cout.precision(precision);
    }
    std::cout << "}" << std::endl;
}

} // namespace PHARE::solver


#endif
