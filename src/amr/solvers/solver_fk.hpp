#ifndef PHARE_SOLVER_FK_HPP
#define PHARE_SOLVER_FK_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "amr/solvers/solver.hpp"
#include "amr/messengers/hybrid_messenger_info.hpp"
#include "amr/physical_models/physical_model.hpp"

#include <memory>
#include <stdexcept>
#include <string>


namespace PHARE::solver
{
/**
 * @brief SolverFK is the solver of the fully kinetic model. It does not advance anything yet: a
 * run is built and initialized, its first step throws.
 */
template<typename FKModel, typename AMR_Types>
class SolverFK : public ISolver<AMR_Types>
{
    using Electromag       = FKModel::electromag_type;
    using IPhysicalModel_t = IPhysicalModel<AMR_Types>;
    using IMessenger       = amr::IMessenger<IPhysicalModel_t>;

    // E and B at half a step, the fields the particles are pushed with
    Electromag electromagHalf_{"EMHalf"};

public:
    using patch_t     = AMR_Types::patch_t;
    using level_t     = AMR_Types::level_t;
    using hierarchy_t = AMR_Types::hierarchy_t;


    explicit SolverFK(PHARE::initializer::PHAREDict const& /*dict*/)
        : ISolver<AMR_Types>{"FK"}
    {
    }

    ~SolverFK() override = default;


    std::string modelName() const override { return FKModel::model_name; }

    void fillMessengerInfo(std::unique_ptr<amr::IMessengerInfo> const& info) const override
    {
        auto& fkInfo = dynamic_cast<amr::HybridMessengerInfo&>(*info);

        fkInfo.ghostElectric.emplace_back(electromagHalf_.E.name());
        fkInfo.ghostMagnetic.emplace_back(electromagHalf_.B.name());

        // the messenger asks for the fields of a reflux, never done on one level
        fkInfo.refluxElectric  = electromagHalf_.E.name();
        fkInfo.fluxSumElectric = electromagHalf_.E.name();
    }

    void registerResources(IPhysicalModel_t& model) override
    {
        dynamic_cast<FKModel&>(model).resourcesManager->registerResources(electromagHalf_);
    }

    void allocate(IPhysicalModel_t& model, patch_t& patch, double const allocateTime) const override
    {
        dynamic_cast<FKModel&>(model).resourcesManager->allocate(electromagHalf_, patch,
                                                                 allocateTime);
    }

    void prepareStep(IPhysicalModel_t& /*model*/, level_t& /*level*/,
                     double const /*currentTime*/) override
    {
    }

    void resetFluxSum(IPhysicalModel_t& /*model*/, level_t& /*level*/) override {}

    void accumulateFluxSum(IPhysicalModel_t& /*model*/, level_t& /*level*/,
                           double const /*coef*/) override
    {
        throw std::runtime_error("SolverFK: refinement is not supported");
    }

    void reflux(IPhysicalModel_t& /*model*/, level_t& /*level*/, IMessenger& /*messenger*/,
                double const /*time*/) override
    {
        throw std::runtime_error("SolverFK: refinement is not supported");
    }

    double computeStableDt(IPhysicalModel_t& /*model*/, level_t& /*level*/,
                           CFLNumbers const& /*cflNumbers*/) override
    {
        throw std::runtime_error("SolverFK: adaptive time stepping is not supported");
    }

    void advanceLevel(hierarchy_t const& /*hierarchy*/, int const /*levelNumber*/,
                      IPhysicalModel_t& /*model*/, IMessenger& /*fromCoarserMessenger*/,
                      double const /*currentTime*/, double const /*newTime*/) override
    {
        throw std::runtime_error("SolverFK: the time step is not implemented");
    }
};

} // namespace PHARE::solver


#endif
