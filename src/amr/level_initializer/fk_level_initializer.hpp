#ifndef PHARE_FK_LEVEL_INITIALIZER_HPP
#define PHARE_FK_LEVEL_INITIALIZER_HPP

#include "amr/messengers/messenger.hpp"
#include "amr/physical_models/physical_model.hpp"
#include "amr/level_initializer/level_initializer.hpp"

#include "initializer/data_provider.hpp"

#include <stdexcept>

namespace PHARE::solver
{
/**
 * @brief FKLevelInitializer loads the particles and B on the root level of a fully kinetic model,
 * at t=0, with E = 0.
 */
template<typename FKModel>
class FKLevelInitializer : public LevelInitializer<typename FKModel::amr_types>
{
    using amr_types       = FKModel::amr_types;
    using level_ptr       = amr_types::level_ptr;
    using hierarchy_ptr   = amr_types::hierarchy_ptr;
    using IPhysicalModelT = IPhysicalModel<amr_types>;

public:
    using model_type = FKModel;

    explicit FKLevelInitializer(PHARE::initializer::PHAREDict const& /*dict*/) {}

    void initialize(hierarchy_ptr const& hierarchy, int levelNumber, level_ptr const& /*oldLevel*/,
                    IPhysicalModelT& model, amr::IMessenger<IPhysicalModelT>& messenger,
                    double initDataTime, bool isRegridding) override
    {
        if (isRegridding or levelNumber != 0)
            throw std::runtime_error("FKLevelInitializer: only the root level is supported");

        auto& level = amr_types::getLevel(*hierarchy, levelNumber);
        model.initialize(level);
        messenger.fillRootGhosts(model, level, initDataTime);
        messenger.prepareStep(model, level, initDataTime);
    }
};

} // namespace PHARE::solver

#endif
