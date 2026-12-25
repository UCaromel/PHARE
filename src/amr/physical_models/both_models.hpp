#ifndef PHARE_AMR_PHYSICAL_MODELS_BOTH_MODELS_HPP
#define PHARE_AMR_PHYSICAL_MODELS_BOTH_MODELS_HPP

#include "initializer/data_provider.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace PHARE::amr
{

//! whether the run described by the "simulation" dict has MHD levels and hybrid levels
inline bool hasBothModels(PHARE::initializer::PHAREDict const& simulation)
{
    if (!simulation.contains("models"))
        return false;
    auto const models = simulation["models"].template to<std::vector<std::string>>();
    auto const has    = [&](std::string const& name) {
        return std::find(models.begin(), models.end(), name) != models.end();
    };
    return has("MHDModel") and has("HybridModel");
}

} // namespace PHARE::amr

#endif // PHARE_AMR_PHYSICAL_MODELS_BOTH_MODELS_HPP
