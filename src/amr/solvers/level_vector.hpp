#ifndef PHARE_AMR_SOLVERS_LEVEL_VECTOR_HPP
#define PHARE_AMR_SOLVERS_LEVEL_VECTOR_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "amr/resources_manager/amr_utils.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/numerics/krylov/weighted_dot.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>
#include <vector>


namespace PHARE::solver
{
inline void sumOverRanks(std::span<double> values)
{
    MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()), MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
}

inline double maxOverRanks(double value)
{
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return value;
}


// fn on the field, or on each component of the vector field
void forEachField(auto& resource, auto&& fn)
{
    if constexpr (requires { resource.components(); })
        for (auto& field : resource)
            fn(field);
    else
        fn(resource);
}


/**
 * @brief GhostPoison puts NaN in the ghosts beyond the layers a solver claims to read. For tests: a
 * value read there shows up everywhere. `shortfall` layers are taken off every claim: with 1, the
 * run must fail if the claims are tight. Negative: does nothing.
 */
class GhostPoison
{
public:
    explicit GhostPoison(int const shortfall)
        : shortfall_{shortfall}
    {
    }

    template<typename Model>
    void operator()(typename Model::level_t& level, Model& model, auto& resource,
                    int const claimed) const
    {
        if (shortfall_ < 0)
            return;

        using GridLayout        = Model::gridlayout_type;
        auto constexpr nbrGhost = static_cast<int>(GridLayout::options.field_ghost_width);
        auto const unread       = nbrGhost - std::max(claimed - shortfall_, 0);
        if (unread <= 0)
            return;

        core::NdArrayMask const mask{0, static_cast<std::size_t>(unread - 1)};
        for (auto& patch : model.resourcesManager->enumerate(level, resource))
            forEachField(resource, [&](auto& field) {
                field[mask] = std::numeric_limits<double>::quiet_NaN();
            });
    }

private:
    int shortfall_;
};


/**
 * @brief LevelVector copies the physical nodes of a field, or vector field, of all the local
 * patches of a level to and from one contiguous vector, the form of the unknowns of the Krylov
 * solvers. Patches come in the order of the level. A node shared by patches has one entry in each.
 */
template<typename GridLayout, typename ResourcesManager, typename Level>
class LevelVector
{
public:
    LevelVector(ResourcesManager& rm, Level& level)
        : rm_{rm}
        , level_{level}
    {
    }

    void toVector(auto& resource, std::vector<double>& values) const
    {
        values.clear();
        for (auto& patch : rm_.enumerate(level_, resource))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            forEachField(resource, [&](auto& field) {
                layout.evalOnBox(field,
                                 [&](auto const&... ijk) { values.push_back(field(ijk...)); });
            });
        }
    }

    void toFields(std::vector<double> const& values, auto& resource) const
    {
        std::size_t i = 0;
        for (auto& patch : rm_.enumerate(level_, resource))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            forEachField(resource, [&](auto& field) {
                layout.evalOnBox(field, [&](auto const&... ijk) { field(ijk...) = values[i++]; });
            });
        }
    }

    /** the scalar product of these vectors: a node weighs one over the number of its copies, which
     * a border sum of ones gives. `scratch` is overwritten. */
    core::WeightedDot scalarProduct(auto& scratch, auto&& sumBorders) const
    {
        for (auto& patch : rm_.enumerate(level_, scratch))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            forEachField(scratch, [&](auto& field) {
                layout.evalOnGhostBox(field, [&](auto const&... ijk) { field(ijk...) = 0.; });
                layout.evalOnBox(field, [&](auto const&... ijk) { field(ijk...) = 1.; });
            });
        }
        sumBorders(scratch);

        std::vector<double> weights;
        toVector(scratch, weights);
        for (auto& w : weights)
            w = 1. / w;
        return core::WeightedDot{std::move(weights), sumOverRanks};
    }

private:
    ResourcesManager& rm_;
    Level& level_;
};

} // namespace PHARE::solver

#endif
