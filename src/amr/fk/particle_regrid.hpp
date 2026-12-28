#ifndef PHARE_AMR_FK_PARTICLE_REGRID_HPP
#define PHARE_AMR_FK_PARTICLE_REGRID_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "core/data/particles/particle.hpp"

#include "amr/fk/composite_levels.hpp"
#include "amr/fk/particle_transfer.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace PHARE::amr::fk
{
/**
 * @brief ParticleRegrid keeps the particles of the refined levels while these levels are replaced
 * or removed. They wait on the rank of the patch of level 0 under them, as level 0 stays.
 *
 * Each keeps the cell and the position it had on its level: one that comes back to a level as fine
 * is the same to the last bit, one that goes to a coarser level has its position rounded.
 */
template<std::size_t dim>
class ParticleRegrid
{
    using Particle = core::Particle<dim>;

    struct Moving
    {
        std::size_t toLevel, toPatch, fromLevel, fromPatch;
        std::size_t level; // of the cell of the particle
        Particle particle;
    };

    struct Waiting
    {
        std::size_t level;
        Particle particle;
    };

public:
    /** Empties the arrays of the refined levels. arrays: [population][level][local patch] ->
     * particles, each in its patch */
    template<typename Arrays>
    void takeDown(CompositeLevels<dim> const& levels, Arrays const& arrays)
    {
        auto const ranks = ranksOf_(levels);
        waiting_.clear();
        for (auto const& ofPopulation : arrays)
        {
            auto moving      = emptyMessages_(ranks);
            std::size_t lost = 0;
            for (std::size_t l = 1; l < levels.size(); ++l)
                for (std::size_t i = 0; i < levels[l].local.size(); ++i)
                {
                    auto const from  = levels[l].local[i];
                    auto const under = patchesUnder_(levels, l, levels[l].patches[from].box);
                    auto& particles  = *ofPopulation[l][i];
                    for (auto const& particle : particles)
                    {
                        auto const cell = cellOn_(0, l, particle);
                        auto const to   = std::ranges::find_if(under, [&](auto const q) {
                            return core::isIn(cell, levels[0].patches[q].box);
                        });
                        if (to == under.end())
                            ++lost;
                        else
                            moving[levels[0].patches[*to].rank].push_back(
                                {0, *to, l, from, l, particle});
                    }
                    particles.clear();
                }

            auto& waiting = waiting_.emplace_back(levels[0].local.size());
            for (auto const& m : received_(moving, levels.rank()))
                waiting[localIndex_(levels, 0, m.toPatch)].push_back({m.level, m.particle});
            throwIfAny_(lost);
        }
    }


    /** Adds the particles that wait, if any, to the arrays of the new levels: each to the patch of
     * the finest level where it is */
    template<typename Arrays>
    void putBack(CompositeLevels<dim> const& levels, Arrays const& arrays)
    {
        if (waiting_.empty())
            return;

        auto const ranks = ranksOf_(levels);
        for (std::size_t pop = 0; pop < waiting_.size(); ++pop)
        {
            auto moving = emptyMessages_(ranks);
            for (std::size_t i = 0; i < waiting_[pop].size(); ++i)
            {
                auto const from = levels[0].local[i];
                std::vector<std::vector<typename PatchFinder<dim>::Near>> above; // by level
                auto window = levels[0].patches[from].box;
                for (std::size_t l = 0; l < levels.size(); ++l, window = refined(window))
                    above.push_back(levels.near(l, window));

                for (auto const& [level, particle] : waiting_[pop][i])
                    for (std::size_t l = levels.size(); l-- > 0;)
                    {
                        auto const cell = cellOn_(l, level, particle);
                        auto const to   = std::ranges::find_if(above[l], [&](auto const& near) {
                            return core::isIn(cell, levels[l].patches[near.patch].box);
                        });
                        if (to == above[l].end())
                            continue;
                        auto moved = particle;
                        for (auto k = level; k < l; ++k)
                            moved = toFiner(moved);
                        for (auto k = level; k > l; --k)
                            moved = toCoarser(moved);
                        moving[levels[l].patches[to->patch].rank].push_back(
                            {l, to->patch, 0, from, l, moved});
                        break;
                    }
            }
            for (auto const& m : received_(moving, levels.rank()))
                arrays[pop][m.toLevel][localIndex_(levels, m.toLevel, m.toPatch)]->push_back(
                    m.particle);
        }
        waiting_.clear();
    }


private:
    // the cell of a finer or coarser level that holds a particle whose cell is one of `level`
    static Point<dim> cellOn_(std::size_t const wanted, std::size_t const level, Particle particle)
    {
        for (auto l = level; l < wanted; ++l)
            particle = toFiner(particle);
        Point<dim> cell{particle.iCell};
        for (std::size_t d = 0; d < dim; ++d)
            cell[d] >>= level > wanted ? level - wanted : 0;
        return cell;
    }

    // of level 0, under a box of level l
    static std::vector<std::size_t> patchesUnder_(CompositeLevels<dim> const& levels,
                                                  std::size_t const l, Box<dim> box)
    {
        for (std::size_t k = 0; k < l; ++k)
            box = coarsened(box);
        std::vector<std::size_t> patches;
        for (auto const& near : levels.near(0, box))
            patches.push_back(near.patch);
        return patches;
    }

    // the same relation on both sides: a patch of level 0 and one above it
    static std::set<int> ranksOf_(CompositeLevels<dim> const& levels)
    {
        std::set<int> ranks;
        for (std::size_t l = 0; l < levels.size(); ++l)
            for (auto const p : levels[l].local)
            {
                auto box = levels[l].patches[p].box;
                for (auto const q : patchesUnder_(levels, l, box))
                    ranks.insert(levels[0].patches[q].rank);
                for (std::size_t k = 0; l == 0 and k < levels.size(); ++k, box = refined(box))
                    for (auto const& near : levels.near(k, box))
                        ranks.insert(levels[k].patches[near.patch].rank);
            }
        return ranks;
    }

    static auto emptyMessages_(std::set<int> const& ranks)
    {
        std::map<int, std::vector<Moving>> messages;
        for (auto const rank : ranks)
            messages[rank];
        return messages;
    }

    // in an order that does not depend on the ranks
    static std::vector<Moving> received_(std::map<int, std::vector<Moving>> const& moving,
                                         int const rank)
    {
        auto received = exchangeParticles(moving, rank);
        std::ranges::stable_sort(received, [](auto const& a, auto const& b) {
            return std::pair{a.fromLevel, a.fromPatch} < std::pair{b.fromLevel, b.fromPatch};
        });
        return received;
    }

    static std::size_t localIndex_(CompositeLevels<dim> const& levels, std::size_t const l,
                                   std::size_t const patch)
    {
        auto const& local = levels[l].local;
        return std::ranges::lower_bound(local, patch) - local.begin();
    }

    static void throwIfAny_(std::size_t lost)
    {
        MPI_Allreduce(MPI_IN_PLACE, &lost, 1, MPI_UNSIGNED_LONG, MPI_SUM, MPI_COMM_WORLD);
        if (lost > 0)
            throw std::runtime_error("ParticleRegrid: " + std::to_string(lost)
                                     + " particles are out of their patch");
    }

    std::vector<std::vector<std::vector<Waiting>>> waiting_; // [population][patch of level 0]
};

} // namespace PHARE::amr::fk

#endif
