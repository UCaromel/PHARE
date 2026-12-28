#ifndef PHARE_AMR_FK_PARTICLE_TRANSFER_HPP
#define PHARE_AMR_FK_PARTICLE_TRANSFER_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "core/data/particles/particle.hpp"
#include "core/utilities/range/range.hpp"

#include "amr/fk/composite_levels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>


namespace PHARE::amr::fk
{
/** The same particle in the cells of the finer level. Its charge does not change: the weight, which
 * is a density per particle in PHARE, is per smaller cell. Exact. */
template<typename Particle>
Particle toFiner(Particle particle)
{
    for (std::size_t d = 0; d < Particle::dimension; ++d)
    {
        int const upperHalf = particle.delta[d] >= 0.5;
        particle.iCell[d]   = 2 * particle.iCell[d] + upperHalf;
        particle.delta[d]   = 2 * particle.delta[d] - upperHalf;
        particle.weight *= 2;
    }
    return particle;
}

/** The reverse of toFiner, exactly. From a fine particle the position is rounded to the double
 * precision of delta in a coarse cell, and stays in its cell. */
template<typename Particle>
Particle toCoarser(Particle particle)
{
    for (std::size_t d = 0; d < Particle::dimension; ++d)
    {
        int const upperHalf = particle.iCell[d] & 1;
        particle.iCell[d] >>= 1;
        particle.delta[d] = std::min(0.5 * (particle.delta[d] + upperHalf), std::nextafter(1., 0.));
        particle.weight *= 0.5;
    }
    return particle;
}


// MPI counts in int
inline int messageSize(std::size_t const bytes)
{
    if (bytes > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("ParticleTransfer: a message of " + std::to_string(bytes)
                                 + " bytes from one rank to another, more than MPI can count: use"
                                   " more ranks");
    return static_cast<int>(bytes);
}


/** Sends each vector to its rank, returns all that is received. `sent` has an entry, maybe empty,
 * for each rank that may send something here: the relation must be symmetric */
template<typename Leaving>
std::vector<Leaving> exchangeParticles(std::map<int, std::vector<Leaving>> const& sent,
                                       int const myRank)
{
    static_assert(std::is_trivially_copyable_v<Leaving>);
    int constexpr tag = 4322;

    std::vector<MPI_Request> requests;
    for (auto const& [rank, particles] : sent)
        if (rank != myRank)
            MPI_Isend(particles.data(), messageSize(particles.size() * sizeof(Leaving)), MPI_BYTE,
                      rank, tag, MPI_COMM_WORLD, &requests.emplace_back());

    std::vector<Leaving> received;
    for (auto const& [rank, particles] : sent)
    {
        if (rank == myRank)
        {
            received.insert(received.end(), particles.begin(), particles.end());
            continue;
        }
        MPI_Status status;
        int bytes = 0;
        MPI_Probe(rank, tag, MPI_COMM_WORLD, &status);
        MPI_Get_count(&status, MPI_BYTE, &bytes);
        auto const before = received.size();
        received.resize(before + bytes / sizeof(Leaving));
        MPI_Recv(received.data() + before, bytes, MPI_BYTE, rank, tag, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
    }
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    return received;
}


/**
 * @brief ParticleTransfer gives each particle to the patch, of the finest level there, that holds
 * its position: a particle is on one level only. It moves, nothing is split nor left behind.
 *
 * arrays: [level][local patch] -> particles, of one population, in the cells of the level of their
 * patch, up to one cell out of it. Those of level 0 may be out of the periodic domain.
 */
template<std::size_t dim>
class ParticleTransfer
{
    struct Destination
    {
        std::size_t level, patch;
        Box<dim> box;     // in the cells of its level
        Point<dim> shift; // to add to a cell of the level of the source
    };

public:
    explicit ParticleTransfer(CompositeLevels<dim> const& levels)
        : levels_{levels}
    {
        for (std::size_t l = 0; l < levels.size(); ++l)
        {
            auto& ofLevel = neighbors_.emplace_back();
            for (auto const p : levels[l].local)
            {
                auto const& box  = levels[l].patches[p].box;
                auto& patch      = ofLevel.emplace_back();
                patch.notRefined = levels.notRefined(l, box);
                if (l + 1 < levels.size())
                    addNeighbors_(patch.finer, l + 1, levels[l].shifts, refined(grown(box, 1)),
                                  [](auto const& b) { return coarsened(b); });
                addNeighbors_(patch.same, l, levels[l].shifts, grown(box, 1),
                              [](auto const& b) { return b; });
                if (l > 0)
                    // 1 cell of the coarser level, so that both patches are neighbors of the other
                    addNeighbors_(patch.coarser, l - 1, levels[l].shifts, coarsened(grown(box, 2)),
                                  [](auto const& b) { return refined(b); });
            }
        }
    }


    template<typename Arrays> // [level][local patch], pointers to arrays of particles
    void operator()(Arrays const& arrays)
    {
        using Particle_t = core::Particle<dim>;
        struct Leaving
        {
            std::size_t toLevel, toPatch, fromLevel, fromPatch;
            Particle_t particle;
        };

        std::map<int, std::vector<Leaving>> sent;
        for (auto const rank : ranks_)
            sent[rank];
        std::size_t lost = 0;
        for (std::size_t l = 0; l < levels_.size(); ++l)
            for (std::size_t i = 0; i < arrays[l].size(); ++i)
            {
                auto& particles = *arrays[l][i];
                auto const from = levels_[l].local[i];
                // the ones that stay first
                auto const kept    = particles.partition([&](auto const& cell) {
                    return contains(neighbors_[l][i].notRefined, Point<dim>{cell});
                });
                auto const leaving = core::makeRange(particles, kept.iend(), particles.size());
                for (auto const& particle : leaving)
                {
                    auto const* to
                        = destinationOf_(neighbors_[l][i], l, Point<dim>{particle.iCell});
                    if (!to)
                    {
                        ++lost;
                        continue;
                    }
                    Particle_t moved = particle;
                    for (std::size_t d = 0; d < dim; ++d)
                        moved.iCell[d] += to->shift[d];
                    if (to->level > l)
                        moved = toFiner(moved);
                    else if (to->level < l)
                        moved = toCoarser(moved);
                    sent[levels_[to->level].patches[to->patch].rank].push_back(
                        {to->level, to->patch, l, from, moved});
                }
                particles.erase(leaving);
            }

        auto received = exchangeParticles(sent, levels_.rank());
        // an order that does not depend on the ranks. On one patch, particles keep theirs
        std::ranges::stable_sort(received, [](auto const& a, auto const& b) {
            return std::pair{a.fromLevel, a.fromPatch} < std::pair{b.fromLevel, b.fromPatch};
        });
        for (auto const& leaving : received)
        {
            auto const& local = levels_[leaving.toLevel].local;
            auto const i      = std::ranges::lower_bound(local, leaving.toPatch) - local.begin();
            arrays[leaving.toLevel][i]->push_back(leaving.particle);
        }

        MPI_Allreduce(MPI_IN_PLACE, &lost, 1, MPI_UNSIGNED_LONG, MPI_SUM, MPI_COMM_WORLD);
        if (lost > 0)
            throw std::runtime_error("ParticleTransfer: " + std::to_string(lost)
                                     + " particles are not in a patch next to theirs");
    }

private:
    struct Neighbors
    {
        Boxes<dim> notRefined; // cells whose particles stay
        std::vector<Destination> finer, same, coarser;
    };

    // the patches of `level` in `window`, given in its cells. shifts, cells: for the level of the
    // source
    void addNeighbors_(std::vector<Destination>& neighbors, std::size_t const level,
                       std::vector<Point<dim>> const& shifts, Box<dim> const& window, auto&& cells)
    {
        auto const& patches = levels_[level].patches;
        for (auto const& [q, s] : levels_.near(level, window))
        {
            auto back = shifts[s];
            for (std::size_t d = 0; d < dim; ++d)
                back[d] = -back[d];
            neighbors.push_back({level, q, cells(patches[q].box), back});
            ranks_.insert(patches[q].rank);
        }
    }

    Destination const* destinationOf_(Neighbors const& neighbors, std::size_t const l,
                                      Point<dim> const& cell) const
    {
        auto const find = [&](auto const& candidates) -> Destination const* {
            for (auto const& candidate : candidates)
                if (core::isIn(cell + candidate.shift, candidate.box))
                    return &candidate;
            return nullptr;
        };
        if (auto const* to = find(neighbors.finer))
            return to;
        if (auto const* to = find(neighbors.same))
            return to;
        return find(neighbors.coarser);
    }

    CompositeLevels<dim> const& levels_;
    std::vector<std::vector<Neighbors>> neighbors_; // [level][local patch]
    std::set<int> ranks_;                           // the same relation on both sides
};

} // namespace PHARE::amr::fk

#endif
