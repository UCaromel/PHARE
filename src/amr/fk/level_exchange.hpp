#ifndef PHARE_AMR_FK_LEVEL_EXCHANGE_HPP
#define PHARE_AMR_FK_LEVEL_EXCHANGE_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "amr/fk/composite_levels.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <numeric>
#include <utility>
#include <vector>


namespace PHARE::amr::fk
{
// the values of one component on a patch, ghosts included, last direction contiguous
template<std::size_t dim>
struct View
{
    std::size_t index(Point<dim> const& sample) const
    {
        std::size_t i = 0;
        for (std::size_t d = 0; d < dim; ++d)
            i = i * (box.upper[d] - box.lower[d] + 1) + (sample[d] - box.lower[d]);
        return i;
    }
    double& operator()(Point<dim> const& sample) const { return data[index(sample)]; }

    double* data;
    Box<dim> box; // samples
};

// [local patch][component]
template<std::size_t dim>
using LevelViews = std::vector<std::vector<View<dim>>>;


struct ExchangeCount
{
    std::size_t schedules = 0;
    std::size_t messages  = 0; // received by this rank from others
    std::size_t values    = 0; // received by its patches from other patches, of any rank

    ExchangeCount& operator+=(ExchangeCount const& that)
    {
        schedules += that.schedules;
        messages += that.messages;
        values += that.values;
        return *this;
    }
};


/**
 * @brief LevelExchange moves samples between the patches of two levels of the same resolution, or
 * of one level: every sample of the destination regions that is in the source region of a patch, or
 * of a periodic image of it. One message per pair of ranks.
 *
 * Contributions to a sample are added in the order of the positions of their patches, seen from
 * that sample: all the patches holding a sample get the same bits.
 */
template<std::size_t dim>
class LevelExchange
{
public:
    using Patches = std::vector<typename CompositeLevels<dim>::Patch>;
    enum class Mode {
        copy,
        add,
        sum // the destination is set to 0 first: its own values come as a contribution
    };

    // dstRegion, srcRegion (patch, component) -> Boxes of samples
    LevelExchange(Patches const& dst, Patches const& src, std::vector<Point<dim>> const& shifts,
                  std::size_t const nbrComponents, int const rank, auto&& dstRegion,
                  auto&& srcRegion)
    {
        std::map<int, std::size_t> sendSize, recvSize;
        auto const localDst = localIndexes_(dst, rank), localSrc = localIndexes_(src, rank);
        std::map<std::size_t, std::vector<Boxes<dim>>> srcRegions;
        auto const sourceRegion = [&](std::size_t const q) -> auto const& {
            auto& regions = srcRegions[q];
            if (regions.empty())
                for (std::size_t c = 0; c < nbrComponents; ++c)
                    regions.push_back(srcRegion(q, c));
            return regions;
        };

        // for the patches of the other ranks, only the local sources matter
        Boxes<dim> srcBoxes, localBoxes;
        std::vector<std::size_t> all(src.size()), local;
        std::iota(all.begin(), all.end(), 0);
        for (auto const q : all)
        {
            srcBoxes.push_back(src[q].box);
            if (src[q].rank == rank)
            {
                localBoxes.push_back(src[q].box);
                local.push_back(q);
            }
        }
        PatchFinder<dim> const findAll{std::move(srcBoxes)}, findLocal{std::move(localBoxes)};

        for (std::size_t p = 0; p < dst.size(); ++p)
        {
            bool const isLocal  = dst[p].rank == rank;
            auto const& finder  = isLocal ? findAll : findLocal;
            auto const& indexes = isLocal ? all : local;
            std::vector<std::pair<Box<dim>, std::pair<std::size_t, Point<dim>>>> sources;
            for (auto const& [i, s] : finder.near(grown(dst[p].box, maxReach), shifts))
                sources.push_back(
                    {core::shift(src[indexes[i]].box, shifts[s]), {indexes[i], shifts[s]}});
            if (sources.empty())
                continue;
            std::ranges::sort(sources, [](auto const& a, auto const& b) {
                return core::lexicographicLess(a.first, b.first);
            });

            for (std::size_t c = 0; c < nbrComponents; ++c)
            {
                auto const region = dstRegion(p, c);
                for (auto const& [_, source] : sources)
                {
                    auto const& [q, shift] = source;
                    for (auto const& to : region)
                        for (auto const& from : sourceRegion(q)[c])
                            if (auto const box = to * core::shift(from, shift))
                            {
                                Item item{localSrc[q], localDst[p], c, *box, shift, -1, 0};
                                auto const add = [&](int const other, auto& sizes, auto& items) {
                                    item.rank   = other;
                                    item.offset = sizes[other];
                                    sizes[other] += box->size();
                                    items.push_back(item);
                                };
                                // patches of the same rank go through the same buffers
                                if (src[q].rank == rank)
                                    add(dst[p].rank, sendSize, sends_);
                                if (dst[p].rank == rank)
                                {
                                    add(src[q].rank, recvSize, receives_);
                                    if (&dst != &src
                                        or !(core::shift(src[q].box, shift) == dst[p].box))
                                        count_.values += box->size();
                                }
                            }
                }
            }
        }
        for (auto const& [other, size] : sendSize)
            sendBuffers_[other].resize(size);
        for (auto const& [other, size] : recvSize)
        {
            receiveBuffers_[other].resize(size);
            count_.messages += other != rank;
        }
        count_.schedules = 1;
        rank_            = rank;
    }


    void operator()(LevelViews<dim> const& src, LevelViews<dim> const& dst, Mode const mode)
    {
        for (auto const& item : sends_)
        {
            auto* value      = sendBuffers_[item.rank].data() + item.offset;
            auto const& view = src[item.src][item.component];
            forEachPoint(item.box,
                         [&](auto const& sample) { *value++ = view(sample - item.shift); });
        }

        std::vector<MPI_Request> requests;
        for (auto& [other, buffer] : receiveBuffers_)
            if (other != rank_)
                MPI_Irecv(buffer.data(), static_cast<int>(buffer.size()), MPI_DOUBLE, other, tag,
                          MPI_COMM_WORLD, &requests.emplace_back());
        for (auto& [other, buffer] : sendBuffers_)
            if (other != rank_)
                MPI_Isend(buffer.data(), static_cast<int>(buffer.size()), MPI_DOUBLE, other, tag,
                          MPI_COMM_WORLD, &requests.emplace_back());
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
        if (auto const it = sendBuffers_.find(rank_); it != sendBuffers_.end())
            std::swap(receiveBuffers_.at(rank_), it->second);

        if (mode == Mode::sum)
            forEachReceived_(dst, [](double& to, double const) { to = 0.; });
        if (mode == Mode::copy)
            forEachReceived_(dst, [](double& to, double const value) { to = value; });
        else
            forEachReceived_(dst, [](double& to, double const value) { to += value; });
    }

    ExchangeCount const& count() const { return count_; }

    // cells between patches that may exchange, in cells of the destination
    static constexpr int maxReach = 16;

private:
    struct Item
    {
        std::size_t src, dst, component; // src, dst: local patches, unused on the other rank
        Box<dim> box;                    // in the index space of the destination
        Point<dim> shift;                // destination = source + shift
        int rank;                        // the other one
        std::size_t offset;              // in its buffer
    };

    void forEachReceived_(LevelViews<dim> const& dst, auto&& fn) const
    {
        for (auto const& item : receives_)
        {
            auto const* value = receiveBuffers_.at(item.rank).data() + item.offset;
            auto const& view  = dst[item.dst][item.component];
            forEachPoint(item.box, [&](auto const& sample) { fn(view(sample), *value++); });
        }
    }

    static std::vector<std::size_t> localIndexes_(Patches const& patches, int const rank)
    {
        std::vector<std::size_t> indexes(patches.size(), 0);
        for (std::size_t p = 0, i = 0; p < patches.size(); ++p)
            if (patches[p].rank == rank)
                indexes[p] = i++;
        return indexes;
    }

    static constexpr int tag = 4321;

    std::vector<Item> sends_, receives_;
    std::map<int, std::vector<double>> sendBuffers_, receiveBuffers_; // by rank
    ExchangeCount count_;
    int rank_;
};

} // namespace PHARE::amr::fk

#endif
