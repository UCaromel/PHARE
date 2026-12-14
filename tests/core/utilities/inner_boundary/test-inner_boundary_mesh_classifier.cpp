#include "core/data/grid/gridlayout.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/inner_boundary/inner_boundary_mesh_classifier.hpp"
#include "core/inner_boundary/sphere_inner_boundary.hpp"
#include "core/models/options/mhd_options.hpp"
#include "core/models/quantities/mhd_quantities.hpp"

#include "simulator/simulator_def.hpp"

#include "gtest/gtest.h"
#include "tests/core/utilities/inner_boundary/plane_inner_boundary.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace
{
constexpr double eps = 1e-12;

inline constexpr PHARE::SimOpts wenozOptions{
    .dimension           = 2,
    .interp_order        = 1,
    .reconstruction_type = PHARE::MHDOpts::ReconstructionType::WENOZ,
    .slope_limiter_type  = PHARE::MHDOpts::SlopeLimiterType::None,
    .riemann_solver_type = PHARE::MHDOpts::RiemannSolverType::Rusanov};

inline constexpr PHARE::MHDFieldOptions<wenozOptions> wenozFieldOptions{};

using GridLayout = PHARE::core::GridLayout<PHARE::MHDOptions<wenozFieldOptions>{}>;
using Mapper = PHARE::core::InnerBoundaryMeshClassifier<2, GridLayout, PHARE::core::MHDQuantity>;

inline constexpr PHARE::SimOpts linearOptions{
    .dimension           = 2,
    .interp_order        = 1,
    .reconstruction_type = PHARE::MHDOpts::ReconstructionType::Linear,
    .slope_limiter_type  = PHARE::MHDOpts::SlopeLimiterType::VanLeer,
    .riemann_solver_type = PHARE::MHDOpts::RiemannSolverType::Rusanov};

inline constexpr PHARE::MHDFieldOptions<linearOptions> linearFieldOptions{};

using LinearGridLayout = PHARE::core::GridLayout<PHARE::MHDOptions<linearFieldOptions>{}>;
using LinearMapper
    = PHARE::core::InnerBoundaryMeshClassifier<2, LinearGridLayout, PHARE::core::MHDQuantity>;
using MeshData    = PHARE::core::InnerBoundaryMeshData<2, PHARE::core::MHDQuantity>;
using ScalarField = PHARE::core::Field<2, PHARE::core::MHDQuantity::Scalar, double>;

constexpr auto reconstructionNghosts = wenozFieldOptions.reconstruction_nghosts;

template<typename FieldT>
PHARE::core::Point<std::uint32_t, 2> physicalLocalIndex(GridLayout const& layout,
                                                        FieldT const& field, std::uint32_t ix,
                                                        std::uint32_t iy)
{
    using PHARE::core::Direction;

    return {layout.physicalStartIndex(field, Direction::X) + ix,
            layout.physicalStartIndex(field, Direction::Y) + iy};
}

constexpr std::array<PHARE::core::QtyCentering, 2> kCellC
    = {PHARE::core::QtyCentering::dual, PHARE::core::QtyCentering::dual};
constexpr std::array<PHARE::core::QtyCentering, 2> kFaceXC
    = {PHARE::core::QtyCentering::primal, PHARE::core::QtyCentering::dual};
constexpr std::array<PHARE::core::QtyCentering, 2> kFaceYC
    = {PHARE::core::QtyCentering::dual, PHARE::core::QtyCentering::primal};
constexpr std::array<PHARE::core::QtyCentering, 2> kNodeC
    = {PHARE::core::QtyCentering::primal, PHARE::core::QtyCentering::primal};

template<typename Layout>
struct InnerBoundaryMeshClassifierBuffers
{
    static constexpr char const* BOUNDARY_NAME = "test";
    static constexpr auto dim                  = Layout::dimension;
    using MeshDataT    = PHARE::core::InnerBoundaryMeshData<dim, PHARE::core::MHDQuantity>;
    using ScalarFieldT = PHARE::core::Field<dim, PHARE::core::MHDQuantity::Scalar, double>;

    explicit InnerBoundaryMeshClassifierBuffers(Layout const& layout)
        : phi_storage{layout.allocSize(PHARE::core::MHDQuantity::Scalar::NodeCentered)}
        , tags{BOUNDARY_NAME}
    {
        ScalarFieldT phi_field{std::string(BOUNDARY_NAME) + "_signed_distance",
                               PHARE::core::MHDQuantity::Scalar::NodeCentered, phi_storage.data(),
                               phi_storage.shape()};
        tags.signedDistanceAtNodes.setBuffer(&phi_field);

        elem_storages.reserve(MeshDataT::num_elem_types);
        for (std::size_t i = 0; i < MeshDataT::num_elem_types; ++i)
        {
            auto const c   = MeshDataT::idxToCentering(i);
            auto const qty = MeshDataT::scalarFromCentering(c);
            elem_storages.emplace_back(layout.allocSize(qty));
            ScalarFieldT tmp{tags.elemStatus[i].name(), qty, elem_storages[i].data(),
                             elem_storages[i].shape()};
            tags.elemStatus[i].setBuffer(&tmp);
        }
        tags.ghostElemsData._data    = &ghost_array;
        tags.degradedElemsData._data = &degraded_array;
    }

    PHARE::core::NdArrayVector<dim, double> phi_storage;
    std::vector<PHARE::core::NdArrayVector<dim, double>> elem_storages;
    PHARE::core::GhostElemPack<dim>::ghost_elem_array_type ghost_array{};
    PHARE::core::GhostElemPack<dim>::ghost_elem_array_type degraded_array{};
    MeshDataT tags;
};

inline constexpr PHARE::SimOpts wenoz3DOptions{
    .dimension           = 3,
    .interp_order        = 1,
    .reconstruction_type = PHARE::MHDOpts::ReconstructionType::WENOZ,
    .slope_limiter_type  = PHARE::MHDOpts::SlopeLimiterType::None,
    .riemann_solver_type = PHARE::MHDOpts::RiemannSolverType::Rusanov};

inline constexpr PHARE::MHDFieldOptions<wenoz3DOptions> wenoz3DFieldOptions{};

using GridLayout3D = PHARE::core::GridLayout<PHARE::MHDOptions<wenoz3DFieldOptions>{}>;
using Mapper3D
    = PHARE::core::InnerBoundaryMeshClassifier<3, GridLayout3D, PHARE::core::MHDQuantity>;

constexpr std::array<PHARE::core::QtyCentering, 3> kCell3C
    = {PHARE::core::QtyCentering::dual, PHARE::core::QtyCentering::dual,
       PHARE::core::QtyCentering::dual};

GridLayout3D cubeLayout(int lower, std::uint32_t ncell)
{
    auto const upper = lower + static_cast<int>(ncell) - 1;
    auto const o     = static_cast<double>(lower);
    return GridLayout3D{{1.0, 1.0, 1.0},
                        {ncell, ncell, ncell},
                        {o, o, o},
                        PHARE::core::Box<int, 3>{{lower, lower, lower}, {upper, upper, upper}}};
}

template<typename Layout>
Layout boxLayout(int lower, std::uint32_t ncell, double dx)
{
    constexpr auto dim = Layout::dimension;
    std::array<double, dim> meshSize{};
    std::array<std::uint32_t, dim> cells{};
    PHARE::core::Point<double, dim> origin{};
    PHARE::core::Point<int, dim> lo{}, up{};
    for (std::size_t d = 0; d < dim; ++d)
    {
        meshSize[d] = dx;
        cells[d]    = ncell;
        origin[d]   = lower * dx;
        lo[d]       = lower;
        up[d]       = lower + static_cast<int>(ncell) - 1;
    }
    return Layout{meshSize, cells, origin, PHARE::core::Box<int, dim>{lo, up}};
}

template<typename Layout>
std::vector<Layout> tiling(int lower, int upper, std::uint32_t tile, double dx)
{
    constexpr auto dim = Layout::dimension;
    std::vector<Layout> subs;
    auto const n      = (upper - lower + 1) / static_cast<int>(tile);
    std::size_t count = 1;
    for (std::size_t d = 0; d < dim; ++d)
        count *= static_cast<std::size_t>(n);
    for (std::size_t flat = 0; flat < count; ++flat)
    {
        std::array<double, dim> meshSize{};
        std::array<std::uint32_t, dim> cells{};
        PHARE::core::Point<double, dim> origin{};
        PHARE::core::Point<int, dim> lo{}, up{};
        auto rest = flat;
        for (std::size_t d = 0; d < dim; ++d)
        {
            auto const t = static_cast<int>(rest % static_cast<std::size_t>(n));
            rest /= static_cast<std::size_t>(n);
            meshSize[d] = dx;
            cells[d]    = tile;
            lo[d]       = lower + t * static_cast<int>(tile);
            up[d]       = lo[d] + static_cast<int>(tile) - 1;
            origin[d]   = lo[d] * dx;
        }
        subs.emplace_back(meshSize, cells, origin, PHARE::core::Box<int, dim>{lo, up});
    }
    return subs;
}

template<typename Layout, typename FieldT>
auto amrOffset(Layout const& layout, FieldT const& field)
{
    constexpr auto dim = Layout::dimension;
    std::array<int, dim> off{};
    for (std::size_t d = 0; d < dim; ++d)
        off[d] = layout.AMRBox().lower[d]
                 - static_cast<int>(
                     layout.physicalStartIndex(field, static_cast<PHARE::core::Direction>(d)));
    return off;
}

template<std::size_t dim, typename Fn>
void forEachIndex(std::array<std::uint32_t, dim> const& shape, Fn&& fn)
{
    std::size_t count = 1;
    for (std::size_t d = 0; d < dim; ++d)
        count *= shape[d];
    for (std::size_t flat = 0; flat < count; ++flat)
    {
        std::array<std::uint32_t, dim> idx{};
        auto rest = flat;
        for (std::size_t d = dim; d-- > 0;)
        {
            idx[d] = static_cast<std::uint32_t>(rest % shape[d]);
            rest /= shape[d];
        }
        fn(idx);
    }
}

template<typename MapperT, typename Layout, typename Geometry>
void expectSameClassification(Geometry const& body, Layout const& big,
                              std::vector<Layout> const& subs)
{
    constexpr auto dim = Layout::dimension;
    using Buffers      = InnerBoundaryMeshClassifierBuffers<Layout>;
    using MeshDataT    = Buffers::MeshDataT;
    using AmrIndex     = std::array<int, dim>;

    auto classify = [&](Layout const& layout) {
        auto buffers    = std::make_unique<Buffers>(layout);
        auto classifier = MapperT::withDefaults(body, layout);
        classifier(layout, buffers->tags);
        return buffers;
    };

    auto degradedSet = [](Layout const& layout, MeshDataT const& tags, std::size_t idx) {
        std::set<AmrIndex> out;
        auto const off = amrOffset(layout, tags.elemStatus[idx]);
        for (auto const& elem : tags.getDegradedElemsFromCentering(MeshDataT::idxToCentering(idx)))
        {
            AmrIndex amr{};
            for (std::size_t d = 0; d < dim; ++d)
                amr[d] = static_cast<int>(elem.index[d]) + off[d];
            out.insert(amr);
        }
        return out;
    };

    auto const bigBuffers = classify(big);
    auto const& bigTags   = bigBuffers->tags;

    for (auto const& sub : subs)
    {
        auto const subBuffers        = classify(sub);
        auto const& subTags          = subBuffers->tags;
        std::size_t statusMismatches = 0, cellMismatches = 0, degradedMismatches = 0;

        for (std::size_t idx = 0; idx < MeshDataT::num_elem_types; ++idx)
        {
            auto const& subField = subTags.elemStatus[idx];
            auto const& bigField = bigTags.elemStatus[idx];
            auto const subOff    = amrOffset(sub, subField);
            auto const bigOff    = amrOffset(big, bigField);
            auto const centering = MeshDataT::idxToCentering(idx);

            forEachIndex<dim>(subField.shape(), [&](auto const& local) {
                std::array<std::uint32_t, dim> bigLocal{};
                for (std::size_t d = 0; d < dim; ++d)
                    bigLocal[d] = static_cast<std::uint32_t>(static_cast<int>(local[d]) + subOff[d]
                                                             - bigOff[d]);
                if (subField(local) != bigField(bigLocal))
                {
                    ++statusMismatches;
                    if (idx + 1 == MeshDataT::num_elem_types)
                        ++cellMismatches;
                }
            });

            auto const subSet = degradedSet(sub, subTags, idx);
            auto const bigSet = degradedSet(big, bigTags, idx);
            auto const nPrimal
                = std::count(centering.begin(), centering.end(), PHARE::core::QtyCentering::primal);

            forEachIndex<dim>(subField.shape(), [&](auto const& local) {
                std::size_t outside     = 0;
                bool outsideAlongPrimal = false;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    auto const dir   = static_cast<PHARE::core::Direction>(d);
                    auto const start = static_cast<int>(sub.physicalStartIndex(subField, dir));
                    auto const end   = static_cast<int>(sub.physicalEndIndex(subField, dir));
                    auto const l     = static_cast<int>(local[d]);
                    if (l >= start and l <= end)
                        continue;
                    if (l < start - 1 or l > end + 1)
                        return;
                    ++outside;
                    outsideAlongPrimal
                        = outsideAlongPrimal or centering[d] == PHARE::core::QtyCentering::primal;
                }
                bool const consumed
                    = outside == 0 or (nPrimal == 1 and outside == 1 and !outsideAlongPrimal);
                if (!consumed)
                    return;
                AmrIndex amr{};
                for (std::size_t d = 0; d < dim; ++d)
                    amr[d] = static_cast<int>(local[d]) + subOff[d];
                if (subSet.contains(amr) != bigSet.contains(amr))
                    ++degradedMismatches;
            });
        }

        EXPECT_EQ(cellMismatches, 0u) << "cell status, sub lower " << sub.AMRBox().lower;
        EXPECT_EQ(statusMismatches, 0u) << "element status, sub lower " << sub.AMRBox().lower;
        EXPECT_EQ(degradedMismatches, 0u) << "degraded lists, sub lower " << sub.AMRBox().lower;
    }
}
} // namespace

TEST(InnerBoundaryMeshClassifier, computesReasonableDefaultCutEpsFromLayout)
{
    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.05, 0.05}, 1.};
    GridLayout layout{{0.2, 0.1}, {4u, 4u}, {0., 0.}};
    auto classifier = Mapper::withDefaults(sphere, layout);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    auto const origin_node = physicalLocalIndex(layout, buffers.tags.signedDistanceAtNodes, 0u, 0u);
    EXPECT_LT(buffers.tags.signedDistanceAtNodes(origin_node), 0.);
}

TEST(InnerBoundaryMeshClassifier, tagsCutInactiveAndGhostGeometry)
{
    PHARE::core::PlaneInnerBoundary<2> plane{"plane", {0.0, 0.0}, {1.0, 0.0}};
    PHARE::core::Box<int, 2> amr_box{{-2, 0}, {1, 1}};
    GridLayout layout{{1.0, 1.0}, {4u, 2u}, {0.0, 0.0}, amr_box};

    Mapper::Overrides ov;
    ov.cut_eps      = 1e-12;
    ov.inactive_eps = 0.0;
    auto classifier = Mapper::withDefaults(plane, layout, ov);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    auto& cellField = buffers.tags.getStatusFieldFromCentering(kCellC);
    EXPECT_EQ(PHARE::core::toDouble(PHARE::core::ElemStatus::Ghost),
              cellField(physicalLocalIndex(layout, cellField, 0u, 0u)));
    EXPECT_EQ(PHARE::core::toDouble(PHARE::core::ElemStatus::Cut),
              cellField(physicalLocalIndex(layout, cellField, 1u, 0u)));
    EXPECT_EQ(PHARE::core::toDouble(PHARE::core::ElemStatus::Cut),
              cellField(physicalLocalIndex(layout, cellField, 2u, 0u)));
    EXPECT_EQ(PHARE::core::toDouble(PHARE::core::ElemStatus::Fluid),
              cellField(physicalLocalIndex(layout, cellField, 3u, 0u)));

    auto& faceXField = buffers.tags.getStatusFieldFromCentering(kFaceXC);
    EXPECT_EQ(PHARE::core::toDouble(PHARE::core::ElemStatus::Cut),
              faceXField(physicalLocalIndex(layout, faceXField, 2u, 0u)));
    EXPECT_EQ(PHARE::core::toDouble(PHARE::core::ElemStatus::Fluid),
              faceXField(physicalLocalIndex(layout, faceXField, 1u, 0u)));
    auto& faceYField = buffers.tags.getStatusFieldFromCentering(kFaceYC);
    EXPECT_EQ(PHARE::core::toDouble(PHARE::core::ElemStatus::Ghost),
              faceYField(physicalLocalIndex(layout, faceYField, 0u, 0u)));

    EXPECT_FALSE(buffers.tags.getDegradedElemsFromCentering(kCellC).empty());
}

TEST(InnerBoundaryMeshClassifier, ghostCellListIsNonEmpty)
{
    PHARE::core::PlaneInnerBoundary<2> plane{"plane", {0.0, 0.0}, {1.0, 0.0}};
    PHARE::core::Box<int, 2> amr_box{{-2, 0}, {1, 1}};
    GridLayout layout{{1.0, 1.0}, {4u, 2u}, {0.0, 0.0}, amr_box};

    Mapper::Overrides ov;
    ov.cut_eps      = 1e-12;
    ov.inactive_eps = 0.0;
    auto classifier = Mapper::withDefaults(plane, layout, ov);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    EXPECT_FALSE(buffers.tags.getGhostDataFromCentering(kCellC).empty());
}

TEST(InnerBoundaryMeshClassifier, ghostCellHasCorrectMirrorPointAndNormal)
{
    PHARE::core::PlaneInnerBoundary<2> plane{"plane", {0.0, 0.0}, {1.0, 0.0}};
    PHARE::core::Box<int, 2> amr_box{{-2, 0}, {1, 1}};
    GridLayout layout{{1.0, 1.0}, {4u, 2u}, {0.0, 0.0}, amr_box};

    Mapper::Overrides ov;
    ov.cut_eps      = 1e-12;
    ov.inactive_eps = 0.0;
    auto classifier = Mapper::withDefaults(plane, layout, ov);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    auto const target_idx
        = physicalLocalIndex(layout, buffers.tags.getStatusFieldFromCentering(kCellC), 0u, 0u);
    auto const& ghost_cells = buffers.tags.getGhostDataFromCentering(kCellC);
    auto it                 = std::find_if(ghost_cells.begin(), ghost_cells.end(),
                                           [&](auto const& g) { return g.index == target_idx; });
    ASSERT_NE(it, ghost_cells.end()) << "Ghost cell for physical[0,0] not found in ghostCells";

    EXPECT_NEAR(it->mirrorPoint[0], 1.5, eps);
    EXPECT_NEAR(it->mirrorPoint[1], 0.5, eps);
    EXPECT_NEAR(it->normal[0], 1.0, eps);
    EXPECT_NEAR(it->normal[1], 0.0, eps);
    EXPECT_TRUE(it->mirrorIsInterpolable);
}

TEST(InnerBoundaryMeshClassifier, ghostFaceListIsNonEmpty)
{
    PHARE::core::PlaneInnerBoundary<2> plane{"plane", {0.0, 0.0}, {1.0, 0.0}};
    PHARE::core::Box<int, 2> amr_box{{-2, 0}, {1, 1}};
    GridLayout layout{{1.0, 1.0}, {4u, 2u}, {0.0, 0.0}, amr_box};

    Mapper::Overrides ov;
    ov.cut_eps      = 1e-12;
    ov.inactive_eps = 0.0;
    auto classifier = Mapper::withDefaults(plane, layout, ov);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    EXPECT_FALSE(buffers.tags.getGhostDataFromCentering(kFaceXC).empty());
    EXPECT_FALSE(buffers.tags.getGhostDataFromCentering(kFaceYC).empty());
}

TEST(InnerBoundaryMeshClassifier, ghostCellMirrorsAreInPatch)
{
    PHARE::core::PlaneInnerBoundary<2> plane{"plane", {0.0, 0.0}, {1.0, 0.0}};
    PHARE::core::Box<int, 2> amr_box{{-2, 0}, {1, 1}};
    GridLayout layout{{1.0, 1.0}, {4u, 2u}, {0.0, 0.0}, amr_box};

    Mapper::Overrides ov;
    ov.cut_eps      = 1e-12;
    ov.inactive_eps = 0.0;
    auto classifier = Mapper::withDefaults(plane, layout, ov);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    auto const& ghost_cells = buffers.tags.getGhostDataFromCentering(kCellC);
    ASSERT_FALSE(ghost_cells.empty());

    auto const& dx        = layout.meshSize();
    auto const& amrBox    = layout.AMRBox();
    auto inPhysicalDomain = [&](auto const& point) {
        for (auto d = 0u; d < 2u; ++d)
        {
            int const iCell = static_cast<int>(std::floor(point[d] / dx[d]));
            if (iCell < amrBox.lower[d] || iCell > amrBox.upper[d])
                return false;
        }
        return true;
    };

    std::size_t interpolable_in_physical = 0;
    for (auto const& g : ghost_cells)
    {
        if (inPhysicalDomain(g.mirrorPoint))
        {
            EXPECT_TRUE(g.mirrorIsInterpolable)
                << "Ghost cell whose mirror lies in the physical domain must be interpolable";
            ++interpolable_in_physical;
        }
    }
    EXPECT_GT(interpolable_in_physical, 0u)
        << "At least one ghost mirror must land in the physical domain";
}

TEST(InnerBoundaryMeshClassifier, underResolvedSphereProducesDegradedElements)
{
    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.05, 0.05}, 1.0};
    GridLayout layout{
        {1.0, 1.0}, {12u, 12u}, {-6., -6.}, PHARE::core::Box<int, 2>{{-6, -6}, {5, 5}}};
    auto classifier = Mapper::withDefaults(sphere, layout);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    EXPECT_FALSE(buffers.tags.getDegradedElemsFromCentering(kCellC).empty())
        << "an under-resolved sphere must emit degraded cell elements";
}

TEST(InnerBoundaryMeshClassifier, resolvedSphereProducesSecondOrderBand)
{
    auto const ng = GridLayout::options.field_ghost_width;

    double const dx           = 1.0;
    double const radius       = (static_cast<double>(ng) + 2.0) * dx;
    auto const half           = static_cast<std::uint32_t>(std::ceil(radius / dx)) + ng + 2u;
    std::uint32_t const ncell = 2u * half;
    double const origin       = -static_cast<double>(half) * dx;

    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.05, 0.05}, radius};
    auto const lower = -static_cast<int>(half);
    GridLayout layout{{dx, dx},
                      {ncell, ncell},
                      {origin, origin},
                      PHARE::core::Box<int, 2>{{lower, lower}, {-lower - 1, -lower - 1}}};
    auto classifier = Mapper::withDefaults(sphere, layout);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    EXPECT_FALSE(buffers.tags.getDegradedElemsFromCentering(kCellC).empty())
        << "a resolved sphere must emit a second-order band";
    EXPECT_FALSE(buffers.tags.getGhostDataFromCentering(kCellC).empty());
}

template<typename FieldT>
PHARE::core::Point<double, 2> elementCoordinates(GridLayout const& layout, FieldT const& field,
                                                 PHARE::core::Point<std::uint32_t, 2> const& idx)
{
    using PHARE::core::Direction;
    auto const centering = GridLayout::centering(field);
    auto const& dx       = layout.meshSize();
    PHARE::core::Point<double, 2> coords;
    for (auto d = 0u; d < 2u; ++d)
    {
        auto const start = layout.physicalStartIndex(field, d == 0 ? Direction::X : Direction::Y);
        auto const shift = centering[d] == PHARE::core::QtyCentering::dual ? 0.5 : 0.;
        coords[d]        = layout.origin()[d]
                    + (static_cast<double>(idx[d]) - static_cast<double>(start) + shift) * dx[d];
    }
    return coords;
}

TEST(InnerBoundaryMeshClassifier, degradedListsFilledWhenResolved)
{
    double const dx           = 1.0;
    double const radius       = 20. * dx;
    std::uint32_t const ncell = 60u;
    double const origin       = -30. * dx;

    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.05, 0.05}, radius};
    GridLayout layout{
        {dx, dx}, {ncell, ncell}, {origin, origin}, PHARE::core::Box<int, 2>{{-30, -30}, {29, 29}}};
    auto classifier = Mapper::withDefaults(sphere, layout);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    double const reach
        = (4. + static_cast<double>(reconstructionNghosts) + 1.) * dx * std::sqrt(2.);
    for (std::size_t i = 0; i < MeshData::num_elem_types; ++i)
    {
        auto const centering = MeshData::idxToCentering(i);
        auto const& degraded = buffers.tags.getDegradedElemsFromCentering(centering);
        EXPECT_FALSE(degraded.empty()) << "element type " << i;
        auto const& status = buffers.tags.getStatusFieldFromCentering(centering);
        for (auto const& elem : degraded)
            EXPECT_LE(
                std::abs(sphere.signedDistance(elementCoordinates(layout, status, elem.index))),
                reach);
    }
    EXPECT_FALSE(buffers.tags.getGhostDataFromCentering(kCellC).empty());
}

TEST(InnerBoundaryMeshClassifier, degradedListsFilledWhenUnderResolved)
{
    double const dx           = 1.0;
    double const radius       = 3. * dx;
    std::uint32_t const ncell = 40u;
    double const origin       = -20. * dx;

    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.05, 0.05}, radius};
    GridLayout layout{
        {dx, dx}, {ncell, ncell}, {origin, origin}, PHARE::core::Box<int, 2>{{-20, -20}, {19, 19}}};
    auto classifier = Mapper::withDefaults(sphere, layout);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    double const reach
        = (static_cast<double>(reconstructionNghosts) + 1. + 2.) * dx * std::sqrt(2.);

    for (auto const& centering : {kFaceXC, kFaceYC})
    {
        auto const& degraded = buffers.tags.getDegradedElemsFromCentering(centering);
        EXPECT_FALSE(degraded.empty());

        auto const& status = buffers.tags.getStatusFieldFromCentering(centering);
        for (auto const& elem : degraded)
        {
            auto const coords = elementCoordinates(layout, status, elem.index);
            EXPECT_LE(std::abs(sphere.signedDistance(coords)), reach);
        }
    }
}

TEST(InnerBoundaryMeshClassifier, underResolvedSphereCenteredOnANodeClassifies)
{
    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.0, 0.0}, 1.5};
    GridLayout layout{
        {1.0, 1.0}, {12u, 12u}, {-6., -6.}, PHARE::core::Box<int, 2>{{-6, -6}, {5, 5}}};
    auto classifier = Mapper::withDefaults(sphere, layout);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    EXPECT_NO_THROW(classifier(layout, buffers.tags));
    EXPECT_FALSE(buffers.tags.getGhostDataFromCentering(kCellC).empty());
}

template<typename Layout>
Layout squareLayout(int lower, std::uint32_t ncell)
{
    auto const upper = lower + static_cast<int>(ncell) - 1;
    return Layout{{1.0, 1.0},
                  {ncell, ncell},
                  {static_cast<double>(lower), static_cast<double>(lower)},
                  PHARE::core::Box<int, 2>{{lower, lower}, {upper, upper}}};
}

template<typename MapperT, typename Layout>
void expectDiamondStencilOfEvolvedCellsNeverReachesInactive(double radius, int reach)
{
    using PHARE::core::Direction;
    using PHARE::core::ElemStatus;
    using PHARE::core::toDouble;

    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.05, 0.05}, radius};
    auto const layout = squareLayout<Layout>(-20, 40u);
    auto classifier   = MapperT::withDefaults(sphere, layout);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    auto const& cells = buffers.tags.getStatusFieldFromCentering(kCellC);
    auto const x0     = layout.physicalStartIndex(cells, Direction::X);
    auto const x1     = layout.physicalEndIndex(cells, Direction::X);
    auto const y0     = layout.physicalStartIndex(cells, Direction::Y);
    auto const y1     = layout.physicalEndIndex(cells, Direction::Y);

    std::size_t reached = 0;
    for (auto i = x0; i <= x1; ++i)
        for (auto j = y0; j <= y1; ++j)
        {
            auto const s = cells(i, j);
            if (s != toDouble(ElemStatus::Fluid) and s != toDouble(ElemStatus::Cut))
                continue;
            for (int di = -reach; di <= reach; ++di)
                for (int dj = -reach; dj <= reach; ++dj)
                    if (std::abs(di) + std::abs(dj) <= reach
                        and cells(i + di, j + dj) == toDouble(ElemStatus::Inactive))
                        ++reached;
        }
    EXPECT_EQ(reached, 0u) << "radius " << radius;
}

TEST(InnerBoundaryMeshClassifier, schemeIsSecondOrderOnResolvedWenozLevel)
{
    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.05, 0.05}, 20.0};
    auto const layout = squareLayout<GridLayout>(-30, 60u);
    auto const params = Mapper::withDefaults(sphere, layout).params();

    EXPECT_EQ(params.scheme, PHARE::core::NearBodyScheme::SecondOrder);
    EXPECT_EQ(params.nghosts, 2u);
}

TEST(InnerBoundaryMeshClassifier, schemeIsFirstOrderWhenUnderResolved)
{
    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.05, 0.05}, 2.0};
    auto const layout = squareLayout<GridLayout>(-20, 40u);
    auto const params = Mapper::withDefaults(sphere, layout).params();

    EXPECT_EQ(params.scheme, PHARE::core::NearBodyScheme::FirstOrder);
    EXPECT_EQ(params.nghosts, 1u);
}

TEST(InnerBoundaryMeshClassifier, underResolvedThresholdIsThreeAndAHalfCells)
{
    auto const layout = squareLayout<GridLayout>(-20, 40u);

    PHARE::core::SphereInnerBoundary<2> below{"sphere", {0.05, 0.05}, 3.4};
    EXPECT_EQ(Mapper::withDefaults(below, layout).params().scheme,
              PHARE::core::NearBodyScheme::FirstOrder);

    PHARE::core::SphereInnerBoundary<2> above{"sphere", {0.05, 0.05}, 3.6};
    EXPECT_EQ(Mapper::withDefaults(above, layout).params().scheme,
              PHARE::core::NearBodyScheme::SecondOrder);
}

TEST(InnerBoundaryMeshClassifier, linearReconstructionHasNoBand)
{
    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.05, 0.05}, 20.0};
    auto const layout = squareLayout<LinearGridLayout>(-30, 60u);
    auto const params = LinearMapper::withDefaults(sphere, layout).params();

    EXPECT_EQ(params.scheme, PHARE::core::NearBodyScheme::None);
    EXPECT_EQ(params.nghosts, 2u);
}

TEST(InnerBoundaryMeshClassifier, diamondStencilOfEvolvedCellsNeverReachesInactive)
{
    for (double radius : {7.3, 9.7, 12.3})
    {
        expectDiamondStencilOfEvolvedCellsNeverReachesInactive<Mapper, GridLayout>(radius, 2);
        expectDiamondStencilOfEvolvedCellsNeverReachesInactive<LinearMapper, LinearGridLayout>(
            radius, 2);
    }
}

std::set<std::pair<std::uint32_t, std::uint32_t>> listedSet(auto const& degraded)
{
    std::set<std::pair<std::uint32_t, std::uint32_t>> listed;
    for (auto const& elem : degraded)
        listed.insert({elem.index[0], elem.index[1]});
    return listed;
}

TEST(InnerBoundaryMeshClassifier, secondOrderBandCoversWenozStencils)
{
    using PHARE::core::Direction;
    using PHARE::core::ElemStatus;
    using PHARE::core::toDouble;

    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.05, 0.05}, 20.0};
    auto const layout = squareLayout<GridLayout>(-30, 60u);
    auto classifier   = Mapper::withDefaults(sphere, layout);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    auto const& cells = buffers.tags.getStatusFieldFromCentering(kCellC);
    auto nearBody     = [&](int i, int j) {
        auto const s = cells(static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j));
        return s == toDouble(ElemStatus::Cut) or s == toDouble(ElemStatus::Ghost);
    };

    auto checkFaces = [&](auto const& centering, int axis) {
        auto const& status = buffers.tags.getStatusFieldFromCentering(centering);
        auto const listed  = listedSet(buffers.tags.getDegradedElemsFromCentering(centering));
        auto const x0      = static_cast<int>(layout.physicalStartIndex(status, Direction::X));
        auto const x1      = static_cast<int>(layout.physicalEndIndex(status, Direction::X));
        auto const y0      = static_cast<int>(layout.physicalStartIndex(status, Direction::Y));
        auto const y1      = static_cast<int>(layout.physicalEndIndex(status, Direction::Y));
        std::size_t missed = 0;
        for (int i = x0; i <= x1; ++i)
            for (int j = y0; j <= y1; ++j)
            {
                bool touches = false;
                for (int k = -3; k <= 2; ++k)
                    touches = touches or (axis == 0 ? nearBody(i + k, j) : nearBody(i, j + k));
                if (touches
                    and !listed.contains(
                        {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)}))
                    ++missed;
            }
        EXPECT_EQ(missed, 0u) << "axis " << axis;
    };
    checkFaces(kFaceXC, 0);
    checkFaces(kFaceYC, 1);

    auto const& nodes  = buffers.tags.getStatusFieldFromCentering(kNodeC);
    auto const listed  = listedSet(buffers.tags.getDegradedElemsFromCentering(kNodeC));
    auto const x0      = static_cast<int>(layout.physicalStartIndex(nodes, Direction::X));
    auto const x1      = static_cast<int>(layout.physicalEndIndex(nodes, Direction::X));
    auto const y0      = static_cast<int>(layout.physicalStartIndex(nodes, Direction::Y));
    auto const y1      = static_cast<int>(layout.physicalEndIndex(nodes, Direction::Y));
    std::size_t missed = 0;
    for (int i = x0; i <= x1; ++i)
        for (int j = y0; j <= y1; ++j)
        {
            bool touches = false;
            for (int di = -3; di <= 2; ++di)
                for (int dj = -3; dj <= 2; ++dj)
                    touches = touches or nearBody(i + di, j + dj);
            if (touches
                and !listed.contains(
                    {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)}))
                ++missed;
        }
    EXPECT_EQ(missed, 0u) << "nodes";
}

TEST(InnerBoundaryMeshClassifier, secondOrderBandFacesRespectStencilMargin)
{
    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {2.05, 2.05}, 6.0};
    auto const layout = squareLayout<GridLayout>(0, 12u);
    auto classifier   = Mapper::withDefaults(sphere, layout);
    ASSERT_EQ(classifier.params().scheme, PHARE::core::NearBodyScheme::SecondOrder);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    for (auto const& [centering, axis] : {std::pair{kFaceXC, 0u}, std::pair{kFaceYC, 1u}})
    {
        auto const& degraded = buffers.tags.getDegradedElemsFromCentering(centering);
        EXPECT_FALSE(degraded.empty());
        auto const shape   = buffers.tags.getStatusFieldFromCentering(centering).shape();
        bool inGhostRegion = false;
        for (auto const& elem : degraded)
        {
            EXPECT_GE(elem.index[axis], 2u);
            EXPECT_LE(elem.index[axis] + 3u, shape[axis]);
            inGhostRegion = inGhostRegion or elem.index[axis] < 4u;
        }
        EXPECT_TRUE(inGhostRegion) << "band must reach the ghost region for this test to bite";
    }
}

TEST(InnerBoundaryMeshClassifier, diamondStencilsOfEvolvedCellsNeverReachInactive3D)
{
    using PHARE::core::Direction;
    using PHARE::core::ElemStatus;
    using PHARE::core::toDouble;
    constexpr int reach = 2;

    for (auto const& center : {PHARE::core::Point<double, 3>{0.05, 0.05, 0.05},
                               PHARE::core::Point<double, 3>{0.3, 0.7, 0.2}})
        for (double radius : {7.3, 9.7})
        {
            PHARE::core::SphereInnerBoundary<3> sphere{"sphere", center, radius};
            auto const layout = cubeLayout(-20, 40u);
            auto classifier   = Mapper3D::withDefaults(sphere, layout);
            ASSERT_EQ(classifier.params().nghosts, 2u);

            InnerBoundaryMeshClassifierBuffers buffers{layout};
            classifier(layout, buffers.tags);

            auto const& cells = buffers.tags.getStatusFieldFromCentering(kCell3C);
            auto const lo     = layout.physicalStartIndex(cells, Direction::X);
            auto const hi     = layout.physicalEndIndex(cells, Direction::X);

            std::size_t reached = 0;
            for (auto i = lo; i <= hi; ++i)
                for (auto j = lo; j <= hi; ++j)
                    for (auto k = lo; k <= hi; ++k)
                    {
                        auto const s = cells(i, j, k);
                        if (s != toDouble(ElemStatus::Fluid) and s != toDouble(ElemStatus::Cut))
                            continue;
                        for (int di = -reach; di <= reach; ++di)
                            for (int dj = -reach; dj <= reach; ++dj)
                                for (int dk = -reach; dk <= reach; ++dk)
                                    if (std::abs(di) + std::abs(dj) + std::abs(dk) <= reach
                                        and cells(i + di, j + dj, k + dk)
                                                == toDouble(ElemStatus::Inactive))
                                        ++reached;
                    }
            EXPECT_EQ(reached, 0u) << "radius " << radius << " center " << center[0];
        }
}

TEST(InnerBoundaryMeshClassifier, secondOrderCellBandIsChebyshevDilation3D)
{
    using PHARE::core::Direction;
    using PHARE::core::ElemStatus;
    using PHARE::core::toDouble;

    PHARE::core::SphereInnerBoundary<3> sphere{"sphere", {0.3, 0.7, 0.2}, 9.7};
    auto const layout = cubeLayout(-15, 30u);
    auto classifier   = Mapper3D::withDefaults(sphere, layout);
    ASSERT_EQ(classifier.params().scheme, PHARE::core::NearBodyScheme::SecondOrder);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    auto const& cells = buffers.tags.getStatusFieldFromCentering(kCell3C);
    auto const shape  = cells.shape();
    std::set<std::array<std::uint32_t, 3>> listed;
    for (auto const& elem : buffers.tags.getDegradedElemsFromCentering(kCell3C))
        listed.insert({elem.index[0], elem.index[1], elem.index[2]});

    auto const lo = static_cast<int>(layout.physicalStartIndex(cells, Direction::X));
    auto const hi = static_cast<int>(layout.physicalEndIndex(cells, Direction::X));
    auto seed     = [&](int i, int j, int k) {
        auto const s = cells(static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j),
                                 static_cast<std::uint32_t>(k));
        return s == toDouble(ElemStatus::Cut) or s == toDouble(ElemStatus::Ghost);
    };
    auto inBounds = [&](int v, std::size_t d) { return v >= 0 and v < static_cast<int>(shape[d]); };

    std::size_t mismatches = 0, expectedCount = 0;
    for (int i = lo; i <= hi; ++i)
        for (int j = lo; j <= hi; ++j)
            for (int k = lo; k <= hi; ++k)
            {
                bool near = false;
                for (int a = -3; a <= 3 and !near; ++a)
                    for (int b = -3; b <= 3 and !near; ++b)
                        for (int c = -3; c <= 3 and !near; ++c)
                            if (inBounds(i + a, 0) and inBounds(j + b, 1) and inBounds(k + c, 2))
                                near = seed(i + a, j + b, k + c);
                expectedCount += near ? 1 : 0;
                bool const isListed
                    = listed.contains({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j),
                                       static_cast<std::uint32_t>(k)});
                mismatches += (near != isListed) ? 1 : 0;
            }
    EXPECT_GT(expectedCount, 0u);
    EXPECT_EQ(mismatches, 0u);
}

TEST(InnerBoundaryMeshClassifier, secondOrderBandFacesRespectStencilMargin3D)
{
    using PHARE::core::QtyCentering;

    PHARE::core::SphereInnerBoundary<3> sphere{"sphere", {2.05, 2.05, 2.05}, 6.0};
    auto const layout = cubeLayout(0, 12u);
    auto classifier   = Mapper3D::withDefaults(sphere, layout);
    ASSERT_EQ(classifier.params().scheme, PHARE::core::NearBodyScheme::SecondOrder);

    InnerBoundaryMeshClassifierBuffers buffers{layout};
    classifier(layout, buffers.tags);

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        std::array<QtyCentering, 3> centering{QtyCentering::dual, QtyCentering::dual,
                                              QtyCentering::dual};
        centering[axis]      = QtyCentering::primal;
        auto const& degraded = buffers.tags.getDegradedElemsFromCentering(centering);
        EXPECT_FALSE(degraded.empty());
        auto const shape   = buffers.tags.getStatusFieldFromCentering(centering).shape();
        bool inGhostRegion = false;
        for (auto const& elem : degraded)
        {
            EXPECT_GE(elem.index[axis], 2u);
            EXPECT_LE(elem.index[axis] + 3u, shape[axis]);
            inGhostRegion = inGhostRegion or elem.index[axis] < 4u;
        }
        EXPECT_TRUE(inGhostRegion) << "axis " << axis;
    }
}

TEST(InnerBoundaryMeshClassifier, decompositionInvariantSecondOrder3D)
{
    for (double const dx : {1.0, 0.5})
    {
        PHARE::core::SphereInnerBoundary<3> sphere{
            "sphere", {0.3 * dx, 0.7 * dx, 0.2 * dx}, 9.7 * dx};
        auto const big = boxLayout<GridLayout3D>(-32, 64u, dx);
        ASSERT_EQ(Mapper3D::withDefaults(sphere, big).params().scheme,
                  PHARE::core::NearBodyScheme::SecondOrder);
        expectSameClassification<Mapper3D>(sphere, big, tiling<GridLayout3D>(-16, 15, 8u, dx));
    }
}

TEST(InnerBoundaryMeshClassifier, decompositionInvariantUnderResolved3D)
{
    PHARE::core::SphereInnerBoundary<3> sphere{"sphere", {0.3, 0.7, 0.2}, 3.2};
    auto const big = boxLayout<GridLayout3D>(-32, 64u, 1.0);
    ASSERT_EQ(Mapper3D::withDefaults(sphere, big).params().scheme,
              PHARE::core::NearBodyScheme::FirstOrder);
    expectSameClassification<Mapper3D>(sphere, big, tiling<GridLayout3D>(-16, 15, 8u, 1.0));
}

TEST(InnerBoundaryMeshClassifier, decompositionInvariant2D)
{
    PHARE::core::SphereInnerBoundary<2> sphere{"sphere", {0.3, 0.7}, 9.7};
    auto const big = boxLayout<GridLayout>(-32, 64u, 1.0);
    ASSERT_EQ(Mapper::withDefaults(sphere, big).params().scheme,
              PHARE::core::NearBodyScheme::SecondOrder);
    expectSameClassification<Mapper>(sphere, big, tiling<GridLayout>(-16, 15, 8u, 1.0));
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
