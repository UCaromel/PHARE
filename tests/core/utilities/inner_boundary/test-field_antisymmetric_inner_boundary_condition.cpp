#include "core/data/field/field.hpp"
#include "core/data/grid/gridlayout.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/inner_boundary/field_antisymmetric_inner_boundary_condition.hpp"
#include "core/inner_boundary/inner_boundary_mesh_classifier.hpp"
#include "core/models/quantities/mhd_quantities.hpp"
#include "core/utilities/box/box.hpp"

#include "gtest/gtest.h"
#include "tests/core/data/vecfield/test_vecfield_fixtures_mhd.hpp"
#include "tests/core/utilities/inner_boundary/inner_boundary_test_fixtures.hpp"
#include "tests/core/utilities/inner_boundary/plane_inner_boundary.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace
{
using namespace PHARE::core;

constexpr double eps = 1e-12;

using TestLayout  = IBTestGridLayout2D;
using Classifier  = InnerBoundaryMeshClassifier<2, TestLayout, MHDQuantity>;
using MeshData    = InnerBoundaryMeshData<2, MHDQuantity>;
using ScalarField = Field<2, MHDQuantity::Scalar, double>;

struct DummyState
{
};

using BC = FieldAntisymmetricInnerBoundaryCondition<VecFieldMHD<2>, TestLayout, DummyState>;

constexpr std::array<double, 3> E0{0.7, -0.2, 0.4};
constexpr std::array<double, 3> reflected{0.7, 0.2, -0.4};

struct Fixture
{
    PlaneInnerBoundary<2> plane{"plane", {0.3, 0.0}, {1.0, 0.0}};
    Box<int, 2> amr_box;
    TestLayout layout;

    std::vector<NdArrayVector<2, double>> elem_storages;
    NdArrayVector<2, double> phi_storage;
    GhostElemPack<2>::ghost_elem_array_type ghost_array{};
    GhostElemPack<2>::ghost_elem_array_type degraded_array{};
    MeshData meshData{"plane"};
    UsableVecFieldMHD<2> E;

    explicit Fixture(Box<int, 2> box)
        : amr_box{box}
        , layout{{1.0, 1.0},
                 {static_cast<std::uint32_t>(box.upper[0] - box.lower[0] + 1),
                  static_cast<std::uint32_t>(box.upper[1] - box.lower[1] + 1)},
                 {0.0, 0.0},
                 amr_box}
        , phi_storage{layout.allocSize(MHDQuantity::Scalar::NodeCentered)}
        , E{"E", layout, MHDQuantity::Vector::E}
    {
        ScalarField phi{meshData.signedDistanceAtNodes.name(), MHDQuantity::Scalar::NodeCentered,
                        phi_storage.data(), phi_storage.shape()};
        meshData.signedDistanceAtNodes.setBuffer(&phi);
        for (std::size_t i = 0; i < MeshData::num_elem_types; ++i)
            elem_storages.emplace_back(
                layout.allocSize(MeshData::scalarFromCentering(MeshData::idxToCentering(i))));
        for (std::size_t i = 0; i < MeshData::num_elem_types; ++i)
        {
            auto const qty = MeshData::scalarFromCentering(MeshData::idxToCentering(i));
            ScalarField tmp{meshData.elemStatus[i].name(), qty, elem_storages[i].data(),
                            elem_storages[i].shape()};
            meshData.elemStatus[i].setBuffer(&tmp);
        }
        meshData.ghostElemsData._data    = &ghost_array;
        meshData.degradedElemsData._data = &degraded_array;

        Classifier::Overrides ov;
        ov.cut_eps      = 1e-12;
        ov.inactive_eps = 0.0;
        Classifier::withDefaults(plane, layout, ov)(layout, meshData);

        for (auto c : {Component::X, Component::Y, Component::Z})
        {
            auto& f = E(c);
            for (auto i = 0u; i < f.shape()[0]; ++i)
                for (auto j = 0u; j < f.shape()[1]; ++j)
                    f(i, j) = E0[static_cast<std::size_t>(c)];
        }
    }

    bool allInterpolable(Point<double, 2> const& point) const
    {
        return BC::mirrorStencilAvailable(layout, point);
    }

    void poisonPatchGhosts()
    {
        for (auto c : {Component::X, Component::Y, Component::Z})
        {
            auto& f = E(c);
            for (auto i = 0u; i < f.shape()[0]; ++i)
                for (auto j = 0u; j < f.shape()[1]; ++j)
                {
                    bool const inside = i >= layout.physicalStartIndex(f, Direction::X)
                                        && i <= layout.physicalEndIndex(f, Direction::X)
                                        && j >= layout.physicalStartIndex(f, Direction::Y)
                                        && j <= layout.physicalEndIndex(f, Direction::Y);
                    if (!inside)
                        f(i, j) = std::numeric_limits<double>::quiet_NaN();
                }
        }
    }

    void apply()
    {
        BC bc;
        DummyState state;
        bc.apply(E, layout, meshData, InnerBCContext<DummyState>{state, state, 0.0, 0.0});
    }
};

} // namespace

TEST(FieldAntisymmetricInnerBoundaryCondition, interfaceValues)
{
    BC bc;
    EXPECT_EQ(bc.getType(), FieldInnerBoundaryConditionType::Antisymmetric);
    EXPECT_TRUE(bc.fillsNonInterpolableGhosts());
}

TEST(FieldAntisymmetricInnerBoundaryCondition, uniformFieldKeepsNormalFlipsTangential)
{
    for (auto const box : {Box<int, 2>{{-6, 0}, {5, 3}}, Box<int, 2>{{-6, 0}, {0, 3}}})
    {
        Fixture fix{box};
        fix.apply();

        std::size_t checked = 0;
        for (auto c : {Component::X, Component::Y, Component::Z})
        {
            auto const centering = TestLayout::centering(fix.E(c));
            for (auto const& g : fix.meshData.getGhostDataFromCentering(centering))
            {
                if (!fix.allInterpolable(g.mirrorPoint))
                    continue;
                ++checked;
                EXPECT_NEAR(fix.E(c)(g.index), reflected[static_cast<std::size_t>(c)], eps);
            }
        }
        EXPECT_GT(checked, 0u);
    }
}

TEST(FieldAntisymmetricInnerBoundaryCondition, nonInterpolableMirrorGivesZero)
{
    Fixture fix{Box<int, 2>{{-6, 0}, {0, 3}}};
    fix.apply();

    std::size_t checked = 0;
    for (auto c : {Component::X, Component::Y, Component::Z})
    {
        auto const centering = TestLayout::centering(fix.E(c));
        for (auto const& g : fix.meshData.getGhostDataFromCentering(centering))
        {
            if (fix.allInterpolable(g.mirrorPoint))
                continue;
            ++checked;
            EXPECT_EQ(fix.E(c)(g.index), 0.0);
        }
    }
    EXPECT_GT(checked, 0u);
}

TEST(FieldAntisymmetricInnerBoundaryCondition, fluidEdgesUntouched)
{
    Fixture fix{Box<int, 2>{{-6, 0}, {5, 3}}};
    fix.apply();

    std::size_t checked = 0;
    for (auto c : {Component::X, Component::Y, Component::Z})
    {
        auto const& f      = fix.E(c);
        auto const& status = fix.meshData.getStatusFieldFromCentering(TestLayout::centering(f));
        for (auto i = 0u; i < f.shape()[0]; ++i)
            for (auto j = 0u; j < f.shape()[1]; ++j)
            {
                if (status(i, j) != toDouble(ElemStatus::Fluid))
                    continue;
                ++checked;
                EXPECT_EQ(f(i, j), E0[static_cast<std::size_t>(c)]);
            }
    }
    EXPECT_GT(checked, 0u);
}

TEST(FieldAntisymmetricInnerBoundaryCondition, nonFiniteMirrorGivesFiniteGhosts)
{
    for (auto const box : {Box<int, 2>{{-6, 0}, {5, 3}}, Box<int, 2>{{-6, 0}, {0, 3}}})
    {
        Fixture fix{box};
        fix.poisonPatchGhosts();
        fix.apply();

        std::size_t checked = 0;
        for (auto c : {Component::X, Component::Y, Component::Z})
        {
            auto const& f = fix.E(c);
            for (auto const& g : fix.meshData.getGhostDataFromCentering(TestLayout::centering(f)))
            {
                bool const inside = g.index[0] >= fix.layout.physicalStartIndex(f, Direction::X)
                                    && g.index[0] <= fix.layout.physicalEndIndex(f, Direction::X)
                                    && g.index[1] >= fix.layout.physicalStartIndex(f, Direction::Y)
                                    && g.index[1] <= fix.layout.physicalEndIndex(f, Direction::Y);
                if (!inside)
                    continue;
                ++checked;
                EXPECT_TRUE(std::isfinite(f(g.index)))
                    << "component " << static_cast<int>(c) << " ghost (" << g.index[0] << ", "
                    << g.index[1] << ")";
            }
        }
        EXPECT_GT(checked, 0u);
    }
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
