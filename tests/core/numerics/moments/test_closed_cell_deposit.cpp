#include "core/data/particles/particle.hpp"
#include "core/numerics/moments/closed_cell_deposit.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <map>
#include <vector>

/*
 * The shares of a particle in the cells around it (forEachShareInBlock), in 2D: at each order,
 * those of the B-spline of its deposit averaged over the corners of the cells, and nothing given
 * outside the block.
 */

using namespace PHARE::core;

using Cell   = std::array<int, 2>;
using Shares = std::map<Cell, double>;

template<std::size_t order>
Shares sharesOf(Particle<2> const& particle, auto const& inBlock)
{
    Shares shares;
    forEachShareInBlock<order>(particle, inBlock, [&](auto const& cell, double const share) {
        shares[{cell[0], cell[1]}] += share;
    });
    return shares;
}

// the B-spline of `order` at the distance x
double bSpline(std::size_t const order, double x)
{
    x = std::abs(x);
    if (order == 1)
        return x < 1 ? 1 - x : 0.;
    if (order == 2)
        return x < 0.5 ? 0.75 - x * x : x < 1.5 ? 0.5 * (1.5 - x) * (1.5 - x) : 0.;
    return x < 1 ? 2. / 3 - x * x + 0.5 * x * x * x : x < 2 ? (2 - x) * (2 - x) * (2 - x) / 6 : 0.;
}

std::vector<Particle<2>> const particles{{0.7, {4, -3}, {0.1, 0.8}, {1., 2., 3.}},
                                         {0.7, {4, -3}, {0.5, 0.5}, {1., 2., 3.}},
                                         {0.7, {4, -3}, {0., 0.999}, {1., 2., 3.}}};

template<std::size_t order>
void checkOrder()
{
    for (auto const& particle : particles)
    {
        auto const open = sharesOf<order>(particle, [](auto const&) { return true; });
        double total    = 0;
        for (auto const& [cell, share] : open)
        {
            double expected = 1;
            for (std::size_t d = 0; d < 2; ++d)
            {
                double const x = particle.iCell[d] + particle.delta[d];
                expected *= 0.5 * (bSpline(order, x - cell[d]) + bSpline(order, x - cell[d] - 1));
            }
            EXPECT_NEAR(share, expected, 1e-15);
            total += share;
        }
        EXPECT_NEAR(total, 1., 1e-15);

        // the block: the cells from that of the particle on, along x
        auto const inBlock = [](auto const& cell) { return cell[0] >= 4; };
        auto const closed  = sharesOf<order>(particle, inBlock);
        Shares expected;
        for (auto const& [cell, share] : open)
            expected[inBlock(cell) ? cell : particle.iCell] += share;
        ASSERT_EQ(closed.size(), expected.size());
        for (auto const& [cell, share] : closed)
        {
            EXPECT_GE(cell[0], 4);
            EXPECT_NEAR(share, expected.at(cell), 1e-15);
        }
    }
}

TEST(ClosedCellDeposit, SharesAreThoseOfTheDepositAndStayInTheBlockAtOrder1)
{
    checkOrder<1>();
}

TEST(ClosedCellDeposit, SharesAreThoseOfTheDepositAndStayInTheBlockAtOrder2)
{
    checkOrder<2>();
}

TEST(ClosedCellDeposit, SharesAreThoseOfTheDepositAndStayInTheBlockAtOrder3)
{
    checkOrder<3>();
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
