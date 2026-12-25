#ifndef PHARE_AMR_ION_PRESSURE_REFINE_PATCH_STRATEGY_HPP
#define PHARE_AMR_ION_PRESSURE_REFINE_PATCH_STRATEGY_HPP

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "core/def.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/point/point.hpp"
#include "core/utilities/box/box_spans.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/models/quantities/mhd_quantities.hpp"

#include "amr/utilities/box/amr_box.hpp"
#include "amr/resources_manager/amr_utils.hpp"
#include "amr/data/field/refine/field_refiner_kernel.hpp"

#include <SAMRAI/hier/Box.h>
#include <SAMRAI/hier/Patch.h>
#include <SAMRAI/hier/IntVector.h>
#include <SAMRAI/hier/BoxOverlap.h>
#include <SAMRAI/tbox/Dimension.h>
#include <SAMRAI/hier/RefineOperator.h>
#include <SAMRAI/xfer/RefinePatchStrategy.h>

#include <array>
#include <cmath>
#include <tuple>
#include <limits>
#include <memory>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace PHARE::amr
{

/**
 * @brief Refine operator that writes nothing: the schedule brings the coarse data of its item, over
 * the given stencil width, to a patch strategy, which computes the fine data. The fine values to
 * compute are those still NaN after the refine operators.
 */
class CoarseDataOnlyRefineOperator : public SAMRAI::hier::RefineOperator
{
public:
    explicit CoarseDataOnlyRefineOperator(int const stencilWidth)
        : SAMRAI::hier::RefineOperator{"CoarseDataOnlyRefineOperator"}
        , stencilWidth_{stencilWidth}
    {
    }

    NO_DISCARD int getOperatorPriority() const override { return 0; }

    NO_DISCARD SAMRAI::hier::IntVector
    getStencilWidth(SAMRAI::tbox::Dimension const& dim) const override
    {
        return SAMRAI::hier::IntVector{dim, stencilWidth_};
    }

    void refine(SAMRAI::hier::Patch&, SAMRAI::hier::Patch const&, int const, int const,
                SAMRAI::hier::BoxOverlap const&, SAMRAI::hier::IntVector const&) const override
    {
    }

private:
    int stencilWidth_;
};


/**
 * @brief The fine Etot1 of an MHD state ions are made from, rebuilt from the refined ion pressure.
 *
 * Pi = P - Pe is computed in the coarse cells and refined by `kernel`, the field kernel of the
 * run's limiter; the fine Etot1 is then Pi/(gamma-1) + Pe/(gamma-1) plus the kinetic and magnetic
 * energies, with the fine rho, rhoV and B1, which must be complete. With a limiter that keeps the
 * children of positive values positive, Pi > 0 in the fine cells when it is in every coarse cell of
 * the stencil, whatever Pe(rho) and the refined B1.
 *
 * Not conservative: the fine Etot1 do not average to the coarse one.
 *
 * `Conversion` holds the equation of state and the electron closure: cellState(rho, rhoV, B1,
 * Etot1) gives {P, Pe, Pi}, cellEtot1(rho, rhoV, B1, Pi) is its inverse
 * (MHDHybridSpawnPatchStrategy).
 */
template<typename GridLayoutT, typename GridT, typename Conversion>
class IonPressureRefiner
{
public:
    static constexpr std::size_t dimension = GridLayoutT::dimension;
    using Kernel_t                         = IFieldRefineKernel<GridLayoutT, GridT>;
    using Cell_t                           = core::Point<int, dimension>;

    //! the MHD state on a patch, B1 on the faces, and the ghost box of its cells
    struct State
    {
        GridT const& rho;
        std::array<GridT const*, 3> rhoV;
        std::array<GridT const*, 3> B1;
        GridT const& Etot1;
        SAMRAI::hier::Box ghostBox;
    };

    IonPressureRefiner(std::unique_ptr<Kernel_t> kernel, Conversion const& conversion)
        : kernel_{std::move(kernel)}
        , conversion_{conversion}
    {
    }

    NO_DISCARD int coarseStencilWidth() const { return kernel_->coarseStencilWidth(); }

    /**
     * @brief Computes the values of `fineEtot1`, the Etot1 of `fine`, that are NaN on the cells of
     * `fillBox` (AMR fine cells). onInvalid(cell, rho, state) is called for the coarse cell that
     * holds one of them if its rho or Pi is not positive, and must not return.
     */
    void operator()(State const& coarse, State const& fine, GridT& fineEtot1,
                    SAMRAI::hier::Box const& fillBox, SAMRAI::hier::IntVector const& ratio,
                    auto&& onInvalid) const
    {
        if (fillBox.empty())
            return;

        std::vector<Cell_t> unset;
        core::for_each_point(phare_box_from<dimension>(fillBox), [&](auto const& point) {
            Cell_t const cell{point};
            if (std::isnan(fineEtot1(local_(cell, fine.ghostBox))))
                unset.push_back(cell);
        });
        if (unset.empty())
            return;

        for (auto const& cell : unset)
        {
            auto const parent = toCoarseIndex<dimension>(cell);
            if (auto const [rho, state] = at(coarse, parent); !valid(rho, state))
                onInvalid(parent, rho, state);
        }

        auto stencil = fillBox;
        stencil.coarsen(ratio);
        stencil.grow(SAMRAI::hier::IntVector{fillBox.getDim(), coarseStencilWidth()});
        stencil = stencil * coarse.ghostBox;

        GridT Pi{"ionPressure", coarse.Etot1.physicalQuantity(), coarse.Etot1.shape(),
                 std::numeric_limits<double>::quiet_NaN()};
        core::for_each_point(phare_box_from<dimension>(stencil), [&](auto const& point) {
            Cell_t const cell{point};
            Pi(local_(cell, coarse.ghostBox)) = at(coarse, cell).second.Pi;
        });

        std::array<core::QtyCentering, dimension> centering;
        centering.fill(core::QtyCentering::dual);
        // the kernel writes the values still NaN only: Pi, in fineEtot1 until the next loop
        kernel_->refineBox(Pi, fineEtot1, fillBox, centering, fine.ghostBox, coarse.ghostBox,
                           ratio);

        for (auto const& cell : unset)
        {
            auto& value                = fineEtot1(local_(cell, fine.ghostBox));
            auto const [rho, rhoV, B1] = conserved_(fine, cell);
            value                      = conversion_.cellEtot1(rho, rhoV, B1, value);
        }
    }

    //! rho and the conversion of a cell of a state
    auto at(State const& state, Cell_t const& cell) const
    {
        auto const [rho, rhoV, B1] = conserved_(state, cell);
        return std::make_pair(
            rho, conversion_.cellState(rho, rhoV, B1, state.Etot1(local_(cell, state.ghostBox))));
    }

    static bool valid(double const rho, auto const& cellState)
    {
        return rho > 0 and cellState.Pi > 0;
    }

private:
    using Scalar = core::MHDQuantity::Scalar;

    static auto local_(Cell_t const& cell, SAMRAI::hier::Box const& ghostBox)
    {
        return AMRToLocal(cell, ghostBox).template as<std::uint32_t>();
    }

    // rho, rhoV and the B1 at the cell centre
    static auto conserved_(State const& state, Cell_t const& cell)
    {
        auto const local = local_(cell, state.ghostBox);
        auto const index
            = std::apply([](auto const... i) { return core::make_index(i...); }, local.toArray());
        auto const& [mx, my, mz] = state.rhoV;
        auto const& [bx, by, bz] = state.B1;
        return std::make_tuple(
            double{state.rho(local)},
            std::array<double, 3>{(*mx)(local), (*my)(local), (*mz)(local)},
            std::array<double, 3>{
                GridLayoutT::template project<Scalar::Bx, Scalar::rho>(*bx, index),
                GridLayoutT::template project<Scalar::By, Scalar::rho>(*by, index),
                GridLayoutT::template project<Scalar::Bz, Scalar::rho>(*bz, index)});
    }

    std::unique_ptr<Kernel_t> kernel_;
    Conversion const& conversion_;
};


/**
 * @brief Patch strategy that applies IonPressureRefiner to the MHD state of the first hybrid level.
 *
 * In the list of strategies of a schedule it comes after the magnetic one, which completes the
 * fine B1, and before the spawn, which reads the fine Etot1. The Etot1 item of the schedule has
 * the refine operator etot1Operator(). The coarse state is the one the schedule refines from,
 * interpolated in time when the fill is.
 *
 * It leaves the levels finer than `finestLevel` (the first hybrid level) as they are: the MHD state
 * a fill of the second hybrid level refines into that level is not read, and the coarse state there
 * is that of the first hybrid level, whose interior is not kept up to date.
 */
template<typename FieldDataT, typename VecFieldDataT, typename Conversion>
class IonPressureRefinePatchStrategy : public SAMRAI::xfer::RefinePatchStrategy
{
    using GridLayoutT = FieldDataT::gridlayout_type;
    using GridT       = FieldDataT::grid_type;
    using Refiner_t   = IonPressureRefiner<GridLayoutT, GridT, Conversion>;
    using State       = Refiner_t::State;

public:
    static constexpr std::size_t dimension = GridLayoutT::dimension;
    using Cell_t                           = Refiner_t::Cell_t;

    //! patch data ids of the state
    struct IDs
    {
        int rho, rhoV, Etot1, B1;
    };

    //! `conversion` must outlive this; its stopOnInvalidCoarseCell is called on a coarse cell with
    //! rho or Pi not positive
    IonPressureRefinePatchStrategy(std::unique_ptr<typename Refiner_t::Kernel_t> kernel,
                                   Conversion const& conversion, IDs const& ids,
                                   int const finestLevel)
        : refiner_{std::move(kernel), conversion}
        , conversion_{conversion}
        , ids_{ids}
        , finestLevel_{finestLevel}
    {
    }

    IDs const& ids() const { return ids_; }

    std::shared_ptr<SAMRAI::hier::RefineOperator> etot1Operator() const
    {
        return std::make_shared<CoarseDataOnlyRefineOperator>(refiner_.coarseStencilWidth());
    }

    void setPhysicalBoundaryConditions(SAMRAI::hier::Patch&, double,
                                       SAMRAI::hier::IntVector const&) override
    {
    }

    SAMRAI::hier::IntVector
    getRefineOpStencilWidth(SAMRAI::tbox::Dimension const& dim) const override
    {
        return SAMRAI::hier::IntVector{dim, refiner_.coarseStencilWidth()};
    }

    void preprocessRefine(SAMRAI::hier::Patch&, SAMRAI::hier::Patch const&,
                          SAMRAI::hier::Box const&, SAMRAI::hier::IntVector const&) override
    {
    }

    void postprocessRefine(SAMRAI::hier::Patch& fine, SAMRAI::hier::Patch const& coarse,
                           SAMRAI::hier::Box const& fine_box,
                           SAMRAI::hier::IntVector const& ratio) override
    {
        if (fine.getPatchLevelNumber() > finestLevel_)
            return;

        auto const fineState = stateOf_(fine);
        refiner_(stateOf_(coarse), fineState, FieldDataT::getField(fine, ids_.Etot1),
                 fine_box * fineState.ghostBox, ratio,
                 [&](Cell_t const& cell, double const rho, auto const& state) {
                     conversion_.stopOnInvalidCoarseCell(coarse.getPatchLevelNumber(), cell,
                                                         coarse.getPatchData(ids_.Etot1)->getTime(),
                                                         rho, state);
                 });
    }

    /**
     * @brief Calls visit(cell, rho, state) for the coarse cells other than the parent of the fine
     * `cell`, among those its refinement reads, whose rho or Pi is not positive.
     */
    void forEachInvalidNeighbour(SAMRAI::hier::Patch const& coarse, Cell_t const& cell,
                                 auto&& visit) const
    {
        auto const state  = stateOf_(coarse);
        auto const parent = toCoarseIndex<dimension>(cell);
        auto const width  = refiner_.coarseStencilWidth();
        auto const box    = core::Box<int, dimension>{parent - width, parent + width}
                         * phare_box_from<dimension>(state.ghostBox);
        if (!box)
            return;
        core::for_each_point(*box, [&](auto const& point) {
            Cell_t const neighbour{point};
            if (neighbour == parent)
                return;
            if (auto const [rho, s] = refiner_.at(state, neighbour); !Refiner_t::valid(rho, s))
                visit(neighbour, rho, s);
        });
    }

private:
    State stateOf_(SAMRAI::hier::Patch const& patch) const
    {
        auto const& rhoV = VecFieldDataT::getFields(patch, ids_.rhoV);
        auto const& B1   = VecFieldDataT::getFields(patch, ids_.B1);
        return {.rho  = FieldDataT::getField(patch, ids_.rho),
                .rhoV = {std::addressof(rhoV[0]), std::addressof(rhoV[1]), std::addressof(rhoV[2])},
                .B1   = {std::addressof(B1[0]), std::addressof(B1[1]), std::addressof(B1[2])},
                .Etot1    = FieldDataT::getField(patch, ids_.Etot1),
                .ghostBox = patch.getPatchData(ids_.Etot1)->getGhostBox()};
    }

    Refiner_t refiner_;
    Conversion const& conversion_;
    IDs ids_;
    int finestLevel_;
};

} // namespace PHARE::amr

#endif
