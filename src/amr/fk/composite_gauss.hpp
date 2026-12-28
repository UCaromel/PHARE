#ifndef PHARE_AMR_FK_COMPOSITE_GAUSS_HPP
#define PHARE_AMR_FK_COMPOSITE_GAUSS_HPP

#include "core/numerics/krylov/conjugate_gradient.hpp"
#include "core/numerics/krylov/weighted_dot.hpp"

#include "amr/fk/composite_fill.hpp"
#include "amr/fk/composite_levels.hpp"
#include "amr/fk/composite_unknowns.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>


namespace PHARE::amr::fk
{
/**
 * @brief CompositeGauss gives the displacement of the electrons that restores Gauss's law
 * (GaussShift), over all the levels at once.
 *
 * With Qn the fill of node fields, G the gradient on each level taken on the unknowns of E, V and
 * Vn the volumes of the unknowns of E and of the nodes:
 *
 *     Vn r = - transpose(G Qn) V E / c^2 - transpose(Qn) rho
 *     transpose(G Qn) V (G Qn) psi = Vn (r - mean(r))
 *     d = Q [ (G Qn psi) / rho_e ]
 *
 * rho is what the particles of each patch deposited on the nodes it holds, times transpose(F) (or
 * FilterBridge) and the volume of its cells. As F Q grad = grad F Qn for the fills Q of E and Qn,
 * this is the charge whose change the current of the particles puts in E: any other gather of the
 * charge across a border leaves a residual that grows there.
 */
template<std::size_t dim>
class CompositeGauss
{
public:
    using Views  = CompositeFill<dim>::Views;
    using Vector = std::vector<double>;
    using Reduce = core::WeightedDot::Reduce;

    struct Arrays // with FillWidths::ghosts ghosts
    {
        // charge density: of all the particles, through transpose(F), and of the electrons, raw
        Views charge, electronCharge;
        Views psi;
        Views displacement; // as E
    };

    CompositeGauss(CompositeLevels<dim> const& levels, std::array<double, dim> const& meshSize,
                   Arrays arrays, Reduce reduce, std::function<double(double)> maxOverRanks,
                   FillWidths const widths = {})
        : arrays_{std::move(arrays)}
        , nodeFill_{levels, Quantity::node, widths}
        , electricFill_{levels, Quantity::electric}
        , nodes_{levels, Quantity::node, nodeFill_, arrays_.psi}
        , dot_{nodes_.weights(), std::move(reduce)}
        , maxOverRanks_{std::move(maxOverRanks)}
        , ones_(nodes_.size(), 1.)
        , nbrBorders_{levels.size() - 1}
    {
        setAll(arrays_.psi, 0.);
        domainVolume_ = dot_(ones_, ones_);
        findEdges_(levels, meshSize);
        findBorderNodes_(levels);
    }


    /** r, a charge density, on the unknown nodes. Overwrites `charge` */
    void residual(Views const& E, double const c2, Vector& r)
    {
        auto const& charge = arrays_.charge;
        timesCellVolumes(charge, -1.);
        addTransposedGradient_(-1. / c2, charge, [&](Edge const& edge) {
            return E[edge.level][edge.patch][edge.component].data[edge.at];
        });
        fromNodes_(charge, r);
    }


    /** sets the array `displacement`, from the charges deposited. Returns the iterations */
    std::size_t operator()(Views const& E, double const c2, std::size_t const maxIterations)
    {
        residual(E, c2, rhs_);
        auto const mean = dot_(rhs_, ones_) / domainVolume_;
        for (auto& r : rhs_)
            r -= mean;

        auto const report = core::conjugateGradient(
            [&](Vector const& in, Vector& out) { minusLaplacian_(in, out); }, dot_, rhs_, psi_,
            1e-13, maxIterations);
        nodes_.toViews(psi_, arrays_.psi);
        nodeFill_.fill(arrays_.psi);

        auto const& electrons = arrays_.electronCharge;
        timesCellVolumes(electrons, 1.);
        fromNodes_(electrons, rhs_);
        nodes_.toViews(rhs_, electrons);
        nodeFill_.fill(electrons);

        // where there are next to no electrons the shift is divided by a floor instead
        double largest = 0.;
        for (auto const rho : rhs_)
            largest = std::max(largest, std::abs(rho));
        auto const floor = 1e-3 * maxOverRanks_(largest);

        setAll(arrays_.displacement, 0.);
        for (auto const& edge : edges_)
        {
            auto const* const rho = electrons[edge.level][edge.patch][0].data + edge.node;
            auto const rhoE       = 0.5 * (rho[0] + rho[edge.stride]);
            arrays_.displacement[edge.level][edge.patch][edge.component].data[edge.at]
                = gradientOfPsi_(edge) / (std::abs(rhoE) > floor ? rhoE : -floor);
        }
        electricFill_.fill(arrays_.displacement);
        return report.iterations;
    }


    // over the nodes of this rank, to add over the ranks: a node of n patches counts 1/n in each
    struct SquaredResidual
    {
        double sum = 0., nodes = 0.;
        double rms() const { return nodes > 0. ? std::sqrt(sum / nodes) : 0.; }
    };
    static constexpr std::size_t nbrPlaces = 2; // on a border: all its nodes, those at its corners

    /** of r - mean(r), from the charges deposited: on all the nodes, then on each place of the
     * border of level 1, of level 2... Overwrites `charge` */
    std::vector<SquaredResidual> squaredResiduals(Views const& E, double const c2)
    {
        residual(E, c2, rhs_);
        auto const mean = dot_(rhs_, ones_) / domainVolume_;

        std::vector<SquaredResidual> all(1 + nbrPlaces * nbrBorders_);
        auto const add = [&](std::size_t const place, std::size_t const n) {
            auto const share = nodes_.weights()[n] / nodes_.volumes()[n];
            all[place].sum += share * (rhs_[n] - mean) * (rhs_[n] - mean);
            all[place].nodes += share;
        };
        for (std::size_t n = 0; n < rhs_.size(); ++n)
            add(0, n);
        for (auto const& [n, border, isCorner] : borderNodes_)
        {
            add(1 + nbrPlaces * border, n);
            if (isCorner)
                add(2 + nbrPlaces * border, n);
        }
        return all;
    }


    CompositeUnknowns<dim> const& nodes() const { return nodes_; }

    // one more reduction per call is not counted: the largest electron charge
    std::size_t reductions() const { return dot_.reductions(); }

    ExchangeCount count() const
    {
        auto count = nodeFill_.count();
        count += electricFill_.count();
        return count;
    }


private:
    struct Edge // an unknown of E along a direction of the grid
    {
        std::size_t level, patch, component;
        std::size_t at;           // in the array of E
        std::size_t node, stride; // its first node in the arrays of nodes, and from it to the other
        double volume, inverseMeshSize;
        bool isOwned; // one patch counts it
    };


    void findEdges_(CompositeLevels<dim> const& levels, std::array<double, dim> const& meshSize)
    {
        CompositeUnknowns<dim> const unknowns{levels, Quantity::electric, electricFill_,
                                              arrays_.displacement};
        std::size_t n = 0;
        Boxes<dim> owned;
        bool isFirst = true;
        std::array<std::size_t, 3> last{};
        unknowns.forEachSample([&](auto const l, auto const i, auto const c, auto const& sample) {
            auto const volume = unknowns.volumes()[n++];
            if (c >= dim)
                return;
            if (std::array const now{l, i, c}; isFirst or now != last)
            {
                owned   = levels.owned(l, levels[l].local[i], Centering<dim>{Quantity::electric, c},
                                       levels[l].shifts, [](auto const& box) { return box; });
                last    = now;
                isFirst = false;
            }
            auto next = sample;
            ++next[c];
            auto const& nodes = arrays_.psi[l][i][0];
            auto const node   = nodes.index(sample);
            edges_.push_back({l, i, c, arrays_.displacement[l][i][c].index(sample), node,
                              nodes.index(next) - node, volume, (1 << l) / meshSize[c],
                              contains(owned, sample)});
        });
    }

    struct BorderNode
    {
        std::size_t n, border; // entry in the vectors, coarser of the two levels
        bool isCorner;
    };

    // the nodes of a border are unknowns of the coarser level, with refined cells around: half of
    // them on a face (or where two boxes touch at a corner), more or less at a corner or a 3D edge
    void findBorderNodes_(CompositeLevels<dim> const& levels)
    {
        Centering<dim> const centering{Quantity::node, 0};
        auto constexpr nbrAround = std::size_t{1} << dim;
        std::size_t n            = 0;
        nodes_.forEachSample([&](auto const l, auto, auto, auto const& sample) {
            std::size_t notRefined = 0;
            for (auto const& cells : levels.notRefined(l, centering.cellsOf({sample, sample})))
                notRefined += cells.size();
            if (notRefined < nbrAround)
                borderNodes_.push_back({n, l, 2 * notRefined != nbrAround});
            ++n;
        });
    }

    double gradientOfPsi_(Edge const& edge) const
    {
        auto const* const psi = arrays_.psi[edge.level][edge.patch][0].data + edge.node;
        return edge.inverseMeshSize * (psi[edge.stride] - psi[0]);
    }

    // to += coef transpose(G) V f
    void addTransposedGradient_(double const coef, Views const& to, auto&& f) const
    {
        for (auto const& edge : edges_)
        {
            if (!edge.isOwned)
                continue;
            auto const given = coef * edge.volume * edge.inverseMeshSize * f(edge);
            auto* const node = to[edge.level][edge.patch][0].data + edge.node;
            node[edge.stride] += given;
            node[0] -= given;
        }
    }

    // out = Vn^-1 transpose(Qn) f
    void fromNodes_(Views const& f, Vector& out)
    {
        nodeFill_.transpose(f);
        nodes_.toVector(f, out);
        for (std::size_t n = 0; n < out.size(); ++n)
            out[n] /= nodes_.volumes()[n];
    }

    void minusLaplacian_(Vector const& in, Vector& out)
    {
        nodes_.toViews(in, arrays_.psi);
        nodeFill_.fill(arrays_.psi);
        setAll(arrays_.charge, 0.);
        addTransposedGradient_(1., arrays_.charge,
                               [&](Edge const& edge) { return gradientOfPsi_(edge); });
        fromNodes_(arrays_.charge, out);
    }


    Arrays arrays_;
    CompositeFill<dim> nodeFill_, electricFill_;
    CompositeUnknowns<dim> nodes_;
    core::WeightedDot dot_;
    std::function<double(double)> maxOverRanks_;
    Vector ones_, rhs_, psi_;
    double domainVolume_ = 0.;
    std::vector<Edge> edges_;
    std::size_t nbrBorders_;
    std::vector<BorderNode> borderNodes_;
};

} // namespace PHARE::amr::fk

#endif
