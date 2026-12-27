#ifndef PHARE_AMR_FK_COMPOSITE_OPERATOR_HPP
#define PHARE_AMR_FK_COMPOSITE_OPERATOR_HPP

#include "amr/fk/composite_fill.hpp"
#include "amr/fk/composite_levels.hpp"
#include "amr/fk/composite_volumes.hpp"
#include "amr/fk/level_exchange.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <tuple>
#include <utility>
#include <vector>


namespace PHARE::amr::fk
{
/** fn(level, local patch, component) */
template<std::size_t dim>
void forEachArray(CompositeLevels<dim> const& levels, Quantity const quantity, auto&& fn)
{
    for (std::size_t l = 0; l < levels.size(); ++l)
        for (std::size_t i = 0; i < levels[l].local.size(); ++i)
            for (std::size_t c = 0; c < nbrComponents(quantity); ++c)
                fn(l, i, c);
}


/** Gives all the patches holding a sample of level l the value its owner has. For initial values:
 * a function of the position is not the same to the last bit on both sides of the domain. */
template<std::size_t dim>
void copyFromOwners(CompositeLevels<dim> const& levels, std::size_t const l,
                    Quantity const quantity, LevelViews<dim> const& f)
{
    auto const centering = [&](auto c) { return Centering<dim>{quantity, c}; };
    auto const& patches  = levels[l].patches;
    LevelExchange<dim> exchange{
        patches,
        patches,
        levels[l].shifts,
        nbrComponents(quantity),
        levels.rank(),
        [&](auto p, auto c) { return Boxes<dim>{centering(c).samplesOf(patches[p].box)}; },
        [&](auto q, auto c) {
            return levels.owned(l, q, centering(c), levels[l].shifts,
                                [](auto const& box) { return box; });
        }};
    exchange(f, f, LevelExchange<dim>::Mode::copy);
}


/**
 * @brief CompositeOperator is the implicit equation of E over all the levels at once. With Q the
 * fill (CompositeFill), C the curl on each level, V the volumes of the E unknowns and D those of
 * the faces that are advanced (composite_volumes.hpp), it applies
 *
 *     1 + V^-1 [ (c dt/2)^2 transpose(C Q) D (C Q)  +  (c^2 dt/2) transpose(Q) R Q ]
 *
 * R being the response of the particles: for each level, F and the mass matrix of its patches,
 * times the volume of its cells. It is symmetric, but for the rotation in R, in the scalar product
 * where an unknown weighs its volume, weights(): the scaling the solver needs.
 *
 * Vectors hold the unknowns of the patches of this rank: level, patch, component. An unknown shared
 * by patches has one entry in each, all with the same bits.
 *
 * Volumes are in cells of level 0. The curl only needs the samples of a patch, without ghosts: each
 * face counts on one patch, and the transposed fill adds what the patches give to a sample.
 */
template<std::size_t dim>
class CompositeOperator
{
public:
    using Views  = CompositeFill<dim>::Views;
    using Vector = std::vector<double>;

    /** J = transpose(F) M F E for the arrays the operator works on, per unit of volume. Empty: no
     * particles */
    using Response = std::function<void()>;

    struct Work // arrays with FillWidths::ghosts ghosts
    {
        Views E, J;
    };

    /** meshSize: of level 0. volumeOf: tests only, see magneticVolume */
    CompositeOperator(CompositeLevels<dim> const& levels, std::array<double, dim> const& meshSize,
                      Work work, auto&& volumeOf)
        : levels_{levels}
        , work_{std::move(work)}
        , fill_{levels, Quantity::electric}
    {
        for (std::size_t l = 0; l < levels.size(); ++l)
        {
            cellVolumes_.push_back(1. / (std::size_t{1} << (dim * l)));
            auto& inverse = inverseMeshSizes_.emplace_back();
            for (std::size_t d = 0; d < dim; ++d)
                inverse[d] = (1 << l) / meshSize[d];
        }
        findUnknowns_();
        findFaces_(volumeOf);
    }

    CompositeOperator(CompositeLevels<dim> const& levels, std::array<double, dim> const& meshSize,
                      Work work)
        : CompositeOperator{levels, meshSize, std::move(work), magneticVolume<dim>}
    {
    }


    std::size_t size() const { return volumes_.size(); }

    // of the unknowns, over the number of patches holding them
    Vector const& weights() const { return weights_; }


    void toVector(Views const& f, Vector& values) const
    {
        values.resize(size());
        forEachUnknown_([&](std::size_t const n, View<dim> const& view,
                            std::size_t const at) { values[n] = view.data[at]; },
                        f);
    }

    // on the unknowns only
    void toViews(Vector const& values, Views const& f) const
    {
        forEachUnknown_([&](std::size_t const n, View<dim> const& view,
                            std::size_t const at) { view.data[at] = values[n]; },
                        f);
    }

    // E on all the samples the curls and the particles read
    void fillE(Vector const& values, Views const& E)
    {
        toViews(values, E);
        fill_.fill(E);
    }


    // out = operator(in). curlCoef = (c dt/2)^2, massCoef = c^2 dt/2
    void apply(Vector const& in, Vector& out, double const curlCoef, double const massCoef,
               Response const& response)
    {
        fillE(in, work_.E);
        if (response)
        {
            response();
            timesCellVolumes_(massCoef);
        }
        else
            zeroJ_();

        forEachPatch_([&](std::size_t const l, std::size_t const i, Faces const& faces) {
            auto const& inverse = inverseMeshSizes_[l];
            for (auto const& face : faces.weighted)
                addTransposedCurl_(face, faces, inverse, work_.J[l][i],
                                   curlCoef * face.volume
                                       * curlAt_(face, faces, inverse, work_.E[l][i]));
        });
        fromJ_(in, out);
    }


    // out = in + coef V^-1 transpose(C Q) D B: Ampere's law without current
    void addCurlB(Vector const& in, Views const& B, double const coef, Vector& out)
    {
        zeroJ_();
        forEachPatch_([&](std::size_t const l, std::size_t const i, Faces const& faces) {
            for (auto const& face : faces.weighted)
                addTransposedCurl_(face, faces, inverseMeshSizes_[l], work_.J[l][i],
                                   coef * face.volume * B[l][i][face.component].data[face.b]);
        });
        fromJ_(in, out);
    }


    // out = in + coef V^-1 transpose(Q) J, J being what the patches deposited in the work array, a
    // density
    void addDeposit(Vector const& in, double const coef, Vector& out)
    {
        timesCellVolumes_(coef);
        fromJ_(in, out);
    }


    // to = from - dt curl E on the faces that are advanced: not on those a finer level covers. E is
    // filled. to may be from
    void faraday(Views const& from, Views const& E, Views const& to, double const dt) const
    {
        forEachPatch_([&](std::size_t const l, std::size_t const i, Faces const& faces) {
            auto const& inverse = inverseMeshSizes_[l];
            for (auto const& face : faces.advanced)
            {
                auto const curl = curlAt_(face, faces, inverse, E[l][i]);
                to[l][i][face.component].data[face.b]
                    = from[l][i][face.component].data[face.b] - dt * curl;
            }
        });
    }


    /** electric (times c^2) and magnetic energies of this rank, over the volume of a cell of level
     * 0 */
    std::array<double, 2> energies(Views const& E, Views const& B) const
    {
        std::array<double, 2> energy{0., 0.};
        forEachUnknown_(
            [&](std::size_t const n, View<dim> const& view, std::size_t const at) {
                energy[0] += 0.5 * weights_[n] * view.data[at] * view.data[at];
            },
            E);
        forEachPatch_([&](std::size_t const l, std::size_t const i, Faces const& faces) {
            for (auto const& face : faces.weighted)
            {
                auto const b = B[l][i][face.component].data[face.b];
                energy[1] += 0.5 * face.volume * b * b;
            }
        });
        return energy;
    }

    ExchangeCount const& count() const { return fill_.count(); }


private:
    // a curl has up to 2 differences, of E component `component` along `direction`
    struct Difference
    {
        std::size_t component, direction, stride;
        double sign;
    };

    struct Face
    {
        std::size_t component, b;     // index of the face in the array of its component
        std::array<std::size_t, 2> e; // first sample of each difference
        double volume;
    };

    struct Faces // of a patch
    {
        std::array<std::vector<Difference>, 3> differences; // of each component of the curl
        std::vector<Face> weighted, advanced;               // the first: only those the patch owns
    };


    // not inlined: the copies of a face get the same bits, wherever the compiler vectorizes
    [[gnu::noinline]] static double curlAt_(Face const& face, Faces const& faces,
                                            std::array<double, dim> const& inverseMeshSize,
                                            std::vector<View<dim>> const& E)
    {
        double curl             = 0.;
        auto const& differences = faces.differences[face.component];
        for (std::size_t t = 0; t < differences.size(); ++t)
        {
            auto const& difference = differences[t];
            auto const* const e    = E[difference.component].data + face.e[t];
            curl += difference.sign * inverseMeshSize[difference.direction]
                    * (e[difference.stride] - e[0]);
        }
        return curl;
    }

    static void addTransposedCurl_(Face const& face, Faces const& faces,
                                   std::array<double, dim> const& inverseMeshSize,
                                   std::vector<View<dim>> const& J, double const value)
    {
        auto const& differences = faces.differences[face.component];
        for (std::size_t t = 0; t < differences.size(); ++t)
        {
            auto const& difference = differences[t];
            auto* const j          = J[difference.component].data + face.e[t];
            double const given = difference.sign * inverseMeshSize[difference.direction] * value;
            j[difference.stride] += given;
            j[0] -= given;
        }
    }


    void zeroJ_() const
    {
        forEachArray(levels_, Quantity::electric, [&](auto l, auto i, auto c) {
            auto const& view = work_.J[l][i][c];
            std::fill_n(view.data, view.box.size(), 0.);
        });
    }

    void timesCellVolumes_(double const coef) const
    {
        forEachArray(levels_, Quantity::electric, [&](auto l, auto i, auto c) {
            auto const& view = work_.J[l][i][c];
            for (std::size_t n = 0; n < view.box.size(); ++n)
                view.data[n] *= coef * cellVolumes_[l];
        });
    }

    void fromJ_(Vector const& in, Vector& out)
    {
        fill_.transpose(work_.J);
        out.resize(size());
        forEachUnknown_([&](std::size_t const n, View<dim> const& view,
                            std::size_t const at) { out[n] = in[n] + view.data[at] / volumes_[n]; },
                        work_.J);
    }


    // fn(entry of the vectors, array of f, index in it)
    void forEachUnknown_(auto&& fn, Views const& f) const
    {
        std::size_t n = 0, array = 0;
        forEachArray(levels_, Quantity::electric, [&](auto l, auto i, auto c) {
            auto const& view = f[l][i][c];
            for (auto const at : unknowns_[array])
                fn(n++, view, at);
            ++array;
        });
    }

    void forEachPatch_(auto&& fn) const
    {
        for (std::size_t l = 0; l < levels_.size(); ++l)
            for (std::size_t i = 0; i < levels_[l].local.size(); ++i)
                fn(l, i, faces_[l][i]);
    }


    void findUnknowns_()
    {
        std::vector<std::size_t> holders;
        forEachArray(levels_, Quantity::electric, [&](auto l, auto i, auto c) {
            auto const p = levels_[l].local[i];
            Centering<dim> const centering{Quantity::electric, c};
            Box<dim> const samples = centering.samplesOf(levels_[l].patches[p].box);

            auto& indexes = unknowns_.emplace_back();
            for (auto const& box : without(levels_.inside(l, centering, samples),
                                           levels_.covered(l, centering, samples)))
                forEachPoint(box, [&](auto const& sample) {
                    indexes.push_back(work_.E[l][i][c].index(sample));
                    holders.push_back(nbrHolders_(l, centering, sample));
                });
        });

        zeroJ_();
        forEachArray(levels_, Quantity::electric, [&](auto l, auto i, auto c) {
            addCellVolumes(levels_, l, levels_[l].local[i], Centering<dim>{Quantity::electric, c},
                           cellVolumes_[l], work_.J[l][i][c]);
        });
        fill_.transpose(work_.J);
        volumes_.resize(holders.size());
        toVector(work_.J, volumes_);
        weights_ = volumes_;
        for (std::size_t n = 0; n < weights_.size(); ++n)
            weights_[n] /= holders[n];
    }

    std::size_t nbrHolders_(std::size_t const l, Centering<dim> const& centering,
                            Point<dim> const& sample) const
    {
        std::size_t n = 0;
        for (auto const& patch : levels_[l].patches)
            for (auto const& shift : levels_[l].shifts)
                n += core::isIn(sample, core::shift(centering.samplesOf(patch.box), shift));
        return n;
    }


    void findFaces_(auto&& volumeOf)
    {
        for (std::size_t l = 0; l < levels_.size(); ++l)
        {
            auto& onLevel = faces_.emplace_back();
            for (std::size_t i = 0; i < levels_[l].local.size(); ++i)
            {
                auto const p  = levels_[l].local[i];
                auto& faces   = onLevel.emplace_back();
                auto const& E = work_.E[l][i];
                for (std::size_t c = 0; c < 3; ++c)
                {
                    // curl_c = d_a E_b - d_b E_a
                    auto const a = (c + 1) % 3, b = (c + 2) % 3;
                    for (auto const& [component, direction, sign] :
                         {std::tuple{b, a, 1.}, std::tuple{a, b, -1.}})
                        if (direction < dim)
                            faces.differences[c].push_back(
                                {component, direction, stride_(E[component], direction), sign});

                    Centering<dim> const centering{Quantity::magnetic, c};
                    auto const& box    = levels_[l].patches[p].box;
                    auto const samples = centering.samplesOf(box);
                    View<dim> const B{nullptr, centering.samplesOf(grown(box, fill_.ghosts()))};
                    auto const owned = levels_.owned(l, p, centering, levels_[l].shifts,
                                                     [](auto const& cells) { return cells; });
                    forEachPoint(samples, [&](auto const& sample) {
                        Face face{c, B.index(sample), {}, 0.};
                        face.volume = volumeOf(levels_, l, c, sample, cellVolumes_[l]);
                        if (face.volume == 0.)
                            return;
                        auto const& differences = faces.differences[c];
                        for (std::size_t t = 0; t < differences.size(); ++t)
                            face.e[t] = E[differences[t].component].index(sample);
                        faces.advanced.push_back(face);
                        if (contains(owned, sample))
                            faces.weighted.push_back(face);
                    });
                }
            }
        }
    }

    static std::size_t stride_(View<dim> const& view, std::size_t const direction)
    {
        std::size_t stride = 1;
        for (std::size_t d = dim; d-- > direction + 1;)
            stride *= view.box.upper[d] - view.box.lower[d] + 1;
        return stride;
    }


    CompositeLevels<dim> const& levels_;
    Work work_;
    CompositeFill<dim> fill_;
    std::vector<double> cellVolumes_;                       // by level
    std::vector<std::array<double, dim>> inverseMeshSizes_; // by level
    std::vector<std::vector<std::size_t>> unknowns_; // of each array, in the order of forEachArray
    Vector volumes_, weights_;
    std::vector<std::vector<Faces>> faces_; // [level][local patch]
};

} // namespace PHARE::amr::fk

#endif
