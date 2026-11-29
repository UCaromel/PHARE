#ifndef PHARE_CORE_NUMERICS_RECONSTRUCTIONS_RECONSTRUCTOR_HPP
#define PHARE_CORE_NUMERICS_RECONSTRUCTIONS_RECONSTRUCTOR_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/utilities/index/index.hpp"
#include "core/numerics/godunov_fluxes/godunov_utils.hpp"
#include "core/numerics/point_values_handler/troubled_cell_detector.hpp"
#include <utility>

namespace PHARE::core
{
template<typename Reconstruction>
struct Reconstructor
{
public:
    using GridLayout = Reconstruction::GridLayout_t;
    using Scalar     = GridLayout::Scalar;

    // Point-value reconstructions carry the fourth-order profile. Their center_reconstruct
    // projects at fourth order too, otherwise a second-order stencil caps the whole scheme.
    constexpr static bool pointValues = Reconstruction::pointValues;

    template<auto direction, typename State>
    static auto reconstruct(State const& S, MeshIndex<GridLayout::dimension> index)
    {
        // STUDY ONLY (exp/o4-ripples), PHARE_RIP_AVGREC=1: the face state of a troubled cell is
        // reconstructed with the cell-average coefficients (its point values are averages).
        if constexpr (Reconstruction::pointValues && requires { S.troubled; }
                      && requires(MeshIndex<GridLayout::dimension> i) {
                             Reconstruction::template reconstruct<direction>(S.rho, i, true, true);
                         })
        {
            if (RippleKnobs::get().avgRec)
            {
                auto const& T  = S.troubled;
                auto const m1  = GridLayout::template previous<direction>(index);
                bool aL        = T(m1) > 0.;
                bool aR        = T(index) > 0.;
                if (RippleKnobs::get().avgRecStencil)
                {
                    // left state: cells index-3..index+1, right state: index-2..index+2
                    auto const m2 = GridLayout::template previous<direction>(m1);
                    auto const m3 = GridLayout::template previous<direction>(m2);
                    auto const p1 = GridLayout::template next<direction>(index);
                    auto const p2 = GridLayout::template next<direction>(p1);
                    bool const mid = T(m2) > 0. || T(m1) > 0. || T(index) > 0. || T(p1) > 0.;
                    aL = mid || T(m3) > 0.;
                    aR = mid || T(p2) > 0.;
                }
                auto const R  = [&](auto const& F) {
                    return Reconstruction::template reconstruct<direction>(F, index, aL, aR);
                };
                auto [rhoL, rhoR] = R(S.rho);
                auto [VxL, VxR]   = R(S.V(Component::X));
                auto [VyL, VyR]   = R(S.V(Component::Y));
                auto [VzL, VzR]   = R(S.V(Component::Z));
                auto [PL, PR] = RippleKnobs::get().avgRecNoP
                                    ? Reconstruction::template reconstruct<direction>(S.P, index)
                                    : R(S.P);
                auto [BL, BR]     = transverse_reconstruct<direction>(S.B, index, aL, aR);
                PerIndex uL{rhoL, {VxL, VyL, VzL}, BL, PL};
                PerIndex uR{rhoR, {VxR, VyR, VzR}, BR, PR};
                return std::make_pair(uL, uR);
            }
        }

        auto [rhoL, rhoR] = Reconstruction::template reconstruct<direction>(S.rho, index);
        auto [VxL, VxR] = Reconstruction::template reconstruct<direction>(S.V(Component::X), index);
        auto [VyL, VyR] = Reconstruction::template reconstruct<direction>(S.V(Component::Y), index);
        auto [VzL, VzR] = Reconstruction::template reconstruct<direction>(S.V(Component::Z), index);
        auto [PL, PR]   = Reconstruction::template reconstruct<direction>(S.P, index);

        auto [BL, BR] = transverse_reconstruct<direction>(S.B, index);

        PerIndex uL{rhoL, {VxL, VyL, VzL}, BL, PL};
        PerIndex uR{rhoR, {VxR, VyR, VzR}, BR, PR};

        return std::make_pair(uL, uR);
    }

    template<auto direction, auto srcX, auto srcY, auto srcZ, auto dst, typename VecField>
    static auto center_reconstruct(VecField const& U, MeshIndex<VecField::dimension> index)
    {
        auto const& Ux = U(Component::X);
        auto const& Uy = U(Component::Y);
        auto const& Uz = U(Component::Z);

        auto [UxL, UxR]
            = Reconstruction::template center_reconstruct<direction, srcX, dst>(Ux, index);
        auto [UyL, UyR]
            = Reconstruction::template center_reconstruct<direction, srcY, dst>(Uy, index);
        auto [UzL, UzR]
            = Reconstruction::template center_reconstruct<direction, srcZ, dst>(Uz, index);

        return std::make_tuple(PerIndexVector{UxL, UyL, UzL}, PerIndexVector{UxR, UyR, UzR});
    }

    template<auto direction>
    static constexpr auto faceQuantity()
    {
        if constexpr (direction == Direction::X)
            return Scalar::Bx;
        else if constexpr (direction == Direction::Y)
            return Scalar::By;
        else if constexpr (direction == Direction::Z)
            return Scalar::Bz;
    }

    // The normal direction for B is already face centered, so we only reconstruct the transverse
    template<auto direction, typename VecField>
    static auto transverse_reconstruct(VecField const& B, MeshIndex<VecField::dimension> index,
                                       bool const avgL, bool const avgR)
    {
        auto constexpr transverse = []() {
            if constexpr (direction == Direction::X)
                return std::array{Direction::Y, Direction::Z};
            else if constexpr (direction == Direction::Y)
                return std::array{Direction::X, Direction::Z};
            else
                return std::array{Direction::X, Direction::Y};
        }();
        auto const Bn  = B(static_cast<Component>(direction));
        auto const Bt0 = B(static_cast<Component>(transverse[0]));
        auto const Bt1 = B(static_cast<Component>(transverse[1]));
        auto [Bt0L, Bt0R] = Reconstruction::template center_reconstruct<
            direction, Reconstructor::template faceQuantity<transverse[0]>(), Scalar::rho>(
            Bt0, index, avgL, avgR);
        auto [Bt1L, Bt1R] = Reconstruction::template center_reconstruct<
            direction, Reconstructor::template faceQuantity<transverse[1]>(), Scalar::rho>(
            Bt1, index, avgL, avgR);
        PerIndexVector<typename VecField::value_type> BL, BR;
        BL(direction)     = Bn(index);
        BR(direction)     = Bn(index);
        BL(transverse[0]) = Bt0L;
        BR(transverse[0]) = Bt0R;
        BL(transverse[1]) = Bt1L;
        BR(transverse[1]) = Bt1R;
        return std::make_pair(BL, BR);
    }

    template<auto direction, typename VecField>
    static auto transverse_reconstruct(VecField const& B, MeshIndex<VecField::dimension> index)
    {
        auto constexpr transverse = []() { // probably should be a util function somewhere
            if constexpr (direction == Direction::X)
                return std::array{Direction::Y, Direction::Z};
            else if constexpr (direction == Direction::Y)
                return std::array{Direction::X, Direction::Z};
            else if constexpr (direction == Direction::Z)
                return std::array{Direction::X, Direction::Y};
        }();


        auto const Bn  = B(static_cast<Component>(direction));
        auto const Bt0 = B(static_cast<Component>(transverse[0]));
        auto const Bt1 = B(static_cast<Component>(transverse[1]));

        auto [Bt0L, Bt0R] = Reconstruction::template center_reconstruct<
            direction, Reconstructor::template faceQuantity<transverse[0]>(), Scalar::rho>(Bt0,
                                                                                           index);
        auto [Bt1L, Bt1R] = Reconstruction::template center_reconstruct<
            direction, Reconstructor::template faceQuantity<transverse[1]>(), Scalar::rho>(Bt1,
                                                                                           index);

        PerIndexVector<typename VecField::value_type> BL, BR;
        BL(direction)     = Bn(index);
        BR(direction)     = Bn(index);
        BL(transverse[0]) = Bt0L;
        BR(transverse[0]) = Bt0R;
        BL(transverse[1]) = Bt1L;
        BR(transverse[1]) = Bt1R;

        return std::make_pair(BL, BR);
    }
};
} // namespace PHARE::core

#endif
