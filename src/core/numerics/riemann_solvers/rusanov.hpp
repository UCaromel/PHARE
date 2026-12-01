#ifndef CORE_NUMERICS_RIEMANN_SOLVERS_RUSANOV_HPP
#define CORE_NUMERICS_RIEMANN_SOLVERS_RUSANOV_HPP

#include "core/def.hpp"
#include "core/numerics/godunov_fluxes/godunov_utils.hpp"
#include "core/numerics/riemann_solvers/mhd_speeds.hpp"
#include "core/numerics/riemann_solvers/uct_coefficients.hpp"

namespace PHARE::core
{
// gridlayout not used right now as we dont need the inversemeshdir, torm maybe
// do we want to keep supporting whistler waves in the fan ? maybe even then we want a better
// mechanism for the 1/dx
template<bool Hall>
class Rusanov
{
public:
    static constexpr UCTCoefficients uct_coefficients{.halfAdvective  = true,
                                                      .equalDiffusive = true};

    Rusanov(double const gamma)
        : gamma_{gamma}
    {
    }

    template<auto direction>
    PHARE_ALWAYS_INLINE auto solve(auto& uL, auto& uR, auto const& fL, auto const& fR)
    {
        auto const hydro_speed = face_waves<direction>(gamma_, uL, uR).largest();

        uct_coefs_(uL, uR, hydro_speed);

        uL.to_conservative(gamma_);
        uR.to_conservative(gamma_);

        auto const [Frho, FrhoVx, FrhoVy, FrhoVz, FBx, FBy, FBz, FEtot]
            = rusanov_(uL.as_tuple(), uR.as_tuple(), fL.as_tuple(), fR.as_tuple(), hydro_speed);

        return PerIndex{Frho, {FrhoVx, FrhoVy, FrhoVz}, {FBx, FBy, FBz}, FEtot};
    }

    template<auto direction>
    PHARE_ALWAYS_INLINE auto solve(auto& uL, auto& uR, auto const& fL, auto const& fR,
                                   auto const& jL, auto const& jR)
    {
        auto const waves       = face_waves<direction>(gamma_, uL, uR);
        auto const hydro_speed = waves.largest();

        // no-whistler test
        // might need to do something for the layout if we want to use this again
        auto cwL = 0.; // compute_whistler_(layout_.inverseMeshSize(direction), uL.rho, BdotBL);
        auto cwR = 0.; // compute_whistler_(layout_.inverseMeshSize(direction), uR.rho, BdotBR);
        auto const mag_speed
            = std::max(std::abs(waves.vL) + waves.cL + cwL, std::abs(waves.vR) + waves.cR + cwR);

        uct_coefs_(uL, uR, jL, jR, mag_speed);

        uL.to_conservative(gamma_);
        uR.to_conservative(gamma_);

        auto split = [](auto const& a) {
            auto hydro = std::make_tuple(a.rho, a.rhoV().x, a.rhoV().y, a.rhoV().z);
            auto mag   = std::make_tuple(a.B.x, a.B.y, a.B.z, a.Etot());
            return std::make_pair(hydro, mag);
        };

        auto [uLhydro, uLmag] = split(uL);
        auto [uRhydro, uRmag] = split(uR);

        auto const [fLhydro, fLmag] = split(fL);
        auto const [fRhydro, fRmag] = split(fR);

        auto [Frho, FrhoVx, FrhoVy, FrhoVz]
            = rusanov_(uLhydro, uRhydro, fLhydro, fRhydro, hydro_speed);
        auto [FBx, FBy, FBz, FEtot] = rusanov_(uLmag, uRmag, fLmag, fRmag, mag_speed);

        return PerIndex{Frho, {FrhoVx, FrhoVy, FrhoVz}, {FBx, FBy, FBz}, FEtot};
    }

    static auto riemann_averaging(auto const& L, auto const& R) { return 0.5 * (L + R); }

    // the normal component is actually needed for the 1D riemann solver for E in 1D and 2D. We
    // could have an if constexpr on the dimension there, and have an extra template on the
    // direction.
    static auto vector_riemann_averaging(auto const& L, auto const& R)
    {
        return PerIndexVector<double>{0.5 * (L.x + R.x), 0.5 * (L.y + R.y), 0.5 * (L.z + R.z)};
    }


    std::array<double, 4> uct_coefs;
    PerIndexVector<double> vt{std::nan(""), std::nan(""), std::nan("")};

    PerIndexVector<double> jt{std::nan(""), std::nan(""), std::nan("")};
    double rhot{std::nan("")};

private:
    double const gamma_;

    PHARE_ALWAYS_INLINE auto rusanov_(auto const& uL, auto const& uR, auto const& fL,
                                      auto const& fR, auto const S) const
    {
        auto constexpr N_elements = std::tuple_size_v<std::decay_t<decltype(uL)>>;

        // a direct pack expansion: a generic for_N here is left out of line in the face loop,
        // which then stays scalar
        return [&]<std::size_t... i>(std::index_sequence<i...>) PHARE_LAMBDA_ALWAYS_INLINE {
            return std::make_tuple(((std::get<i>(fL) + std::get<i>(fR)) * 0.5
                                    - S * (std::get<i>(uR) - std::get<i>(uL)) * 0.5)...);
        }(std::make_index_sequence<N_elements>{});
    }

    PHARE_ALWAYS_INLINE void uct_coefs_(auto const& uL, auto const& uR, auto const S)
    {
        uct_coefs[0] = 0.5;
        uct_coefs[1] = 0.5;
        uct_coefs[2] = 0.5 * S;
        uct_coefs[3] = 0.5 * S;
        vt           = vector_riemann_averaging(uL.V, uR.V);
    }

    PHARE_ALWAYS_INLINE void uct_coefs_(auto const& uL, auto const& uR, auto const& jL,
                                        auto const& jR, auto const S)
    {
        uct_coefs_(uL, uR, S);

        jt = vector_riemann_averaging(jL, jR);

        rhot = riemann_averaging(uL.rho, uR.rho);
    }
};
} // namespace PHARE::core

#endif
