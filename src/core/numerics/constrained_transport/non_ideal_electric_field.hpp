#ifndef PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_NON_IDEAL_ELECTRIC_FIELD_HPP
#define PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_NON_IDEAL_ELECTRIC_FIELD_HPP

#include "core/def.hpp"
#include "core/numerics/ohm/ohm.hpp"
#include "core/numerics/differential_operators.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/data/field/zero_field.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/meta/for_N.hpp"
#include "core/models/quantities/mhd_quantities.hpp"
#include "core/data/vecfield/vecfield_component.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <stdexcept>

namespace PHARE::core
{

template<typename VecField>
class NonIdealElectricFieldState
{
public:
    NonIdealElectricFieldState() = default;
    explicit NonIdealElectricFieldState(bool const isNonIdeal, double const te)
    {
        if (isNonIdeal)
        {
            E_.emplace_back("E_nonideal", MHDQuantity::Vector::E);
            // the isothermal electron pressure term, a Hall-order term present only for te > 0
            if (te > 0)
                E_.emplace_back("E_pressure", MHDQuantity::Vector::E);
        }
    }

    NO_DISCARD std::vector<VecField>& getRunTimeResourcesViewList() { return E_; }
    NO_DISCARD std::vector<VecField> const& getRunTimeResourcesViewList() const { return E_; }

    NO_DISCARD bool active() const { return !E_.empty(); }
    NO_DISCARD bool hasPressureTerm() const { return E_.size() > 1; }

    NO_DISCARD auto& E() { return E_[0]; }
    NO_DISCARD auto const& E() const { return E_[0]; }
    NO_DISCARD auto& E_pressure() { return E_[1]; }
    NO_DISCARD auto const& E_pressure() const { return E_[1]; }

private:
    std::vector<VecField> E_;
};


template<typename GridLayout>
class NonIdealElectricField : NonIdealInfo // private: the kernel uses its settings, it is not one
{
    constexpr static auto dimension = GridLayout::dimension;

public:
    using Info_t = NonIdealInfo;

    NonIdealElectricField(NonIdealInfo const& info, GridLayout const& layout)
        : NonIdealInfo{info}
        , layout_{layout}
    {
    }

    void operator()(auto& non_ideal_electric_state, auto const& mhd_state, auto const& B0) const
    {
        auto& E         = non_ideal_electric_state.E();
        auto const& J   = mhd_state.J;
        auto const& B1  = mhd_state.B1;
        auto const& rho = mhd_state.rho;

        for_N<3>([&](auto i) {
            constexpr auto component = static_cast<Component>(i());
            auto& Ec                 = E(component);
            auto const& Jc           = J(component);

            bool first       = true;
            auto const write = [&](auto const& term) {
                if (first)
                    onBox_<Pass::assign>(Ec, term);
                else
                    onBox_<Pass::add>(Ec, term);
                first = false;
            };
            auto const writeLines = [&](auto const& lineTerm) {
                if (first)
                    onLines_<Pass::assign>(Ec, lineTerm);
                else
                    onLines_<Pass::add>(Ec, lineTerm);
                first = false;
            };

            if (isResistive)
                writeLines([&](MeshIndex<dimension> const& start) {
                    return [jc = &Jc(start), eta = eta](std::uint32_t const k)
                               PHARE_LAMBDA_ALWAYS_INLINE { return eta * jc[k]; };
                });
            if (isHyperResistive)
                writeHyperResistive_<component>(writeLines, Jc, B1, B0, rho);
            if (isHall)
                writeHall_<component>(write, J, B1, B0, rho);
            if (first)
                layout_.evalOnBox(Ec, [&](auto&... args) { Ec(args...) = 0.; });
        });
    }

private:
    enum class Pass { assign, add };

    // one pass over the E_c edges per active term, so each loop is compiled for that term only;
    // the first active term writes E_c, the next ones add to it
    template<Pass pass>
    void onBox_(auto& Ec, auto const& term) const
    {
        layout_.evalOnBox(Ec, [&](auto&... args) {
            MeshIndex<dimension> idx{args...};
            if constexpr (pass == Pass::assign)
                Ec(idx) = term(idx);
            else
                Ec(idx) += term(idx);
        });
    }

    // the limiter is chosen here, once, so the edge loop reads |B| only with it
    template<auto component>
    void writeHall_(auto const& write, auto const& J, auto const& B1, auto const& B0,
                    auto const& rho) const
    {
        if (hallDensity.dependsOnB())
            write([&](auto const& idx) { return hall_<component, true>(J, B1, B0, rho, idx); });
        else
            write([&](auto const& idx) { return hall_<component, false>(J, B1, B0, rho, idx); });
    }

    template<Pass pass>
    void onLines_(auto& Ec, auto const& lineTerm) const
    {
        layout_.evalOnSpans(Ec, [&](MeshIndex<dimension> const& start, std::uint32_t const n) {
            double* ec      = &Ec(start);
            auto const term = lineTerm(start);
            PHARE_VECTORIZE_IVDEP
            for (std::uint32_t k = 0; k < n; ++k)
            {
                if constexpr (pass == Pass::assign)
                    ec[k] = term(k);
                else
                    ec[k] += term(k);
            }
        });
    }

    // constant or spatial nu is chosen here, once, so the edge loop is compiled for one mode
    template<auto component>
    void writeHyperResistive_(auto const& writeLines, auto const& Jc, auto const& B1,
                              auto const& B0, auto const& rho) const
    {
        if (hyper_mode == HyperMode::constant)
            writeLines(hyperResistiveTerm_<component, HyperMode::constant>(Jc, B1, B0, rho));
        else if (hyper_mode == HyperMode::spatial)
            writeLines(hyperResistiveTerm_<component, HyperMode::spatial>(Jc, B1, B0, rho));
        else
            throw std::runtime_error("Error - NonIdealElectricField - unknown hyper_mode");
    }

    // -nu_eff laplacian(J_c), nu_eff = nu (constant) or nu dx^2 (|B| / rho + 1) (spatial)
    template<auto component, HyperMode hyper>
    auto hyperResistiveTerm_(auto const& Jc, auto const& B1, auto const& B0, auto const& rho) const
    {
        return [&, this](MeshIndex<dimension> const& start) {
            // laplacian(layout_, Jc, .) on the line: Jc one point before and after along each
            // direction
            std::array<double const*, dimension> jm, jp;
            std::array<double, dimension> inv2;
            for_N<dimension>([&](auto d) {
                auto before = start, after = start;
                before[d] -= 1;
                after[d] += 1;
                jm[d]          = &Jc(before);
                jp[d]          = &Jc(after);
                auto const inv = layout_.inverseMeshSize(static_cast<Direction>(d()));
                inv2[d]        = inv * inv;
            });
            return [jc   = &Jc(start), jm, jp, inv2,
                    coef = hyper_coef_<component, hyper>(B1, B0, rho, start)](std::uint32_t const k)
                       PHARE_LAMBDA_ALWAYS_INLINE {
                           double lap = 0.;
                           for (std::size_t d = 0; d < dimension; ++d)
                               lap += inv2[d] * (jp[d][k] - 2.0 * jc[k] + jm[d][k]);
                           return -coef(k) * lap;
                       };
        };
    }

    template<auto src, auto face>
    static double toFace_(auto const& field, MeshIndex<dimension> const& p)
    {
        return GridLayout::template project<src, face>(field, p);
    }

    // One term J_a B_b / rhoH of (J x B)_dst, formed on the face that stores B_b, then
    // averaged to the E_dst edge. B_b enters two components of E: E_dst with J_a and E_a
    // with J_dst. Both terms are formed on the same B_b face with the same B_b / rhoH, so
    // their contributions to sum_edges J.E cancel: the Hall field does no work.
    // rhoH is rho, or the larger density of HallDensity. The induction and the energy flux take
    // the Hall field made here.
    // See doc/source/numerics/mhd_finite_volume.rst.
    template<Component dst, Component a, Component b, bool limited>
    double jbOverRho_(auto const& J, auto const& B1, auto const& B0, auto const& rho,
                      MeshIndex<dimension> idx) const
    {
        constexpr auto Ja   = MHDQuantity::J()[static_cast<std::size_t>(a)];
        constexpr auto Bb   = MHDQuantity::B()[static_cast<std::size_t>(b)];
        constexpr auto Edst = MHDQuantity::E()[static_cast<std::size_t>(dst)];
        constexpr auto Rho  = MHDQuantity::Scalar::rho;

        auto const onBFace = [&](MeshIndex<dimension> const& p) {
            auto const ja        = toFace_<Ja, Bb>(J(a), p); // J_a averaged onto the B_b face
            auto const rhoOnFace = toFace_<Rho, Bb>(rho, p); // rho averaged onto the B_b face
            auto const bb        = B1(b)(p) + B0(b)(p);
            if constexpr (limited)
            {
                auto const total = [&](Component const c) {
                    return [&, c](MeshIndex<dimension> const& q) { return B1(c)(q) + B0(c)(q); };
                };
                return ja * bb
                       / hallDensityOnB<GridLayout, Bb>(hallDensity, rhoOnFace, total(Component::X),
                                                        total(Component::Y), total(Component::Z),
                                                        p);
            }
            else
                return ja * bb / hallDensity(rhoOnFace);
        };
        return GridLayout::template project<Bb, Edst>(onBFace, idx);
    }

    // Hall field (J x B) / rhoH on the edges of E_c:
    // (J x B)_c = J_a B_b - J_b B_a, with (c, a, b) cyclic: (X,Y,Z), (Y,Z,X), (Z,X,Y).
    template<Component c, bool limited>
    double hall_(auto const& J, auto const& B1, auto const& B0, auto const& rho,
                 MeshIndex<dimension> idx) const
    {
        constexpr auto a = static_cast<Component>((static_cast<std::size_t>(c) + 1) % 3);
        constexpr auto b = static_cast<Component>((static_cast<std::size_t>(c) + 2) % 3);
        return jbOverRho_<c, a, b, limited>(J, B1, B0, rho, idx)
               - jbOverRho_<c, b, a, limited>(J, B1, B0, rho, idx);
    }

    // the hyper-resistive coefficient on the line from start, as coef(k)
    template<auto component, HyperMode hyper>
    auto hyper_coef_(auto const& B1, auto const& B0, auto const& rho,
                     MeshIndex<dimension> const& start) const
    {
        if constexpr (hyper == HyperMode::constant)
            return [nu = nu](std::uint32_t) PHARE_LAMBDA_ALWAYS_INLINE { return nu; };
        else
        {
            auto const& meshSize = layout_.meshSize();
            auto const dx        = *std::min_element(meshSize.begin(), meshSize.end());
            auto const nu_dx2    = nu * dx * dx;

            auto coef = [&]<auto dst>() {
                using Scalar = MHDQuantity::Scalar;
                return
                    [bx
                     = GridLayout::template projectLine<Scalar::Bx, dst>(B1[Component::X], start),
                     by
                     = GridLayout::template projectLine<Scalar::By, dst>(B1[Component::Y], start),
                     bz
                     = GridLayout::template projectLine<Scalar::Bz, dst>(B1[Component::Z], start),
                     b0x = project_line<GridLayout, Scalar::Bx, dst>(B0(Component::X), start),
                     b0y = project_line<GridLayout, Scalar::By, dst>(B0(Component::Y), start),
                     b0z = project_line<GridLayout, Scalar::Bz, dst>(B0(Component::Z), start),
                     n   = GridLayout::template projectLine<Scalar::rho, dst>(rho, start),
                     nu_dx2](std::uint32_t const k) PHARE_LAMBDA_ALWAYS_INLINE {
                        auto const bxk = bx(k) + b0x(k), byk = by(k) + b0y(k), bzk = bz(k) + b0z(k);
                        auto const b = std::sqrt(bxk * bxk + byk * byk + bzk * bzk);
                        return nu_dx2 * (b / n(k) + 1);
                    };
            };

            if constexpr (component == Component::X)
                return coef.template operator()<MHDQuantity::Scalar::Ex>();
            else if constexpr (component == Component::Y)
                return coef.template operator()<MHDQuantity::Scalar::Ey>();
            else
                return coef.template operator()<MHDQuantity::Scalar::Ez>();
        }
    }

    GridLayout layout_;
};

} // namespace PHARE::core

#endif
