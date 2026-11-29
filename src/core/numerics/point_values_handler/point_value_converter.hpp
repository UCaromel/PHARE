#ifndef PHARE_CORE_NUMERICS_POINT_VALUE_CONVERTER_HPP
#define PHARE_CORE_NUMERICS_POINT_VALUE_CONVERTER_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/numerics/point_values_handler/troubled_cell_detector.hpp"
#include "core/numerics/point_values_handler/hs_probe.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/point/point.hpp"

#include <cstdint>
#include <type_traits>

namespace PHARE::core
{
enum class PointValueConversionMode { ToPointValue, ToAverage };

inline constexpr std::uint32_t point_value_conversion_shrink = 1;

template<typename GridLayout>
class PointValueConverter
{
    constexpr static auto dimension = GridLayout::dimension;

public:
    explicit PointValueConverter(GridLayout const& layout,
                                 ConversionLimiterInfo const& limiter = {})
        : layout_{layout}
        , limiter_{limiter}
    {
    }

    // With the limiter, pv.troubled must hold the troubled cells of the state, ghosts included:
    // there, and for B on the faces that touch them, the point value is the average.
    void toPointValues(auto& pv, auto const& state)
    {
        static constexpr auto toPointValue = PointValueConversionMode::ToPointValue;
        static constexpr auto shrink       = point_value_conversion_shrink;

        bool const limited   = limiter_.enabled();
        bool const hydroOnly = limiter_.limitsHydroOnly();
        auto const& troubled = pv.troubled;

        auto convert_cell = [&](auto const& src, auto& dst) {
            Point<std::uint32_t, dimension> amount;
            for (std::size_t i = 0; i < dimension; ++i)
                amount[i] = shrink;

            if (limited)
                layout_.evalOnShrinkedGhostBox(src, amount, [&](auto&... args) mutable {
                    dst(args...) = troubled(args...) > 0.
                                       ? src(args...)
                                       : getCellCentered<toPointValue>(src, {args...});
                });
            else
                layout_.evalOnShrinkedGhostBox(src, amount, [&](auto&... args) mutable {
                    dst(args...) = getCellCentered<toPointValue>(src, {args...});
                });
        };

        convert_cell(state.rho, pv.rho);
        if (!hydroOnly)
            convert_cell(state.Etot, pv.Etot);
        for (int i = 0; i < 3; ++i)
            convert_cell(state.rhoV(static_cast<core::Component>(i)),
                         pv.rhoV(static_cast<core::Component>(i)));

        auto convert_face = [&]<auto dir_tag>(auto const& src, auto& dst) {
            Point<std::uint32_t, dimension> amount;
            for (std::size_t i = 0; i < dimension; ++i)
                amount[i] = (i == static_cast<std::size_t>(dir_tag)) ? 0u : shrink;

            if (limited && (!hydroOnly || hsProbe.limB))
                layout_.evalOnShrinkedGhostBox(src, amount, [&](auto&... args) mutable {
                    dst(args...) = faceIsTroubled<dir_tag>(layout_, troubled, {args...})
                                       ? src(args...)
                                       : getFaceCentered<dir_tag, toPointValue>(src, {args...});
                });
            else
                layout_.evalOnShrinkedGhostBox(src, amount, [&](auto&... args) mutable {
                    dst(args...) = getFaceCentered<dir_tag, toPointValue>(src, {args...});
                });
        };

        convert_face.template operator()<Direction::X>(state.B(core::Component::X),
                                                       pv.B(core::Component::X));
        convert_face.template operator()<Direction::Y>(state.B(core::Component::Y),
                                                       pv.B(core::Component::Y));
        convert_face.template operator()<Direction::Z>(state.B(core::Component::Z),
                                                       pv.B(core::Component::Z));

        if (hydroOnly)
            hydroEnergyToPointValues_(pv, state);
    }

    // With the flux-averaging skip, a face that touches a troubled cell keeps its point-value
    // flux. The flux stays single-valued on the face, so the update remains conservative, and the
    // refluxing sums this same flux. The EMF is always averaged.
    void fluxesToAverages(auto& pv, auto& fluxes, auto& E)
    {
        static constexpr auto toAverage = PointValueConversionMode::ToAverage;

        bool const skipping  = limiter_.skipsFluxAveraging();
        auto const& troubled = pv.troubled;

        pv.tmpE.copyData(E);
        pv.tmpFluxes.copyData(fluxes);

        auto const& hs = hsProbe;

        // bit: 1 rho, 2 rhoV, 4 Etot (HS_SKIP_MASK). mag: magnetic part of src, averaged even
        // where the face skips (HS_SPLIT), or nullptr
        auto convert_hydro_fluxes = [&]<auto dir_tag>(auto& src_rho_f, auto& src_rhov_f,
                                                      auto& src_etot_f, auto& dst_rho_f,
                                                      auto& dst_rhov_f, auto& dst_etot_f,
                                                      auto& mag_rhov_f, auto& mag_etot_f) {
            auto convert = [&](auto const& src, auto& dst, long const bit,
                               std::remove_reference_t<decltype(src)> const* mag) {
                if (skipping && (hs.skipMask & bit))
                    layout_.evalOnBox(dst, [&](auto&... args) mutable {
                        MeshIndex<dimension> const index{args...};
                        if (faceSkips_<dir_tag>(troubled, index))
                        {
                            dst(index) = src(index);
                            if (mag)
                                dst(index)
                                    += layout_.template transverseLapl<dir_tag>(*mag, index) / 24.;
                        }
                        else
                            dst(index) = getFaceCentered<dir_tag, toAverage>(src, index);
                    });
                else
                    layout_.evalOnBox(dst, [&](auto&... args) mutable {
                        dst(args...) = getFaceCentered<dir_tag, toAverage>(src, {args...});
                    });
            };

            convert(src_rho_f, dst_rho_f, 1, nullptr);
            convert(src_etot_f, dst_etot_f, 4, (hs.split & 1) ? &mag_etot_f : nullptr);
            for (int i = 0; i < 3; ++i)
            {
                auto const c = static_cast<core::Component>(i);
                convert(src_rhov_f(c), dst_rhov_f(c), 2, (hs.split & 2) ? &mag_rhov_f(c) : nullptr);
            }
        };

        convert_hydro_fluxes.template operator()<Direction::X>(
            pv.tmpFluxes.rho_fx, pv.tmpFluxes.rhoV_fx, pv.tmpFluxes.Etot_fx, fluxes.rho_fx,
            fluxes.rhoV_fx, fluxes.Etot_fx, pv.hsMag.rhoV_fx, pv.hsMag.Etot_fx);
        if constexpr (dimension >= 2)
        {
            convert_hydro_fluxes.template operator()<Direction::Y>(
                pv.tmpFluxes.rho_fy, pv.tmpFluxes.rhoV_fy, pv.tmpFluxes.Etot_fy, fluxes.rho_fy,
                fluxes.rhoV_fy, fluxes.Etot_fy, pv.hsMag.rhoV_fy, pv.hsMag.Etot_fy);

            if constexpr (dimension == 3)
                convert_hydro_fluxes.template operator()<Direction::Z>(
                    pv.tmpFluxes.rho_fz, pv.tmpFluxes.rhoV_fz, pv.tmpFluxes.Etot_fz, fluxes.rho_fz,
                    fluxes.rhoV_fz, fluxes.Etot_fz, pv.hsMag.rhoV_fz, pv.hsMag.Etot_fz);
        }

        if (hs.report)
            std::fprintf(stderr, "HSF c=%ld L%d patch=%d faceP=%s | faceRho=%s\n", hs.call,
                         hs.level, static_cast<int>(layout_.AMRBox().lower[0]),
                         hs.faceP.str().c_str(), hs.faceRho.str().c_str());
        if (hs.dumping())
        {
            hsDump(layout_, pv.tmpFluxes.rho_fx, "fp_rho_x");
            hsDumpVec(layout_, pv.tmpFluxes.rhoV_fx, "fp_rhoV_x");
            hsDump(layout_, pv.tmpFluxes.Etot_fx, "fp_Etot_x");
            hsDump(layout_, fluxes.rho_fx, "fa_rho_x");
            hsDumpVec(layout_, fluxes.rhoV_fx, "fa_rhoV_x");
            hsDump(layout_, fluxes.Etot_fx, "fa_Etot_x");
            hsDumpVec(layout_, pv.hsMag.rhoV_fx, "fm_rhoV_x");
            hsDump(layout_, pv.hsMag.Etot_fx, "fm_Etot_x");
            if constexpr (dimension >= 2)
            {
                hsDump(layout_, pv.tmpFluxes.rho_fy, "fp_rho_y");
                hsDumpVec(layout_, pv.tmpFluxes.rhoV_fy, "fp_rhoV_y");
                hsDump(layout_, pv.tmpFluxes.Etot_fy, "fp_Etot_y");
                hsDump(layout_, fluxes.rho_fy, "fa_rho_y");
                hsDumpVec(layout_, fluxes.rhoV_fy, "fa_rhoV_y");
                hsDump(layout_, fluxes.Etot_fy, "fa_Etot_y");
                hsDumpVec(layout_, pv.hsMag.rhoV_fy, "fm_rhoV_y");
                hsDump(layout_, pv.hsMag.Etot_fy, "fm_Etot_y");
            }
            hsDumpVec(layout_, pv.tmpE, "E");
        }

        auto convert_edge = [&]<auto dir_tag>(auto const& src, auto& dst) {
            layout_.evalOnBox(dst, [&](auto&... args) mutable {
                dst(args...) = getEdgeCentered<dir_tag, toAverage>(src, {args...});
            });
        };

        convert_edge.template operator()<Direction::X>(pv.tmpE(core::Component::X),
                                                       E(core::Component::X));
        convert_edge.template operator()<Direction::Y>(pv.tmpE(core::Component::Y),
                                                       E(core::Component::Y));
        convert_edge.template operator()<Direction::Z>(pv.tmpE(core::Component::Z),
                                                       E(core::Component::Z));
    }

private:
    // Point-value Etot through the hydrodynamic energy, from the point values of B just made:
    //   m = |B|^2 / 2 at the cell centre, e_h = Etot - (m + lapl(m)/24)  (the average of m),
    //   Etot_pv = (e_h - lapl(e_h)/24) + m, or e_h + m in a troubled cell.
    // Each step loses one layer: m is known on the ghost box shrunk by 1, e_h by 2, Etot_pv by 3
    // (ConversionLimiterInfo::hydroEnergyShrink). The layers beyond are not written.
    void hydroEnergyToPointValues_(auto& pv, auto const& state)
    {
        using Scalar = GridLayout::Scalar;

        auto const layers = [](std::uint32_t const n) {
            Point<std::uint32_t, dimension> amount;
            for (std::size_t i = 0; i < dimension; ++i)
                amount[i] = n;
            return amount;
        };

        auto const& Bx       = pv.B(Component::X);
        auto const& By       = pv.B(Component::Y);
        auto const& Bz       = pv.B(Component::Z);
        auto const& Etot     = state.Etot;
        auto const& troubled = pv.troubled;
        auto& m              = pv.magneticEnergy;
        auto& eh             = pv.hydroEnergy;

        layout_.evalOnShrinkedGhostBox(m, layers(1), [&](auto&... args) mutable {
            MeshIndex<dimension> const index{args...};
            auto const bx = GridLayout::template project<Scalar::Bx, Scalar::rho, 4>(Bx, index);
            auto const by = GridLayout::template project<Scalar::By, Scalar::rho, 4>(By, index);
            auto const bz = GridLayout::template project<Scalar::Bz, Scalar::rho, 4>(Bz, index);
            m(index)      = 0.5 * (bx * bx + by * by + bz * bz);
        });

        layout_.evalOnShrinkedGhostBox(eh, layers(2), [&](auto&... args) mutable {
            MeshIndex<dimension> const index{args...};
            eh(index) = Etot(index) - m(index) - layout_.lapl(m, index) / 24.;
        });

        layout_.evalOnShrinkedGhostBox(
            pv.Etot, layers(ConversionLimiterInfo::hydroEnergyShrink), [&](auto&... args) mutable {
                MeshIndex<dimension> const index{args...};
                pv.Etot(index) = troubled(index) > 0.
                                     ? eh(index) + m(index)
                                     : eh(index) - layout_.lapl(eh, index) / 24. + m(index);
            });
    }

    // HS_SKIP_FACES: 0 one troubled cell is enough, 1 both cells of the face
    template<auto direction, typename Field>
    bool faceSkips_(Field const& troubled, MeshIndex<dimension> const& index) const
    {
        constexpr auto dir = static_cast<std::size_t>(direction);
        if (hsProbe.faceMode == 0)
            return faceIsTroubled<direction>(layout_, troubled, index);
        if constexpr (dir >= dimension)
            return troubled(index) > 0.;
        else
            return detail::shifted<dir>(troubled, index, -1) > 0. && troubled(index) > 0.;
    }

    template<PointValueConversionMode mode, typename Field>
    auto getCellCentered(Field const& f, MeshIndex<dimension> index) const
    {
        static constexpr auto wlapl
            = (mode == PointValueConversionMode::ToPointValue) ? -1. / 24. : 1. / 24.;
        return f(index) + layout_.lapl(f, index) * wlapl;
    }

    template<auto direction, PointValueConversionMode mode, typename Field>
    auto getFaceCentered(Field const& f, MeshIndex<dimension> index) const
    {
        static constexpr auto wlapl
            = (mode == PointValueConversionMode::ToPointValue) ? -1. / 24. : 1. / 24.;
        return f(index) + layout_.template transverseLapl<direction>(f, index) * wlapl;
    }

    template<auto direction, PointValueConversionMode mode, typename Field>
    auto getEdgeCentered(Field const& f, MeshIndex<dimension> index) const
    {
        constexpr bool has_direction = (dimension == 3)
                                       || (dimension == 2 && direction != Direction::Z)
                                       || (dimension == 1 && direction == Direction::X);
        if constexpr (!has_direction)
            return f(index);
        else
        {
            static constexpr auto wlapl
                = (mode == PointValueConversionMode::ToPointValue) ? -1. / 24. : 1. / 24.;
            return f(index) + layout_.template directionalLapl<direction>(f, index) * wlapl;
        }
    }

    GridLayout layout_;
    ConversionLimiterInfo limiter_;
};
} // namespace PHARE::core

#endif
