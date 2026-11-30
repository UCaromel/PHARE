#ifndef PHARE_CORE_NUMERICS_POINT_VALUE_CONVERTER_HPP
#define PHARE_CORE_NUMERICS_POINT_VALUE_CONVERTER_HPP

#include "core/data/vecfield/vecfield_component.hpp"
#include "core/numerics/point_values_handler/troubled_cell_detector.hpp"
#include "core/numerics/reconstructions/fallback_study.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/point/point.hpp"

#include <cstdint>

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

        auto const& knobs    = RippleKnobs::get();
        bool const limited   = limiter_.enabled() && !knobs.noConv;
        bool const hydroOnly = limiter_.limitsHydroOnly();
        bool const blend     = limited && knobs.blend;
        auto const& troubled = pv.troubled;

        if (FallbackKnobs::get().rom()) // STUDY ONLY (exp/o4-fallback)
        {
            toPointValuesROM_(pv, state, limited, hydroOnly);
            return;
        }

        auto convert_cell = [&](auto const& src, auto& dst) {
            Point<std::uint32_t, dimension> amount;
            for (std::size_t i = 0; i < dimension; ++i)
                amount[i] = shrink;

            if (blend)
                layout_.evalOnShrinkedGhostBox(src, amount, [&](auto&... args) mutable {
                    dst(args...) = src(args...)
                                   + (1. - troubled(args...))
                                         * (getCellCentered<toPointValue>(src, {args...})
                                            - src(args...));
                });
            else if (limited)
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

            if (blend && !hydroOnly)
                layout_.evalOnShrinkedGhostBox(src, amount, [&](auto&... args) mutable {
                    dst(args...)
                        = src(args...)
                          + (1. - faceTroubleWeight<dir_tag>(layout_, troubled, {args...}))
                                * (getFaceCentered<dir_tag, toPointValue>(src, {args...})
                                   - src(args...));
                });
            else if (limited && !hydroOnly)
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

        auto const& knobs    = RippleKnobs::get();
        bool const skipping  = limiter_.skipsFluxAveraging();
        bool const blend     = skipping && knobs.blend;
        auto const& troubled = pv.troubled;

        pv.tmpE.copyData(E);
        pv.tmpFluxes.copyData(fluxes);

        auto convert_hydro_fluxes = [&]<auto dir_tag>(auto& src_rho_f, auto& src_rhov_f,
                                                      auto& src_etot_f, auto& dst_rho_f,
                                                      auto& dst_rhov_f, auto& dst_etot_f) {
            auto convert = [&](auto const& src, auto& dst) {
                if (FallbackKnobs::get().rom()
                    && !FallbackKnobs::get().romNoSkip) // STUDY ONLY: transverse term per direction
                {
                    layout_.evalOnBox(dst, [&](auto&... args) mutable {
                        MeshIndex<dimension> const index{args...};
                        if (skipping && faceIsTroubled<dir_tag>(layout_, troubled, index))
                        {
                            dst(index) = src(index);
                            return;
                        }
                        dst(index) = src(index) + transverseRom_<dir_tag>(pv, src, index) / 24.;
                    });
                    return;
                }
                if (knobs.skipAll)
                    layout_.evalOnBox(dst,
                                      [&](auto&... args) mutable { dst(args...) = src(args...); });
                else if (blend)
                    layout_.evalOnBox(dst, [&](auto&... args) mutable {
                        dst(args...)
                            = src(args...)
                              + (1. - faceTroubleWeight<dir_tag>(layout_, troubled, {args...}))
                                    * (getFaceCentered<dir_tag, toAverage>(src, {args...})
                                       - src(args...));
                    });
                else if (skipping)
                    layout_.evalOnBox(dst, [&](auto&... args) mutable {
                        dst(args...) = faceIsTroubled<dir_tag>(layout_, troubled, {args...})
                                           ? src(args...)
                                           : getFaceCentered<dir_tag, toAverage>(src, {args...});
                    });
                else
                    layout_.evalOnBox(dst, [&](auto&... args) mutable {
                        dst(args...) = getFaceCentered<dir_tag, toAverage>(src, {args...});
                    });
            };

            convert(src_rho_f, dst_rho_f);
            convert(src_etot_f, dst_etot_f);
            for (int i = 0; i < 3; ++i)
                convert(src_rhov_f(static_cast<core::Component>(i)),
                        dst_rhov_f(static_cast<core::Component>(i)));
        };

        convert_hydro_fluxes.template operator()<Direction::X>(
            pv.tmpFluxes.rho_fx, pv.tmpFluxes.rhoV_fx, pv.tmpFluxes.Etot_fx, fluxes.rho_fx,
            fluxes.rhoV_fx, fluxes.Etot_fx);
        if constexpr (dimension >= 2)
        {
            convert_hydro_fluxes.template operator()<Direction::Y>(
                pv.tmpFluxes.rho_fy, pv.tmpFluxes.rhoV_fy, pv.tmpFluxes.Etot_fy, fluxes.rho_fy,
                fluxes.rhoV_fy, fluxes.Etot_fy);

            if constexpr (dimension == 3)
                convert_hydro_fluxes.template operator()<Direction::Z>(
                    pv.tmpFluxes.rho_fz, pv.tmpFluxes.rhoV_fz, pv.tmpFluxes.Etot_fz, fluxes.rho_fz,
                    fluxes.rhoV_fz, fluxes.Etot_fz);
        }

        auto convert_edge = [&]<auto dir_tag>(auto const& src, auto& dst) {
            constexpr bool inPlane = dimension == 2 && dir_tag != Direction::Z;
            if (knobs.eNoAvg)
                layout_.evalOnBox(dst, [&](auto&... args) mutable { dst(args...) = src(args...); });
            else if (knobs.eMask && limiter_.enabled() && inPlane)
                layout_.evalOnBox(dst, [&](auto&... args) mutable {
                    auto const w = edgeTroubleWeight<dir_tag>(layout_, troubled, {args...});
                    dst(args...) = src(args...)
                                   + (1. - w) * (getEdgeCentered<dir_tag, toAverage>(src, {args...})
                                                 - src(args...));
                });
            else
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
    // ---------------- STUDY ONLY (exp/o4-fallback): reconstruction order map ----------------
    auto romField_(auto const& pv, std::size_t const d) const -> auto const&
    {
        return d == 0 ? pv.romX : (d == 1 ? pv.romY : pv.romZ);
    }

    // sum over the mesh directions d of w_d * second difference along d, w_d = ROM_d of the cell
    // (0 in a troubled cell of a limited conversion)
    double cellRom_(auto const& pv, auto const& f, MeshIndex<dimension> const& index,
                    bool const limited) const
    {
        if (limited && pv.troubled(index) > 0.)
            return 0.;
        double sum = 0.;
        for_N<dimension>([&](auto d) {
            constexpr auto dir = static_cast<Direction>(decltype(d)::value);
            sum += romField_(pv, decltype(d)::value)(index)
                   * layout_.template directionalLapl<dir>(f, index);
        });
        return sum;
    }

    // sum over the mesh directions t != normal of w_t * second difference along t on the face,
    // w_t = min ROM_t of the two cells of the face (the one cell at the ghost box ends; in a
    // direction the mesh lacks the quantity is the cell's own)
    template<auto normal>
    double transverseRom_(auto const& pv, auto const& f, MeshIndex<dimension> const& index) const
    {
        constexpr auto n = static_cast<std::size_t>(normal);
        double sum       = 0.;
        for_N<dimension>([&](auto d) {
            constexpr auto t = decltype(d)::value;
            if constexpr (t != n)
            {
                constexpr auto dir = static_cast<Direction>(t);
                auto const& rom    = romField_(pv, t);
                double w           = 1.;
                if constexpr (n < dimension)
                {
                    auto const lastCell = layout_.ghostEndIndex(QtyCentering::dual, normal);
                    if (index[n] > 0)
                        w = std::min(w, static_cast<double>(detail::shifted<n>(rom, index, -1)));
                    if (index[n] <= lastCell)
                        w = std::min(w, static_cast<double>(rom(index)));
                }
                else
                    w = rom(index);
                sum += w * layout_.template directionalLapl<dir>(f, index);
            }
        });
        return sum;
    }

    void toPointValuesROM_(auto& pv, auto const& state, bool const limited, bool const hydroOnly)
    {
        auto const shrinkBy = [](std::uint32_t const n, int const keep = -1) {
            Point<std::uint32_t, dimension> amount;
            for (std::size_t i = 0; i < dimension; ++i)
                amount[i] = (static_cast<int>(i) == keep) ? 0u : n;
            return amount;
        };
        auto const& troubled = pv.troubled;
        auto convert_cell    = [&](auto const& src, auto& dst) {
            layout_.evalOnShrinkedGhostBox(src, shrinkBy(1), [&](auto&... args) mutable {
                MeshIndex<dimension> const index{args...};
                dst(index) = src(index) - cellRom_(pv, src, index, limited) / 24.;
            });
        };
        convert_cell(state.rho, pv.rho);
        if (!hydroOnly)
            convert_cell(state.Etot, pv.Etot);
        for (int i = 0; i < 3; ++i)
            convert_cell(state.rhoV(static_cast<Component>(i)), pv.rhoV(static_cast<Component>(i)));

        auto convert_face = [&]<auto dir_tag>(auto const& src, auto& dst) {
            constexpr auto n = static_cast<int>(dir_tag);
            layout_.evalOnShrinkedGhostBox(
                src, shrinkBy(1, n < static_cast<int>(dimension) ? n : -1),
                [&](auto&... args) mutable {
                    MeshIndex<dimension> const index{args...};
                    if (limited && !hydroOnly
                        && faceIsTroubled<dir_tag>(layout_, troubled, index))
                        dst(index) = src(index);
                    else if (FallbackKnobs::get().hydroMode) // version (2): B conversion untouched
                        dst(index) = getFaceCentered<dir_tag, PointValueConversionMode::ToPointValue>(
                            src, index);
                    else
                        dst(index) = src(index) - transverseRom_<dir_tag>(pv, src, index) / 24.;
                });
        };
        convert_face.template operator()<Direction::X>(state.B(Component::X), pv.B(Component::X));
        convert_face.template operator()<Direction::Y>(state.B(Component::Y), pv.B(Component::Y));
        convert_face.template operator()<Direction::Z>(state.B(Component::Z), pv.B(Component::Z));

        if (hydroOnly)
        {
            using Scalar = GridLayout::Scalar;
            auto& m      = pv.magneticEnergy;
            auto& eh     = pv.hydroEnergy;
            layout_.evalOnShrinkedGhostBox(m, shrinkBy(1), [&](auto&... args) mutable {
                MeshIndex<dimension> const index{args...};
                auto const bx = GridLayout::template project<Scalar::Bx, Scalar::rho, 4>(
                    pv.B(Component::X), index);
                auto const by = GridLayout::template project<Scalar::By, Scalar::rho, 4>(
                    pv.B(Component::Y), index);
                auto const bz = GridLayout::template project<Scalar::Bz, Scalar::rho, 4>(
                    pv.B(Component::Z), index);
                m(index) = 0.5 * (bx * bx + by * by + bz * bz);
            });
            layout_.evalOnShrinkedGhostBox(eh, shrinkBy(2), [&](auto&... args) mutable {
                MeshIndex<dimension> const index{args...};
                eh(index) = state.Etot(index) - m(index) - layout_.lapl(m, index) / 24.;
            });
            layout_.evalOnShrinkedGhostBox(
                pv.Etot, shrinkBy(ConversionLimiterInfo::hydroEnergyShrink),
                [&](auto&... args) mutable {
                    MeshIndex<dimension> const index{args...};
                    pv.Etot(index) = eh(index) - cellRom_(pv, eh, index, true) / 24. + m(index);
                });
        }
    }
    // ---------------- end STUDY ONLY ----------------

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
                if (RippleKnobs::get().blend)
                    pv.Etot(index) = eh(index)
                                     - (1. - troubled(index)) * layout_.lapl(eh, index) / 24.
                                     + m(index);
                else
                    pv.Etot(index) = (troubled(index) > 0. && !RippleKnobs::get().noConv)
                                         ? eh(index) + m(index)
                                         : eh(index) - layout_.lapl(eh, index) / 24. + m(index);
            });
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
