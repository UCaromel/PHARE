#ifndef PHARE_TEST_MHD_HYBRID_EXTERNAL_FIELD_DECK_HPP
#define PHARE_TEST_MHD_HYBRID_EXTERNAL_FIELD_DECK_HPP

#include "tests/simulator/per_test.hpp"
#include "tests/core/models/test_external_field_fixtures.hpp"

#include "core/models/external_field_updater_defs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <functional>
#include <memory>
#include <numbers>
#include <string>

/*
 * External fields of the 16 x 16 periodic box of the jobs of these tests, given by the z component
 * of their potential (and y, for a uniform B0z), and how a job gets one: the python job is read
 * once per process, the tests change its dictionary.
 */
namespace external_field_deck
{
using Vec       = std::array<double, 3>;
using Potential = std::function<double(double x, double y)>;

double constexpr boxSize = 16.;

/**
 * @brief The potential of a square lattice of 2D dipoles, one per periodic box, each the uniformly
 * magnetized cylinder of DipoleExternalField: B0 is periodic, and without current but on the
 * surface of the cylinders. The sum over a row of the lattice is a cotangent; the rows are summed
 * in pairs, each tending to a constant exponentially.
 */
struct DipoleLattice
{
    std::array<double, 2> center;
    std::array<double, 2> moment;
    double radius;

    double operator()(double const x, double const y) const
    {
        using namespace std::complex_literals;
        auto constexpr pi = std::numbers::pi;

        std::complex<double> const r{std::remainder(x - center[0], boxSize), y - center[1]};
        double const row = std::round(r.imag() / boxSize); // the nearest dipole
        auto const near  = r - 1i * row * boxSize;

        std::complex<double> rows = 0.; // sum over the lattice of 1 / (r - r_dipole)
        for (int k = 0; k <= 8; ++k)
            for (int const sign : {-1, 1})
                if (k > 0 or sign > 0)
                    rows += pi / boxSize / std::tan(pi / boxSize * (r - 1i * (sign * k * boxSize)));
        auto const others = rows - 1. / near;

        // conj(1 / z) = z / |z|^2, clamped at the radius in the nearest cylinder
        double const r2      = std::max(std::norm(near), radius * radius);
        auto const direction = std::conj(others) + near / r2;
        return (moment[0] * direction.imag() - moment[1] * direction.real()) / (2. * pi);
    }
};


//! B0 = curl(a0z z) at a face of the mesh h, as the grid takes it: differences over one cell
inline Vec curlOf(Potential const& a0z, double const x, double const y, double const h)
{
    return {(a0z(x, y + 0.5 * h) - a0z(x, y - 0.5 * h)) / h,
            -(a0z(x + 0.5 * h, y) - a0z(x - 0.5 * h, y)) / h, 0.};
}


inline auto& dict()
{
    return PHARE::initializer::PHAREDictHandler::INSTANCE().dict();
}

//! the dictionary of the job, read if it is not yet, put back as the job made it when this goes
struct JobDict
{
    explicit JobDict(std::string const& job)
    {
        auto& input = StaticIntepreter::INSTANCE().input;
        if (!input)
        {
            input = std::make_shared<PHARE::initializer::PythonDataProvider>(job);
            input->read();
        }
        asRead = dict();
    }
    ~JobDict() { dict() = asRead; }

    JobDict(JobDict const&)            = delete;
    JobDict& operator=(JobDict const&) = delete;

    PHARE::initializer::PHAREDict asRead;
};

inline void
setExternalField(Potential const& a0z, Potential const& a0y = [](double, double) { return 0.; })
{
    using PHARE::core::Point;
    auto const functionOf = [](Potential const& a0) {
        return PHARE::core::spaceTimeFunction<2>(
            [a0](Point<double, 2> const& point, double) { return a0(point[0], point[1]); });
    };
    auto& field   = dict()["simulation"]["external_field"];
    field["type"] = static_cast<int>(PHARE::core::ExternalFieldUpdaterType::UserDefined);
    field["is_time_dependent"] = false;
    field["potential"]["x"]    = functionOf([](double, double) { return 0.; });
    field["potential"]["y"]    = functionOf(a0y);
    field["potential"]["z"]    = functionOf(a0z);
}

inline void setUniformExternalField(Vec const& B0)
{
    setExternalField([B0](double const x, double const y) { return B0[0] * y - B0[1] * x; },
                     [B0](double const x, double) { return B0[2] * x; });
}

//! a uniform initial vector of the MHD state: "velocity" or "magnetic"
inline void setUniform(std::string const& quantity, Vec const& v)
{
    using PHARE::core::Span;
    using PHARE::core::VectorSpan;
    auto& initializer = dict()["simulation"]["mhd_state"][quantity]["initializer"];
    for (std::size_t c = 0; c < 3; ++c)
        initializer[std::string{"xyz"[c]} + "_component"] = PHARE::initializer::InitFunction<2>{
            [value = v[c]](Span<double const> const& x, Span<double const> const&) {
                return std::static_pointer_cast<Span<double>>(
                    std::make_shared<VectorSpan<double>>(x.size(), value));
            }};
}

} // namespace external_field_deck

#endif
