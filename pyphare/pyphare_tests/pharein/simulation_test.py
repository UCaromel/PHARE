import contextlib
import io
import unittest
from unittest import mock

import numpy as np

from pyphare.core import phare_utilities
from pyphare.pharein import global_vars, simulation, tagging
from pyphare.pharein.external_field import DipoleExternalField
from pyphare.pharein.initialize import general, hybrid, mhd
from pyphare.pharein.mhd_model import MHDModel

from pyphare import pharein as ph


class TestSimulation(unittest.TestCase):
    def setUp(self):
        self.cells_array = [80, (80, 40), (80, 40, 12)]
        self.dl_array = [0.1, (0.1, 0.2), (0.1, 0.2, 0.3)]
        self.domain_size_array = [100.0, (100.0, 80.0), (100.0, 80.0, 20.0)]
        self.ndim = [1, 2]  # TODO https://github.com/PHAREHUB/PHARE/issues/232
        self.layout = "yee"
        self.time_step = 0.001
        self.time_step_nbr = 1000
        self.final_time = 1.0
        global_vars.sim = None

    def test_dl(self):
        for cells, domain_size, dim in zip(
            self.cells_array, self.domain_size_array, self.ndim
        ):
            j = simulation.Simulation(
                time_step_nbr=self.time_step_nbr,
                cells=cells,
                domain_size=domain_size,
                final_time=self.final_time,
            )

            if phare_utilities.none_iterable(domain_size, cells):
                domain_size = phare_utilities.listify(domain_size)
                cells = phare_utilities.listify(cells)

            for d in np.arange(dim):
                self.assertEqual(j.dl[d], domain_size[d] / float(cells[d]))

            global_vars.sim = None

    def test_boundaries_default_periodic(self):
        j = simulation.Simulation(
            time_step_nbr=1000,
            cells=80,
            domain_size=10,
            final_time=1.0,
        )

        for d in np.arange(j.ndim):
            self.assertTrue(j.periodicities[d])

    def test_boundary_types_kwarg_rejected(self):
        with self.assertRaises(ValueError):
            simulation.Simulation(
                time_step_nbr=1000,
                boundary_types="periodic",
                cells=80,
                domain_size=10,
                final_time=1000,
            )

    def test_time_step(self):
        s = simulation.Simulation(
            time_step_nbr=1000,
            cells=80,
            domain_size=10,
            final_time=10,
        )
        self.assertEqual(0.01, s.time_stepper.time_step)

    # ---- physical outer boundary conditions ----------------------------------

    def _mhd_kwargs(self, **overrides):
        kwargs = dict(
            time_step_nbr=1,
            cells=80,
            domain_size=10,
            final_time=1.0,
            model_options=["MHDModel"],
            mhd_timestepper="SSPRK4_5",
            reconstruction="WENOZ",
            limiter="None",
            riemann="Rusanov",
        )
        kwargs.update(overrides)
        return kwargs

    def test_boundaries_default_none(self):
        # without a domain_boundaries dict every location is periodic and defaults to 'none'
        global_vars.sim = None
        s = simulation.Simulation(**self._mhd_kwargs())
        self.assertEqual([True], s.periodicities)
        for loc in ("xlower", "xupper"):
            self.assertEqual("none", s.domain_boundaries[loc].type)

    def test_physical_direction_requires_both_locations(self):
        # giving only one side of a direction must be rejected
        global_vars.sim = None
        with self.assertRaises(ValueError):
            simulation.Simulation(
                **self._mhd_kwargs(domain_boundaries={"xlower": {"type": "open"}})
            )

    def test_inflow_velocity_scalar_normalized_signed(self):
        # a scalar inflow speed becomes the signed inward-normal component
        global_vars.sim = None
        s = simulation.Simulation(
            **self._mhd_kwargs(
                domain_boundaries={
                    "xlower": {
                        "type": "super-magnetofast-inflow",
                        "velocity": 2.0,
                        "density": 1.0,
                        "pressure": 1.0,
                        "B": [0.5, 1.0, 0.0],
                    },
                    "xupper": {"type": "open"},
                },
            )
        )
        self.assertEqual([False], s.periodicities)
        vx, vy, vz = s.domain_boundaries["xlower"].velocity
        self.assertEqual((2.0, 0.0, 0.0), (vx, vy, vz))  # +x inward at lower

    def test_inflow_scalar_B_rejected(self):
        # the magnetic field of an inflow must be a 3-vector, not a scalar
        global_vars.sim = None
        with self.assertRaises((TypeError, ValueError)):
            simulation.Simulation(
                **self._mhd_kwargs(
                    domain_boundaries={
                        "xlower": {
                            "type": "super-magnetofast-inflow",
                            "velocity": 2.0,
                            "density": 1.0,
                            "pressure": 1.0,
                            "B": 0.5,
                        },
                        "xupper": {"type": "open"},
                    },
                )
            )

    def _inflow_sim(self, velocity=2.0, B=(0.5, 1.0, 0.0), **overrides):
        global_vars.sim = None
        return simulation.Simulation(
            **self._mhd_kwargs(
                domain_boundaries={
                    "xlower": {
                        "type": "super-magnetofast-inflow",
                        "velocity": velocity,
                        "density": 1.0,
                        "pressure": 1.0,
                        "B": list(B),
                    },
                    "xupper": {"type": "open"},
                },
                **overrides,
            )
        )

    def test_inflow_consistent_normal_b_accepted(self):
        s = self._inflow_sim()
        MHDModel(bx=lambda x: 0.5 + 0.1 * np.sin(np.pi * x / 10.0), by=lambda x: 1.0)
        self.assertIs(s, global_vars.sim)
        self.assertIsNotNone(s.model)

    def test_inflow_inconsistent_normal_b_rejected(self):
        self._inflow_sim()
        with self.assertRaises(ValueError):
            MHDModel(bx=lambda x: 0.7 + x * 0, by=lambda x: 1.0)

    def test_inflow_oblique_inconsistent_normal_b_rejected(self):
        self._inflow_sim(velocity=[2.0, 0.5, 0.0])
        with self.assertRaises(ValueError):
            MHDModel(bx=lambda x: 0.7 + x * 0, by=lambda x: 1.0)

    def test_inflow_normal_b_checked_along_whole_face(self):
        self._inflow_sim(cells=(80, 40), domain_size=(10.0, 8.0))
        with self.assertRaises(ValueError):
            MHDModel(bx=lambda x, y: 0.5 + 0.01 * np.sin(2 * np.pi * y / 8.0))

    def test_inflow_normal_b_from_vector_potential_accepted(self):
        s = self._inflow_sim(cells=(80, 40), domain_size=(10.0, 8.0))
        MHDModel(az=lambda x, y: 0.5 * y - 1.0 * x)
        self.assertIsNotNone(s.model)

    def test_inflow_normal_b_from_vector_potential_rejected(self):
        self._inflow_sim(cells=(80, 40), domain_size=(10.0, 8.0))
        with self.assertRaises(ValueError):
            MHDModel(az=lambda x, y: 0.7 * y - 1.0 * x)

    def test_validated_only_when_periodicity_is_checked(self):
        global_vars.sim = None
        simulation.Simulation(
            **self._mhd_kwargs(cells=(80, 40), domain_size=(10.0, 8.0))
        )
        self.assertTrue(MHDModel(az=lambda x, y: 0.5 * y - 1.0 * x).validated)

        global_vars.sim = None
        simulation.Simulation(**self._mhd_kwargs())
        self.assertFalse(MHDModel(bx=lambda x: x).validated)

    def test_inflow_normal_b_checked_at_upper_face(self):
        global_vars.sim = None
        simulation.Simulation(
            **self._mhd_kwargs(
                domain_boundaries={
                    "xlower": {"type": "open"},
                    "xupper": {
                        "type": "super-magnetofast-inflow",
                        "velocity": 2.0,
                        "density": 1.0,
                        "pressure": 1.0,
                        "B": [0.5, 1.0, 0.0],
                    },
                },
            )
        )
        with self.assertRaises(ValueError):
            MHDModel(bx=lambda x: np.where(x > 9.0, 0.6, 0.5), by=lambda x: 1.0)

    def _inflow_sim_2d(self, with_external_field):
        sim = self._inflow_sim(cells=(80, 40), domain_size=(10.0, 8.0))
        if with_external_field:
            DipoleExternalField(position=(5.0, 4.0), moment=(0.0, 1.0), radius=1.0)
        return sim

    def test_inflow_normal_b_skipped_for_b1_with_external_field(self):
        s = self._inflow_sim_2d(with_external_field=True)
        MHDModel(b1x=lambda x, y: 0.7 + 0 * x)
        self.assertIsNotNone(s.model)

    def test_inflow_normal_b_checked_for_b1_without_external_field(self):
        self._inflow_sim_2d(with_external_field=False)
        with self.assertRaises(ValueError):
            MHDModel(b1x=lambda x, y: 0.7 + 0 * x)

    def test_inflow_normal_b_checked_for_total_with_external_field(self):
        self._inflow_sim_2d(with_external_field=True)
        with self.assertRaises(ValueError):
            MHDModel(bx=lambda x, y: 0.7 + 0 * x)

    def test_b1_with_vector_potential_rejected(self):
        global_vars.sim = None
        simulation.Simulation(
            **self._mhd_kwargs(cells=(80, 40), domain_size=(10.0, 8.0))
        )
        with self.assertRaises(ValueError):
            MHDModel(b1z=lambda x, y: 0 * x, az=lambda x, y: 0.5 * y - 1.0 * x)

    def tagging_simulation(self, **kwargs):
        return simulation.Simulation(
            time_step_nbr=self.time_step_nbr,
            cells=self.cells_array[0],
            domain_size=self.domain_size_array[0],
            final_time=self.final_time,
            max_nbr_levels=2,
            refinement="tagging",
            **kwargs,
        )

    def test_tagging_unknown_top_level_key_raises(self):
        with self.assertRaises(ValueError):
            tagging.resolve_tagging(
                refinement="tagging",
                tagging={"method": "lohner-per-direction", "quantites": {"rho": 0.4}},
            )

    def test_tagging_without_refinement_raises(self):
        with self.assertRaises(ValueError):
            tagging.resolve_tagging(
                max_nbr_levels=3,
                tagging={"method": "lohner-per-direction", "quantities": {"B": 0.1}},
            )

    def test_tagging_valid_spec_normalizes(self):
        tag = tagging.resolve_tagging(
            refinement="tagging",
            tagging={
                "method": "lohner-per-direction",
                "quantities": {"B": {"threshold": 0.3, "reltol": 0.02}, "rho": 0.4},
            },
        )
        self.assertIsInstance(tag, tagging.LohnerPerDirectionTagging)
        self.assertEqual(tag.method, "lohner-per-direction")
        self.assertEqual(
            tag.quantities,
            [
                ("B", {"threshold": 0.3, "reltol": 0.02, "ref_magnitude": 1e-8}),
                ("rho", {"threshold": 0.4, "reltol": 0.01, "ref_magnitude": 1e-8}),
            ],
        )

    def test_tagging_lohner_default_params(self):
        tag = tagging.resolve_tagging(
            refinement="tagging",
            tagging={"method": "lohner-per-direction", "quantities": {"B": 0.1}},
        )
        self.assertEqual(
            tag.quantities,
            [("B", {"threshold": 0.1, "reltol": 0.01, "ref_magnitude": 1e-8})],
        )

    def test_tagging_lohner_cross_derivatives(self):
        tag = tagging.resolve_tagging(
            refinement="tagging",
            tagging={
                "method": "lohner-cross-derivatives",
                "quantities": {"B": {"threshold": 0.2, "ref_magnitude": 1e-6}},
            },
        )
        self.assertIsInstance(tag, tagging.LohnerCrossDerivativesTagging)
        self.assertEqual(tag.method, "lohner-cross-derivatives")
        self.assertEqual(
            tag.quantities,
            [("B", {"threshold": 0.2, "reltol": 0.01, "ref_magnitude": 1e-6})],
        )

    def test_tagging_list_form(self):
        as_list = tagging.resolve_tagging(
            refinement="tagging",
            tagging={
                "method": "lohner-per-direction",
                "quantities": [("B", 0.1), ("rho", {"threshold": 0.2, "reltol": 0.0})],
            },
        )
        as_dict = tagging.resolve_tagging(
            refinement="tagging",
            tagging={
                "method": "lohner-per-direction",
                "quantities": {"B": 0.1, "rho": {"threshold": 0.2, "reltol": 0.0}},
            },
        )
        self.assertEqual(as_list.quantities, as_dict.quantities)

    def test_tagging_unknown_quantity_key_raises(self):
        with self.assertRaises(ValueError) as error:
            tagging.resolve_tagging(
                refinement="tagging",
                tagging={"quantities": {"B": {"threshold": 0.1, "reltol": 0.1}}},
            )
        self.assertIn("reltol", str(error.exception))
        self.assertIn("threshold", str(error.exception))

    def test_tagging_dict_without_threshold_raises(self):
        with self.assertRaises(ValueError) as error:
            tagging.resolve_tagging(
                refinement="tagging",
                tagging={
                    "method": "lohner-per-direction",
                    "quantities": {"B": {"reltol": 0.1}},
                },
            )
        self.assertIn("threshold", str(error.exception))

    def test_tagging_params_key_rejected(self):
        with self.assertRaises(ValueError):
            tagging.resolve_tagging(
                refinement="tagging",
                tagging={"method": "lohner-per-direction", "params": {"reltol": 0.1}},
            )

    def test_tagging_lohner_negative_rejected(self):
        for key, value in (("reltol", -0.1), ("ref_magnitude", -1.0)):
            with self.assertRaises(ValueError) as error:
                tagging.resolve_tagging(
                    refinement="tagging",
                    tagging={
                        "method": "lohner-per-direction",
                        "quantities": {"B": {"threshold": 0.1, key: value}},
                    },
                )
            self.assertIn(key, str(error.exception))

    def test_tagging_non_finite_parameters_rejected(self):
        cases = [
            ("lohner-per-direction", "reltol", float("nan")),
            ("lohner-per-direction", "ref_magnitude", float("nan")),
            ("lohner-cross-derivatives", "ref_magnitude", float("inf")),
            ("gradient-scale", "ref_magnitude", float("nan")),
            ("gradient-scale", "ref_magnitude", float("inf")),
            ("default", "threshold", float("nan")),
        ]
        for method, key, value in cases:
            spec = (
                {"threshold": 0.1, "ref_magnitude": 0.1}
                if method == "gradient-scale"
                else {}
            )
            spec = {"threshold": 0.1, **spec, key: value}
            with self.subTest(method=method, key=key, value=value):
                with self.assertRaises(ValueError) as error:
                    tagging.resolve_tagging(
                        refinement="tagging",
                        tagging={"method": method, "quantities": {"B": spec}},
                    )
                self.assertIn(key, str(error.exception))

    def test_tagging_explicit_none_is_not_a_number(self):
        with self.assertRaises(TypeError) as error:
            tagging.resolve_tagging(
                refinement="tagging",
                tagging={
                    "method": "lohner-per-direction",
                    "quantities": {"B": {"threshold": 0.1, "reltol": None}},
                },
            )
        self.assertIn("reltol must be a number", str(error.exception))

    def test_tagging_malformed_list_entries_rejected(self):
        for entry in ("Bx", ("B",), ("B", 0.1, 0.2), (1, 0.1)):
            with self.subTest(entry=entry):
                with self.assertRaises(TypeError) as error:
                    tagging.resolve_tagging(
                        refinement="tagging", tagging={"quantities": [entry]}
                    )
                self.assertIn("(name, threshold or dict)", str(error.exception))

    def test_tagging_string_thresholds_rejected(self):
        with self.assertRaises(TypeError):
            tagging.resolve_tagging(
                refinement="tagging", tagging={"quantities": {"B": "0.1"}}
            )
        with self.assertRaises(TypeError) as error:
            tagging.resolve_tagging(refinement="tagging", tagging_threshold="0.1")
        self.assertIn("tagging_threshold", str(error.exception))

    def test_tagging_numeric_types_become_float(self):
        tag = tagging.resolve_tagging(
            refinement="tagging",
            tagging={
                "method": "lohner-per-direction",
                "quantities": {
                    "B": 1,
                    "rho": {"threshold": np.float32(0.25), "reltol": 0},
                },
            },
        )
        self.assertEqual(
            tag.quantities,
            [
                ("B", {"threshold": 1.0, "reltol": 0.01, "ref_magnitude": 1e-8}),
                ("rho", {"threshold": 0.25, "reltol": 0.0, "ref_magnitude": 1e-8}),
            ],
        )
        for _, parameters in tag.quantities:
            for value in parameters.values():
                self.assertIs(type(value), float)
        with self.assertRaises((TypeError, ValueError)):
            tagging.resolve_tagging(
                refinement="tagging", tagging={"quantities": {"B": True}}
            )

    def test_gradient_scale_spec(self):
        tag = tagging.resolve_tagging(
            refinement="tagging",
            tagging={
                "method": "gradient-scale",
                "quantities": {
                    "B": {"threshold": 0.1, "ref_magnitude": 0.01},
                    "rho": {"threshold": 0.2, "ref_magnitude": 0.05},
                },
            },
        )
        self.assertIsInstance(tag, tagging.GradientScaleTagging)
        self.assertEqual(tag.method, "gradient-scale")
        self.assertEqual(
            tag.quantities,
            [
                ("B", {"threshold": 0.1, "ref_magnitude": 0.01}),
                ("rho", {"threshold": 0.2, "ref_magnitude": 0.05}),
            ],
        )

    def test_gradient_scale_ref_magnitude_required(self):
        with self.assertRaises(ValueError) as error:
            tagging.resolve_tagging(
                refinement="tagging",
                tagging={"method": "gradient-scale", "quantities": {"B": 0.1}},
            )
        self.assertIn("ref_magnitude", str(error.exception))

    def test_gradient_scale_without_quantities_raises(self):
        with self.assertRaises(ValueError) as error:
            tagging.resolve_tagging(
                refinement="tagging", tagging={"method": "gradient-scale"}
            )
        self.assertIn("ref_magnitude", str(error.exception))
        self.assertIn("quantities", str(error.exception))
        self.assertNotIn("'B'", str(error.exception))

    def test_gradient_scale_ref_magnitude_must_be_positive(self):
        for ref_magnitude in (0.0, -1.0):
            with self.assertRaises(ValueError) as error:
                tagging.resolve_tagging(
                    refinement="tagging",
                    tagging={
                        "method": "gradient-scale",
                        "quantities": {
                            "B": {"threshold": 0.1, "ref_magnitude": ref_magnitude}
                        },
                    },
                )
            self.assertIn("ref_magnitude", str(error.exception))

    def test_gradient_scale_rejects_reltol(self):
        with self.assertRaises(ValueError) as error:
            tagging.resolve_tagging(
                refinement="tagging",
                tagging={
                    "method": "gradient-scale",
                    "quantities": {
                        "B": {"threshold": 0.1, "ref_magnitude": 0.1, "reltol": 0.1}
                    },
                },
            )
        self.assertIn("reltol", str(error.exception))

    def test_tagging_old_lohner_name_rejected(self):
        with self.assertRaises(ValueError) as error:
            tagging.resolve_tagging(refinement="tagging", tagging={"method": "lohner"})
        self.assertIn("lohner-per-direction", str(error.exception))

    def test_tagging_none_when_not_tagging(self):
        self.assertIsNone(tagging.resolve_tagging())

    def test_tagging_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            tagging.resolve_tagging(refinement="tagging", tagging={"method": "wavelet"})

    def test_tagging_not_available_rejected(self):
        for name in ("J", "Ey", "V", "pressure", "massDensity"):
            with self.assertRaises(ValueError) as error:
                tagging.resolve_tagging(
                    refinement="tagging", tagging={"quantities": {name: 0.1}}
                )
            self.assertIn("not available for tagging yet", str(error.exception))

    def test_tagging_duplicate_quantity_rejected(self):
        with self.assertRaises(ValueError) as error:
            tagging.resolve_tagging(
                refinement="tagging", tagging={"quantities": [("B", 0.1), ("B", 0.4)]}
            )
        self.assertIn("given more than once", str(error.exception))

    def test_tagging_fallback_uses_tagging_threshold(self):
        expected = [
            (
                {"method": "lohner-per-direction"},
                {"reltol": 0.01, "ref_magnitude": 1e-8},
            ),
            ({"quantities": {}}, {}),
            (None, {}),
        ]
        for spec, parameters in expected:
            tag = tagging.resolve_tagging(
                refinement="tagging", tagging_threshold=0.3, tagging=spec
            )
            self.assertEqual(tag.quantities, [("B", {"threshold": 0.3, **parameters})])

    def test_re_numpify_does_not_corrupt_tagging_quantities(self):
        quantities = [
            ("B", {"threshold": 0.1, "reltol": 0.01, "ref_magnitude": 1e-8}),
            ("rho", {"threshold": 0.4, "reltol": 0.02, "ref_magnitude": 1e-8}),
        ]
        tag = tagging.LohnerPerDirectionTagging(quantities=[*quantities])
        simulation.re_numpify_recursive(tag, "quantities")
        self.assertEqual(tag.quantities, quantities)
        self.assertIsInstance(tag.quantities, list)
        self.assertIsInstance(tag.quantities[0], tuple)
        self.assertIs(type(tag.quantities[0][1]["threshold"]), float)

    def test_re_numpify_still_numpifies_homogeneous_numeric_lists(self):
        owner = simulation.Simulation.__new__(simulation.Simulation)
        object.__setattr__(owner, "cells", [80, 40, 12])
        simulation.re_numpify_recursive(owner, "cells")
        self.assertIsInstance(owner.cells, np.ndarray)
        np.testing.assert_array_equal(owner.cells, np.array([80, 40, 12]))

    def test_tagging_serialize_deserialize_roundtrip_preserves_quantities(self):
        sim = self.tagging_simulation(
            tagging={
                "method": "lohner-per-direction",
                "quantities": {"B": 0.1, "rho": {"threshold": 0.4, "reltol": 0.02}},
            },
        )
        restored = simulation.deserialize(simulation.serialize(sim))
        self.assertEqual(
            restored.tagging.quantities,
            [
                ("B", {"threshold": 0.1, "reltol": 0.01, "ref_magnitude": 1e-8}),
                ("rho", {"threshold": 0.4, "reltol": 0.02, "ref_magnitude": 1e-8}),
            ],
        )
        for _, parameters in restored.tagging.quantities:
            for value in parameters.values():
                self.assertIs(type(value), float)

    def test_default_path_populates_legacy_keys(self):
        sim = self.tagging_simulation()
        dp = FakeDictPopulator()
        general.populate_amr(dp, sim)

        base = "simulation/AMR/refinement/tagging/"
        tagging_calls = {
            path[len(base) :]: value
            for path, value in dp.calls.items()
            if path.startswith(base)
        }
        self.assertEqual(
            tagging_calls,
            {
                "method": "auto",
                "threshold": 0.1,
                "nbr_quantities": 1,
                "Q0/name": "B",
                "Q0/threshold": 0.1,
            },
        )
        self.assertEqual(sim.tagging.method, "default")

    def model_method(self, module, key):
        dp = FakeDictPopulator()
        with mock.patch.object(module, "DictPopulator", lambda: dp):
            module.populateDict(global_vars.sim)
        return dp.calls[f"simulation/AMR/refinement/tagging/{key}"]

    def test_method_reaches_model_method_keys(self):
        def one(x):
            return 1.0 + 0.0 * x

        for method in (
            "default",
            "lohner-per-direction",
            "lohner-cross-derivatives",
        ):
            global_vars.sim = None
            self.tagging_simulation(tagging={"method": method})
            ph.MaxwellianFluidModel(bx=one, by=one, bz=one, protons={"density": one})
            ph.ElectronModel(closure="isothermal", Te=0.0)
            self.assertEqual(self.model_method(hybrid, "hybrid_method"), method)

            global_vars.sim = None
            self.tagging_simulation(
                tagging={"method": method},
                model_options=["MHDModel"],
                reconstruction="Linear",
                limiter="VanLeer",
                riemann="Rusanov",
                mhd_timestepper="TVDRK2",
            )
            ph.MHDModel(
                density=one, vx=one, vy=one, vz=one, bx=one, by=one, bz=one, p=one
            )
            self.assertEqual(self.model_method(mhd, "mhd_method"), method)

    # ---- electrons ----

    def test_electron_density_floor_reaches_the_dict(self):
        self.tagging_simulation()
        paths = dict(ph.ElectronModel(closure="isothermal", density_floor=0.2).dict_path())
        self.assertEqual(paths["electrons/density_floor"], 0.2)

    def test_electron_density_floor_must_be_finite_and_positive(self):
        self.tagging_simulation()
        for density_floor in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ph.ElectronModel(closure="isothermal", density_floor=density_floor)

    def test_unknown_electron_closure_is_refused(self):
        self.tagging_simulation()
        with self.assertRaises(ValueError):
            ph.ElectronModel(closure="polytropic")

    # ---- static refinement boxes may touch a non-periodic face, never a periodic edge ----

    def _boxes_sim(self, refinement_boxes, nonperiodic_x=True, nonperiodic_y=False):
        global_vars.sim = None
        domain_boundaries = {}
        for direction, nonperiodic in (("x", nonperiodic_x), ("y", nonperiodic_y)):
            if nonperiodic:
                domain_boundaries[direction + "lower"] = {"type": "open"}
                domain_boundaries[direction + "upper"] = {"type": "open"}
        kwargs = dict(
            time_step=0.001,
            final_time=0.01,
            cells=(40, 40),
            dl=(0.1, 0.1),
            refinement="boxes",
            refinement_boxes=refinement_boxes,
        )
        if domain_boundaries:
            kwargs["domain_boundaries"] = domain_boundaries
        return simulation.Simulation(**kwargs)

    def test_refinement_box_touching_nonperiodic_face_accepted(self):
        s = self._boxes_sim({"L0": {"B0": [(20, 10), (39, 20)]}})  # touches x upper
        self.assertEqual(1, len(s.refinement_boxes["L0"]))
        self._boxes_sim({"L0": {"B0": [(0, 10), (10, 20)]}})  # touches x lower

    def test_refinement_box_crossing_nonperiodic_face_refused(self):
        with self.assertRaises(ValueError):
            self._boxes_sim({"L0": {"B0": [(20, 10), (40, 20)]}})

    def test_refinement_box_touching_periodic_x_edge_refused(self):
        with self.assertRaises(ValueError):
            self._boxes_sim({"L0": {"B0": [(20, 10), (39, 20)]}}, nonperiodic_x=False)

    def test_refinement_box_touching_periodic_y_edge_refused(self):
        for nonperiodic_x in (True, False):
            with self.assertRaises(ValueError):
                self._boxes_sim({"L0": {"B0": [(20, 0), (30, 20)]}}, nonperiodic_x=nonperiodic_x)

    def test_refinement_box_two_levels_keep_buffer_except_at_nonperiodic_face(self):
        # the level-1 box covers level-1 cells x 40..79 (x upper face is 79), y 20..41 (nesting buffer 1)
        level1 = {"B0": [(20, 10), (39, 20)]}

        touches_face_buffer_kept_in_y = {"B0": [(60, 26), (79, 36)]}
        self._boxes_sim({"L0": level1, "L1": touches_face_buffer_kept_in_y})

        inside_y_buffer = {"B0": [(60, 20), (79, 36)]}  # y allowed from 21 to 40
        with self.assertRaises(ValueError):
            self._boxes_sim({"L0": level1, "L1": inside_y_buffer})

        inside_interior_x_buffer = {"B0": [(40, 26), (60, 36)]}  # x edge 40 is not a face
        with self.assertRaises(ValueError):
            self._boxes_sim({"L0": level1, "L1": inside_interior_x_buffer})

    def test_refinement_box_across_two_touching_coarser_boxes(self):
        # level 1 is a staircase: its boxes touch at level-1 x = 40, and both hold y 24..35
        narrow, wide = [(10, 12), (19, 17)], [(20, 10), (30, 20)]
        level1 = {"B0": narrow, "B1": wide}

        across_the_seam = {"B0": [(30, 25), (50, 34)]}
        self._boxes_sim({"L0": level1, "L1": across_the_seam})

        in_the_buffer_of_the_narrow_box = {"B0": [(30, 24), (50, 34)]}
        with self.assertRaises(ValueError):
            self._boxes_sim({"L0": level1, "L1": in_the_buffer_of_the_narrow_box})

        one_cell_apart = {"B0": [(9, 12), (18, 17)], "B1": wide}
        with self.assertRaises(ValueError):
            self._boxes_sim({"L0": one_cell_apart, "L1": across_the_seam})

    def test_denoise_reaches_model_keys_with_model_defaults(self):
        def one(*xyz):
            return 1.0 + 0.0 * xyz[0]

        mhd_options = dict(
            model_options=["MHDModel"],
            reconstruction="Linear",
            limiter="VanLeer",
            riemann="Rusanov",
            mhd_timestepper="TVDRK2",
        )
        # hybrid default 2 / 4 in 1D / 2D, MHD default off; a given value applies to both
        for cells, domain_size, hybrid_default in (
            (80, 100.0, 2),
            ((80, 40), (100.0, 80.0), 4),
        ):
            for denoise, hybrid_K, mhd_K in (
                (None, hybrid_default, 0),
                (0, 0, 0),
                (3, 3, 3),
            ):
                spec = {} if denoise is None else {"denoise": denoise}
                common = dict(
                    time_step_nbr=self.time_step_nbr,
                    cells=cells,
                    domain_size=domain_size,
                    final_time=self.final_time,
                    max_nbr_levels=2,
                    refinement="tagging",
                    tagging=spec,
                )

                global_vars.sim = None
                simulation.Simulation(**common)
                ph.MaxwellianFluidModel(
                    bx=one, by=one, bz=one, protons={"density": one}
                )
                ph.ElectronModel(closure="isothermal", Te=0.0)
                self.assertEqual(self.model_method(hybrid, "hybrid_denoise"), hybrid_K)

                global_vars.sim = None
                simulation.Simulation(**common, **mhd_options)
                ph.MHDModel(
                    density=one, vx=one, vy=one, vz=one, bx=one, by=one, bz=one, p=one
                )
                self.assertEqual(self.model_method(mhd, "mhd_denoise"), mhd_K)

    def test_denoise_invalid_rejected(self):
        for bad in (-1, 1.5, True, "4"):
            with self.assertRaisesRegex(
                ValueError, "'denoise' must be an integer >= 0"
            ):
                tagging.resolve_tagging(refinement="tagging", tagging={"denoise": bad})
        # 1D: a 3-cell block can't hold 4 tags, every tag would be removed
        with self.assertRaisesRegex(ValueError, r"'denoise' must be <= 3 \(3\^ndim\)"):
            self.tagging_simulation(tagging={"denoise": 4})

    def test_regrid_default_auto_written(self):
        for kwargs, expected in (({}, "auto"), ({"regrid": "always"}, "always")):
            global_vars.sim = None
            sim = self.tagging_simulation(**kwargs)
            dp = FakeDictPopulator()
            general.populate_amr(dp, sim)
            self.assertEqual(dp.calls["simulation/AMR/regrid"], expected)

    def test_regrid_margin(self):
        sim = self.tagging_simulation(tag_buffer=4, regrid_margin=4)
        dp = FakeDictPopulator()
        general.populate_amr(dp, sim)
        self.assertEqual(dp.calls["simulation/AMR/regrid_margin"], 4)
        for wrong in (
            {"tag_buffer": 4, "regrid_margin": 5},
            {"tag_buffer": 4, "regrid_margin": -1},
            {"tag_buffer": 4, "regrid_margin": 2.5},
            {"tag_buffer": 4, "regrid_margin": 2, "regrid": "always"},
        ):
            global_vars.sim = None
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "regrid_margin"):
                self.tagging_simulation(**wrong)

    def test_region_of_a_quantity(self):
        region = ((0.1,), (0.3,))
        sim = self.tagging_simulation(
            tagging={"quantities": {"Bx": 0.1, "By": {"threshold": 0.2, "region": region}}}
        )
        dp = FakeDictPopulator()
        general.populate_amr(dp, sim)
        base = "simulation/AMR/refinement/tagging/"
        self.assertEqual(dp.calls[base + "Q1/region/lower/x"], 0.1)
        self.assertEqual(dp.calls[base + "Q1/region/upper/x"], 0.3)
        self.assertFalse([path for path in dp.calls if "Q0/region" in path])

    def test_wrong_region_rejected(self):
        for region, error, message in (
            ((0.1, 0.3, 0.5), TypeError, "two points"),
            (0.1, TypeError, "two points"),
            (("a", "b"), TypeError, "must be a number"),
            ((0.3, 0.1), ValueError, "below the upper one"),
            (((0.1, 0.1), 0.3), ValueError, "below the upper one"),
            (((0.1, 0.1), (0.3, 0.3)), ValueError, "2 coordinates in a 1D"),
        ):
            global_vars.sim = None
            quantities = {"By": {"threshold": 0.2, "region": region}}
            with self.subTest(region), self.assertRaisesRegex(error, message):
                self.tagging_simulation(tagging={"quantities": quantities})

    def test_finest_level_of_a_quantity(self):
        def tagging(finest_level):
            global_vars.sim = None
            quantities = {
                "Bx": 0.1,
                "By": {"threshold": 0.2, "finest_level": finest_level},
            }
            return self.tagging_simulation(tagging={"quantities": quantities})

        dp = FakeDictPopulator()
        general.populate_amr(dp, tagging(finest_level=1))
        base = "simulation/AMR/refinement/tagging/"
        self.assertEqual(dp.calls[base + "Q1/finest_level"], 1)
        self.assertNotIn(base + "Q0/finest_level", dp.calls)
        for wrong in (0, 1.5, "1", True):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "finest_level"):
                tagging(wrong)

    def test_regrid_invalid_rejected(self):
        with self.assertRaisesRegex(ValueError, "regrid must be one of"):
            self.tagging_simulation(regrid="never")


def hall_density_in_dict():
    """What the C++ Hall term of MHD is given for its density."""
    dp = FakeDictPopulator()
    mhd._populate_hall_density(dp, global_vars.sim)
    return {path.split("/")[-1]: value for path, value in dp.calls.items()}


class MHDHallDensityTest(unittest.TestCase):
    """density_floor and hall_limiter in a run with MHD alone"""

    def tearDown(self):
        global_vars.sim = None

    def simulation(self, **overrides):
        global_vars.sim = None
        kwargs = dict(
            time_step=0.001,
            time_step_nbr=10,
            cells=(40, 40),
            dl=(0.5, 0.25),
            model_options=["MHDModel"],
            max_mhd_level=1,
            reconstruction="WENOZ",
            limiter="None",
            riemann="Rusanov",
            mhd_timestepper="TVDRK3",
            hall=True,
        )
        return simulation.Simulation(**{**kwargs, **overrides})

    def test_off_by_default(self):
        self.simulation()
        self.assertEqual(hall_density_in_dict(), {"hall_limiter_coefficient": 0.0})
        self.simulation(hall=False, hall_limiter=False)
        self.assertEqual(hall_density_in_dict(), {"hall_limiter_coefficient": 0.0})

    def test_reach_the_dict(self):
        self.simulation(density_floor=0.2)
        self.assertEqual(
            hall_density_in_dict(), {"density_floor": 0.2, "hall_limiter_coefficient": 0.0}
        )
        self.simulation(hall_limiter=True)
        self.assertEqual(
            hall_density_in_dict(), {"hall_limiter_coefficient": 4 * 0.001 / 0.25**2}
        )

    def test_same_validation_as_the_electron_model(self):
        for density_floor in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "density_floor should be"):
                self.simulation(density_floor=density_floor)
        for hall_limiter in (1, 0.4, None, "on"):
            with self.assertRaisesRegex(ValueError, "hall_limiter should be"):
                self.simulation(hall_limiter=hall_limiter)

    def test_the_limiter_needs_a_constant_time_step(self):
        adaptive = dict(
            time_step={"mode": "adaptive", "cfl_wave": 0.5},
            time_step_nbr=None,
            final_time=1.0,
        )
        with self.assertRaisesRegex(ValueError, "needs a constant time step"):
            self.simulation(hall_limiter=True, **adaptive)
        self.simulation(density_floor=0.2, **adaptive)

    def test_need_the_hall_term(self):
        for option in (dict(density_floor=0.2), dict(hall_limiter=True)):
            with self.assertRaisesRegex(ValueError, "they need hall=True"):
                self.simulation(hall=False, **option)

    def test_refused_in_a_hybrid_run(self):
        for option in (dict(density_floor=0.2), dict(hall_limiter=True)):
            global_vars.sim = None
            with self.assertRaisesRegex(ValueError, "must be given to ElectronModel"):
                simulation.Simulation(
                    time_step=0.001, time_step_nbr=10, cells=40, dl=0.5, **option
                )


class TestCoupledSimulation(unittest.TestCase):
    """Deck checks of a run with MHD on level 0 and hybrid on level 1."""

    def setUp(self):
        global_vars.sim = None

    def tearDown(self):
        global_vars.sim = None

    @staticmethod
    def kwargs(**overrides):
        from pyphare.core.box import Box2D

        kwargs = dict(
            time_step=0.001,
            time_step_nbr=10,
            cells=(40, 40),
            dl=(0.5, 0.5),
            refinement_boxes={"L0": {"B0": Box2D(10, 29)}},
            max_mhd_level=1,
            model_options=["MHDModel", "HybridModel"],
            interp_order=1,
            smallest_patch_size=6,
            reconstruction="WENOZ",
            limiter="None",
            riemann="Rusanov",
            mhd_timestepper="TVDRK3",
            hall=True,
        )
        kwargs.update(overrides)
        return kwargs

    def simulation(self, **overrides):
        global_vars.sim = None
        return simulation.Simulation(**self.kwargs(**overrides))

    def test_valid_deck(self):
        sim = self.simulation()
        self.assertEqual(sim.model_options, ["MHDModel", "HybridModel"])
        self.assertEqual(sim.max_mhd_level, 1)

    def test_model_order(self):
        with self.assertRaisesRegex(ValueError, "model_options"):
            self.simulation(model_options=["HybridModel", "MHDModel"])
        with self.assertRaisesRegex(ValueError, "model_options"):
            self.simulation(model_options=["MHDModel", "MHDModel"])

    def test_max_mhd_level_range(self):
        for max_mhd_level in (0, 2):
            with self.assertRaisesRegex(ValueError, "max_mhd_level"):
                self.simulation(max_mhd_level=max_mhd_level)
        with self.assertRaisesRegex(ValueError, "max_mhd_level"):
            self.simulation(max_mhd_level=3)

    def test_gamma_must_match_particles(self):
        from pyphare.pharein.maxwellian_fluid_model import PARTICLE_ADIABATIC_INDEX

        self.simulation(gamma=PARTICLE_ADIABATIC_INDEX)
        for gamma in (1.4, 2.0, 1.6667):
            with self.assertRaisesRegex(ValueError, "gamma"):
                self.simulation(gamma=gamma)

    def test_smallest_patch_larger_than_widest_ghost_layer(self):
        # WENOZ needs 4 MHD ghosts, interp 1 two hybrid ghosts
        with self.assertRaisesRegex(ValueError, "smallest_patch_size"):
            self.simulation(smallest_patch_size=3)
        # interp 2 has 4 hybrid ghosts, Constant 2 MHD ghosts
        with self.assertRaisesRegex(ValueError, "smallest_patch_size"):
            self.simulation(
                interp_order=2, reconstruction="Constant", smallest_patch_size=4
            )
        self.simulation(
            interp_order=2, reconstruction="Constant", smallest_patch_size=5
        )

    def test_fixed_time_step(self):
        with self.assertRaisesRegex(ValueError, "fixed time_step"):
            self.simulation(
                time_step={"mode": "adaptive", "cfl_wave": 0.8},
                time_step_nbr=None,
                final_time=1.0,
            )

    def test_restart_options(self):
        sim = self.simulation(
            restart_options={
                "dir": "coupled_restarts",
                "mode": "overwrite",
                "timestamps": [0.005],
            }
        )
        self.assertEqual(sim.restart_options["mode"], "overwrite")
        self.assertEqual(list(sim.restart_options["timestamps"]), [0.005])

    def test_restart_keeps_the_models_on_their_levels(self):
        """the data of a level in a restart file is that of its model"""
        from pyphare.core.box import Box2D

        boxes = {"L0": {"B0": Box2D(10, 29)}, "L1": {"B0": Box2D(26, 53)}}
        wrote = self.simulation(refinement_boxes=boxes, max_mhd_level=1)
        self.assertTrue(
            self.simulation(refinement_boxes=boxes).is_restartable_compared_to(wrote)
        )
        self.assertFalse(
            self.simulation(
                refinement_boxes=boxes, max_mhd_level=2
            ).is_restartable_compared_to(wrote)
        )
        mhd_only = self.simulation(
            refinement_boxes=boxes, max_mhd_level=3, model_options=["MHDModel"]
        )
        self.assertFalse(mhd_only.is_restartable_compared_to(wrote))

    def test_restart_keeps_the_electron_temperature(self):
        """the MHD energy in a restart file holds the electron energy of its Te"""
        from pyphare.pharein.simulation import deserialize, serialize

        def deck(electrons=0.2, **kwargs):
            sim = self.simulation(hall=True, **kwargs)
            ph.ElectronModel(closure="isothermal", Te=electrons)
            return sim

        def file_of(**kwargs):  # what a restart file gives back
            return deserialize(serialize(deck(**kwargs)))

        def accepted(file, **kwargs):
            sim = deck(**kwargs)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                restartable = sim.is_restartable_compared_to(file)
            if not restartable:
                self.assertIn("Te current(", out.getvalue())
            return restartable

        on, off = file_of(), file_of(Te=0.0)
        self.assertEqual((on.Te, off.Te), (0.2, 0.0))
        self.assertTrue(accepted(on))
        self.assertTrue(accepted(on, Te=0.2))
        self.assertTrue(accepted(off, Te=0.0))
        self.assertFalse(accepted(on, electrons=0.3))
        self.assertFalse(accepted(on, Te=0.0))
        self.assertFalse(accepted(off))

        # written before the parameter existed: no electron energy in it
        older = file_of()
        del vars(older)["Te"]
        self.assertTrue(accepted(older, Te=0.0))
        self.assertFalse(accepted(older))  # the default does not switch it silently

    def test_diagnostics_format(self):
        self.simulation(diag_options={"format": "phareh5", "options": {"dir": "."}})
        with self.assertRaisesRegex(ValueError, "phareh5 diagnostics only"):
            self.simulation(
                diag_options={"format": "pharevtkhdf", "options": {"dir": "."}}
            )

    def test_populations(self):
        self.simulation()
        model = ph.MHDModel(protons={"charge": 1, "nbr_part_per_cell": 50})
        self.assertEqual(model.populations, ["protons"])
        self.assertEqual(model.model_dict["protons"]["fraction"], 1.0)

        self.simulation()
        model = ph.MHDModel(
            protons={"fraction": 0.75},
            heavy={"charge": 4, "mass": 4, "fraction": 0.25},
        )
        self.assertEqual(model.nbr_populations(), 2)

    def test_population_fractions_rejected(self):
        bad = [
            {"protons": {}, "alphas": {}},
            {"protons": {"fraction": 0.5}, "alphas": {}},
            {"protons": {"fraction": 0.5}, "alphas": {"fraction": 0.4}},
            {"protons": {"fraction": 0.0}, "alphas": {"fraction": 1.0}},
            {"protons": {"fraction": 1.5}},
        ]
        for populations in bad:
            self.simulation()
            with self.assertRaisesRegex(ValueError, "fraction"):
                ph.MHDModel(**populations)

        self.simulation()
        with self.assertRaisesRegex(ValueError, "population"):
            ph.MHDModel()

    def test_ideal_mhd_rejected(self):
        with self.assertRaisesRegex(ValueError, "needs the Hall term in MHD"):
            self.simulation(hall=False)
        kwargs = self.kwargs()
        del kwargs["hall"]  # the default: no Hall term
        with self.assertRaisesRegex(ValueError, "needs the Hall term in MHD"):
            simulation.Simulation(**kwargs)

    def test_what_only_one_model_supports_is_refused(self):
        refused = "a run with both models does not support"

        self.simulation()
        with self.assertRaisesRegex(ValueError, "planet"):
            ph.Planet(center=(10.0, 10.0), radius=2.0)
        source = {"rate": 0.1, "vth": 0.1, "weight": 0.01}
        with self.assertRaisesRegex(ValueError, f"{refused} an ion source"):
            ph.MHDModel(protons={"source": source})

        self.simulation()
        ph.MHDModel(protons={})
        ph.ElectronModel(closure="isothermal", Te=0.1, density_floor=0.02)

    @staticmethod
    def faces(directions, **face):
        face = face or {"type": "open"}
        return {f"{d}{side}": face for d in directions for side in ("lower", "upper")}

    def test_the_hybrid_boxes_stay_away_from_the_faces(self):
        """both sides of the check: the smallest distance, and one cell closer"""
        from pyphare.core.box import Box2D

        # interpolation order, reconstruction, second hybrid level, cells asked
        cases = [
            (1, "Constant", False, 2),
            (1, "WENOZ", False, 3),
            (2, "Constant", False, 3),
            (3, "WENOZ", False, 3),
            (1, "WENOZ", True, 3),
            (2, "WENOZ", True, 4),
            (3, "Constant", True, 4),
        ]
        for interp_order, reconstruction, second_level, asked in cases:

            def simulation(directions, lower, upper):
                boxes = {"L0": {"B0": [lower, upper]}}
                if second_level:
                    boxes["L1"] = {"B0": Box2D(30, 49)}
                return self.simulation(
                    interp_order=interp_order,
                    reconstruction=reconstruction,
                    refinement_boxes=boxes,
                    domain_boundaries=self.faces(directions),
                )

            near, far = asked, 39 - asked
            with self.subTest(interp_order=interp_order, reconstruction=reconstruction):
                sim = simulation("xy", (near, near), (far, far))
                self.assertEqual(list(sim.periodicities), [False, False])
                for lower, upper, face in (
                    ((near - 1, near), (far, far), "xlower"),
                    ((near, near - 1), (far, far), "ylower"),
                    ((near, near), (far + 1, far), "xupper"),
                    ((near, near), (far, far + 1), "yupper"),
                ):
                    refusal = f"{asked - 1} cells away from the {face} face.* {asked} cells"
                    with self.assertRaisesRegex(ValueError, refusal):
                        simulation("xy", lower, upper)
                # a periodic direction is not looked at
                simulation("x", (near, near - 1), (far, far + 1))
                with self.assertRaisesRegex(ValueError, "xlower"):
                    simulation("x", (near - 1, near), (far, far))

    def test_the_boxes_are_counted_in_cells_of_the_last_mhd_level(self):
        from pyphare.core.box import Box2D

        def simulation(lower):
            return self.simulation(
                refinement_boxes={"L0": {"B0": Box2D(0, 39)}, "L1": {"B0": Box2D(lower, 76)}},
                max_mhd_level=2,
                domain_boundaries=self.faces("xy"),
            )

        simulation(3)
        with self.assertRaisesRegex(ValueError, "of level 1 makes a hybrid level 2 cells"):
            simulation(2)

    def test_the_hybrid_boxes_stay_away_from_the_body(self):
        """both sides of the check: 3 cells around the box out of the body, or not"""
        body = dict(name="planet", shape="sphere", radius=2.0, density=1.0, pressure=1.0)
        kwargs = dict(
            refinement_boxes={"L0": {"B0": [(4, 14), (15, 25)]}},
            domain_boundaries=self.faces("xy"),
            dl=(0.5, 0.5),
        )

        def simulation(center):
            return self.simulation(**kwargs, inner_boundary=body | {"center": center})

        # the box and 3 cells around it end at x = 9.5, y = 14.5
        self.assertEqual(simulation((11.6, 10.0)).inner_boundary.radius, 2.0)
        simulation((9.5 + 1.5, 14.5 + 1.5))  # the corner is at 2.12
        for center in ((11.4, 10.0), (9.5 + 1.4, 14.5 + 1.4), (6.0, 10.0)):
            with self.subTest(center=center):
                with self.assertRaisesRegex(ValueError, "too close to the inner boundary 'planet'"):
                    simulation(center)

    def test_with_tagging_the_faces_are_checked_when_a_level_is_made(self):
        kwargs = self.kwargs(domain_boundaries=self.faces("xy"))
        del kwargs["refinement_boxes"]
        simulation.Simulation(**kwargs, refinement="tagging", max_nbr_levels=2)

    def test_the_faces_are_those_of_mhd(self):
        import warnings

        inflow = {
            "type": "super-magnetofast-inflow",
            "density": 1.0,
            "velocity": (4.0, 0.0, 0.0),
            "B": (0.5, 0.0, 0.0),
            "pressure": 1.0,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # nor the warning of the hybrid open faces
            self.simulation(
                domain_boundaries={"xlower": inflow, "xupper": {"type": "open"}}
            )
        wind = {
            "type": "super-magnetofast-hybrid-inflow",
            "B": (0.5, 0.0, 0.0),
            "velocity": (4.0, 0.0, 0.0),
            "populations": {"protons": {"density": 1.0, "vth": (0.3, 0.3, 0.3)}},
        }
        for face in ({"type": "reflective"}, wind):
            with self.assertRaisesRegex(ValueError, f"boundary type '{face['type']}'"):
                self.simulation(
                    domain_boundaries={"xlower": face, "xupper": {"type": "open"}}
                )
        layer = {"thickness": 2, "eta_max": 0.1}
        with self.assertRaisesRegex(ValueError, "no damping layer"):
            self.simulation(
                domain_boundaries=self.faces("x", type="open", damping_layer=layer)
            )

    def test_a_dipole_needs_faces_in_every_direction(self):
        dipole = dict(position=(10.0, 10.0), moment=(0.0, 1.0), radius=2.0)
        for directions in ("", "x", "y"):
            sim = self.simulation(domain_boundaries=self.faces(directions))
            with self.assertRaisesRegex(ValueError, "not periodic"):
                ph.DipoleExternalField(**dipole)
            self.assertIsNone(sim.external_field)
        sim = self.simulation(domain_boundaries=self.faces("xy"))
        self.assertIs(ph.DipoleExternalField(**dipole), sim.external_field)

    def test_the_mhd_hall_term_takes_the_density_of_the_electron_model(self):
        self.simulation()
        ph.ElectronModel(closure="isothermal")
        self.assertEqual(
            hall_density_in_dict(), {"density_floor": 0.05, "hall_limiter_coefficient": 0.0}
        )
        self.simulation()
        ph.ElectronModel(closure="isothermal", density_floor=0.02, hall_limiter=True)
        self.assertEqual(
            hall_density_in_dict(),
            {"density_floor": 0.02, "hall_limiter_coefficient": 4 * 0.001 / 0.5**2},
        )

    def test_the_density_of_the_hall_term_is_given_to_the_electron_model(self):
        for option in (dict(density_floor=0.02), dict(hall_limiter=True)):
            with self.assertRaisesRegex(ValueError, "must be given to ElectronModel"):
                self.simulation(**option)

    def test_external_field(self):
        """static, as in the hybrid model, and a dipole in a box without a periodic direction"""
        sim = self.simulation()
        with self.assertRaisesRegex(ValueError, "a dipole external field is not periodic"):
            ph.DipoleExternalField(position=(10.0, 10.0), moment=(0.0, 1.0), radius=2.0)
        with self.assertRaisesRegex(ValueError, "both models, must be static"):
            ph.UserDefinedExternalField(
                a0z=lambda x, y, t: y * (1 + t), da0z_dt=lambda x, y, t: y
            )
        self.assertIsNone(sim.external_field)

        B0 = ph.UserDefinedExternalField(a0z=lambda x, y: 0.3 * y)
        self.assertIs(sim.external_field, B0)

    def test_dissipation_check_counts_the_external_field_once(self):
        """bx, by, bz are the total field, b1x, b1y, b1z do not hold the external one"""
        from pyphare.pharein.hybrid_time_step import dissipation_number_range

        S = 2 * 4 / 0.5**2
        expected = 0.001 * 0.01 * S**2 * (5 / (1.0 + 0.1) + 1)  # |B| = 5
        for field in (dict(bx=3.0, by=4.0, bz=0.0), dict(b1x=1.0, b1y=4.0, b1z=0.0)):
            sim = self.simulation(hyper_resistivity=0.01, hyper_mode="spatial")
            ph.UserDefinedExternalField(a0z=lambda x, y: 2.0 * y)  # B0 = (2, 0, 0)
            ph.MHDModel(**field, protons={})
            np.testing.assert_allclose(
                dissipation_number_range(sim), expected, rtol=1e-9
            )

    def test_dissipation_check_reads_the_density_of_the_mhd_state(self):
        """the 'spatial' hyper-resistivity scales with |B| / (n + 0.1) + 1"""
        from pyphare.pharein.hybrid_time_step import dissipation_number_range

        sim = self.simulation(hyper_resistivity=0.01, hyper_mode="spatial")
        ph.MHDModel(
            density=lambda x, y: np.where(x < 10, 0.4, 1.9),
            bx=0.6,
            by=0.0,
            bz=0.8,
            protons={"fraction": 0.75},
            heavy={"charge": 4, "mass": 4, "fraction": 0.25},
        )
        S = 2 * 4 / 0.5**2
        expected = [0.001 * 0.01 * S**2 * (1 / (n + 0.1) + 1) for n in (1.9, 0.4)]
        np.testing.assert_allclose(dissipation_number_range(sim), expected, rtol=1e-12)

    def test_one_charge_per_unit_mass(self):
        # sum_s f_s q_s / sum_s f_s m_s = (0.75 + 0.25 * 2) / (0.75 + 0.25 * 4) != 1
        alphas = {"charge": 2, "mass": 4, "fraction": 0.25}
        self.simulation()
        with self.assertRaisesRegex(ValueError, "charge per unit mass"):
            ph.MHDModel(protons={"fraction": 0.75}, alphas=alphas)

        # = 1: one charge per unit mass
        self.simulation()
        ph.MHDModel(protons={"fraction": 0.75}, alphas={**alphas, "charge": 4})
        self.simulation()
        ph.MHDModel(protons={})

    def test_boundary_flux(self):
        from pyphare.pharein.initialize import mhd

        def in_dict(sim):
            ph.ElectronModel(closure="isothermal")
            dp = FakeDictPopulator()
            mhd._populate_algo(dp, sim)
            return dp.calls["simulation/algo/coupling/boundary_flux"]

        sim = self.simulation()
        self.assertEqual(sim.coupled_boundary_flux, "crossings")
        self.assertEqual(in_dict(sim), "crossings")
        for boundary_flux in ("moments", "crossings_mass", "crossings"):
            sim = self.simulation(coupled_boundary_flux=boundary_flux)
            self.assertEqual(in_dict(sim), boundary_flux)

        with self.assertRaisesRegex(ValueError, "coupled_boundary_flux"):
            self.simulation(coupled_boundary_flux="particles")
        with self.assertRaisesRegex(ValueError, "both models"):
            self.simulation(
                model_options=["MHDModel"],
                max_mhd_level=2,
                coupled_boundary_flux="crossings",
            )

    def test_the_electrons_of_the_mhd_levels(self):
        """Te of the Simulation: that of the ElectronModel, or 0 if asked for"""
        from pyphare.pharein.initialize import mhd

        for asked, given in ((None, 0.3), (0.0, 0.0), (0, 0.0), (0.3, 0.3)):
            sim = self.simulation(**({} if asked is None else {"Te": asked}))
            ph.ElectronModel(closure="isothermal", Te=0.3)
            dp = FakeDictPopulator()
            mhd._populate_algo(dp, sim)
            fv = "simulation/algo/fv_method/"
            self.assertEqual(dp.calls[fv + "electron_temperature"], given)
            self.assertFalse(dp.calls[fv + "electron_pressure_in_E"])

            self.assertIn("ION" if given else "TOTAL", mhd.coupled_pressure_message(sim))

        self.simulation(Te=0.2)
        with self.assertRaisesRegex(ValueError, "must be the Te"):
            ph.ElectronModel(closure="isothermal", Te=0.3)

        self.simulation()
        with self.assertRaisesRegex(ValueError, "'Te'"):
            ph.ElectronModel(closure="isothermal", Te=-0.3)

    def test_the_electrons_of_runs_with_one_model(self):
        """MHD alone has none unless asked for, whatever a hybrid run has"""
        alone = {"model_options": ["MHDModel"], "max_mhd_level": 2}
        self.assertEqual(self.simulation(**alone).Te, 0.0)
        self.assertEqual(self.simulation(Te=0.2, **alone).Te, 0.2)
        sim = self.simulation(model_options=["HybridModel"], max_mhd_level=0)
        ph.ElectronModel(closure="isothermal", Te=0.3)
        self.assertEqual(sim.Te, 0.0)

    def test_the_electrons_of_diagnostics_declared_before_them(self):
        """the files say the Te the run has"""
        from pyphare.pharein.initialize import general

        sim = self.simulation(diag_options={"format": "phareh5", "options": {"dir": "."}})
        ph.MHDDiagnostics(quantity="P", write_timestamps=[0.0])
        ph.ElectronModel(closure="isothermal", Te=0.3)
        general.populate_diagnostics(FakeDictPopulator(), sim, "")
        (diag,) = sim.diagnostics.values()
        self.assertEqual(diag.attributes["electron_temperature"], 0.3)

    def test_the_refinement_limiter_is_on_by_default(self):
        """and in no other run; "none" is allowed when asked for"""
        sim = self.simulation()
        self.assertEqual(sim.refinement_limiter, "mc_gate")
        self.assertIsNone(sim.refinement_limiter_param)
        sim = self.simulation(refinement_limiter_param=0.1)
        self.assertEqual(sim.refinement_limiter_param, 0.1)
        sim = self.simulation(refinement_limiter="none")
        self.assertEqual(sim.refinement_limiter, "none")
        sim = self.simulation(model_options=["MHDModel"], max_mhd_level=2)
        self.assertEqual(sim.refinement_limiter, "none")
        sim = self.simulation(model_options=["HybridModel"], max_mhd_level=0)
        self.assertEqual(sim.refinement_limiter, "none")

    def test_mhd_only_rejects_populations(self):
        self.simulation(model_options=["MHDModel"], max_mhd_level=2)
        with self.assertRaisesRegex(ValueError, "population"):
            ph.MHDModel(protons={})

    def test_populations_reach_the_dict(self):
        self.simulation()
        ph.MHDModel(
            protons={"fraction": 0.75, "nbr_part_per_cell": 50, "init": {"seed": 3}},
            heavy={"charge": 4, "mass": 4, "fraction": 0.25},
        )
        dp = FakeDictPopulator()
        hybrid._populate_populations(dp, global_vars.sim)

        pop0 = "simulation/ions/pop0/"
        pop1 = "simulation/ions/pop1/"
        self.assertEqual(dp.calls[pop0 + "name"], "protons")
        self.assertEqual(dp.calls[pop0 + "particle_initializer/fraction"], 0.75)
        self.assertEqual(dp.calls[pop0 + "particle_initializer/nbr_part_per_cell"], 50)
        self.assertEqual(dp.calls[pop1 + "name"], "heavy")
        self.assertEqual(dp.calls[pop1 + "mass"], 4)
        self.assertEqual(dp.calls[pop1 + "particle_initializer/charge"], 4)
        self.assertEqual(dp.calls[pop1 + "particle_initializer/fraction"], 0.25)


class FakeDictPopulator:
    def __init__(self):
        self.calls = {}

    def _record(self, path, value):
        assert path not in self.calls, f"duplicate path populated: {path}"
        self.calls[path] = value

    def __getattr__(self, name):
        if name in ("add_string", "add_int", "add_double", "add_bool"):
            return self._record
        if name.startswith("add_"):
            return lambda *args: None
        raise AttributeError(name)


class TestTaggingPopulateDict(unittest.TestCase):
    def test_gradient_scale_populate_dict(self):
        tag = tagging.resolve_tagging(
            refinement="tagging",
            tagging={
                "method": "gradient-scale",
                "quantities": {"rho": {"threshold": 0.2, "ref_magnitude": 0.05}},
            },
        )
        dp = FakeDictPopulator()
        tag.populate_dict(dp)

        base = "simulation/AMR/refinement/tagging/"
        self.assertEqual(dp.calls[base + "Q0/name"], "rho")
        self.assertEqual(dp.calls[base + "Q0/threshold"], 0.2)
        self.assertEqual(dp.calls[base + "Q0/ref_magnitude"], 0.05)
        self.assertNotIn(base + "Q0/reltol", dp.calls)

    def test_lohner_multi_quantity_populate_dict(self):
        tag = tagging.resolve_tagging(
            refinement="tagging",
            tagging={
                "method": "lohner-per-direction",
                "quantities": {
                    "B": {"threshold": 0.1, "reltol": 0.02, "ref_magnitude": 1e-20},
                    "rho": 0.4,
                },
            },
        )
        dp = FakeDictPopulator()
        tag.populate_dict(dp)

        base = "simulation/AMR/refinement/tagging/"
        self.assertEqual(dp.calls[base + "nbr_quantities"], 2)
        self.assertEqual(dp.calls[base + "Q0/name"], "B")
        self.assertEqual(dp.calls[base + "Q0/threshold"], 0.1)
        self.assertEqual(dp.calls[base + "Q1/name"], "rho")
        self.assertEqual(dp.calls[base + "Q1/threshold"], 0.4)
        self.assertEqual(dp.calls[base + "Q0/reltol"], 0.02)
        self.assertEqual(dp.calls[base + "Q0/ref_magnitude"], 1e-20)
        self.assertEqual(dp.calls[base + "Q1/reltol"], 0.01)
        self.assertEqual(dp.calls[base + "Q1/ref_magnitude"], 1e-8)
        self.assertFalse(any("params" in key for key in dp.calls))
        self.assertNotIn(base + "method", dp.calls)

    # ---- hybrid inflow: the normal B of the wind must match the initial B at the face ----
    # (decision of 2026-11-23: an error, as for the MHD inflow). The face keeps the normal B of
    # the initial state (divergence-free ghosts); a different B_n in the wind would be a jump.

    def _hybrid_inflow_sim(self, location="xlower", B=(0.5, 1.0, 0.0)):
        global_vars.sim = None
        opposite = location[0] + ("upper" if location.endswith("lower") else "lower")
        return simulation.Simulation(
            time_step=0.001,
            final_time=0.01,
            cells=(40, 20),
            dl=(0.1, 0.1),
            domain_boundaries={
                location: {
                    "type": "super-magnetofast-hybrid-inflow",
                    "velocity": 1.0,
                    "B": list(B),
                    "populations": {"protons": {"density": 1.0, "vth": [0.1] * 3}},
                },
                opposite: {"type": "open"},
            },
        )

    def _maxwellian(self, bx, by):
        from pyphare.pharein.maxwellian_fluid_model import MaxwellianFluidModel

        return MaxwellianFluidModel(bx=bx, by=by, protons={"nbr_part_per_cell": 10})

    def test_hybrid_inflow_consistent_normal_b_accepted(self):
        s = self._hybrid_inflow_sim()
        self._maxwellian(bx=lambda x, y: 0.5 + 0.1 * np.sin(np.pi * x / 4.0), by=lambda x, y: 1.0)
        self.assertIsNotNone(s.model)

    def test_hybrid_inflow_inconsistent_normal_b_rejected(self):
        self._hybrid_inflow_sim()
        with self.assertRaisesRegex(ValueError, "xlower"):
            self._maxwellian(bx=lambda x, y: 0.7 + 0 * x, by=lambda x, y: 1.0)

    def test_hybrid_inflow_normal_b_checked_along_the_whole_face(self):
        self._hybrid_inflow_sim()
        with self.assertRaises(ValueError):
            self._maxwellian(
                bx=lambda x, y: 0.5 + 0.01 * np.sin(2 * np.pi * y / 2.0), by=lambda x, y: 1.0
            )

    def test_hybrid_inflow_normal_b_checked_on_a_y_face(self):
        # on a y face the normal component is By
        self._hybrid_inflow_sim(location="yupper", B=(1.0, 0.3, 0.0))
        with self.assertRaisesRegex(ValueError, "yupper"):
            self._maxwellian(bx=lambda x, y: 1.0 + 0 * x, by=lambda x, y: 0.0 * x)
        global_vars.sim = None
        self._hybrid_inflow_sim(location="yupper", B=(1.0, 0.3, 0.0))
        self._maxwellian(bx=lambda x, y: 0.2 + 0 * x, by=lambda x, y: 0.3 + 0 * x)


    # ---- hybrid inflow: every wind population must exist in the model ----------------------
    # Checked in python when the model is declared (the Simulation and the model are both known),
    # so a typo stops the run before C++ starts, with the face and the model's populations named.

    def _two_face_sim(self, xlower_pops, xupper_pops):
        global_vars.sim = None

        def face(pops):
            return {
                "type": "super-magnetofast-hybrid-inflow",
                "velocity": 0.0,  # thermal source: both x faces may be inflow faces
                "B": [1.0, 0.0, 0.0],
                "populations": {name: {"density": 1.0, "vth": [0.1] * 3} for name in pops},
            }

        return simulation.Simulation(
            time_step=0.001,
            final_time=0.01,
            cells=(40, 20),
            dl=(0.1, 0.1),
            domain_boundaries={"xlower": face(xlower_pops), "xupper": face(xupper_pops)},
        )

    def _protons_and_alphas(self):
        from pyphare.pharein.maxwellian_fluid_model import MaxwellianFluidModel

        return MaxwellianFluidModel(
            bx=lambda x, y: 1.0 + 0 * x,
            protons={"nbr_part_per_cell": 10},
            alphas={"charge": 2, "mass": 4, "nbr_part_per_cell": 10},
        )

    def test_hybrid_inflow_wind_populations_exist(self):
        s = self._two_face_sim(["protons", "alphas"], ["protons"])
        self._protons_and_alphas()
        self.assertIsNotNone(s.model)

    def test_hybrid_inflow_typo_alone_rejected(self):
        self._two_face_sim(["protns"], ["protons"])
        with self.assertRaisesRegex(
            ValueError,
            r"xlower super-magnetofast-hybrid-inflow lists population 'protns', "
            r"which the model does not have "
            r"\(model populations: protons, alphas\)",
        ):
            self._protons_and_alphas()

    def test_hybrid_inflow_typo_among_valid_names_rejected(self):
        self._two_face_sim(["protons", "alphs"], ["protons"])
        with self.assertRaisesRegex(
            ValueError, r"xlower super-magnetofast-hybrid-inflow lists population 'alphs'"
        ):
            self._protons_and_alphas()

    def test_hybrid_inflow_every_face_checked(self):
        self._two_face_sim(["protons"], ["protons", "alpha"])
        with self.assertRaisesRegex(
            ValueError, r"xupper super-magnetofast-hybrid-inflow lists population 'alpha'"
        ):
            self._protons_and_alphas()



class RecordingPopulator:
    def __init__(self):
        self.written = {}

    def add_double(self, path, value):
        self.written[path] = float(value)

    def add_string(self, path, value):
        self.written[path] = str(value)

    def add_array_as_vector(self, path, value):
        self.written[path] = [float(v) for v in value]


class TestInnerBoundary(unittest.TestCase):
    def setUp(self):
        global_vars.sim = None

    def tearDown(self):
        global_vars.sim = None

    @staticmethod
    def body(**overrides):
        ib = {
            "name": "earth",
            "shape": "sphere",
            "center": (1.0, 2.0),
            "radius": 0.5,
            "condition_type": "fixed-state",
            "density": 3.0,
            "pressure": 0.25,
        }
        ib.update(overrides)
        return ib

    def simulation(self, **kwargs):
        return simulation.Simulation(
            time_step=0.001,
            time_step_nbr=10,
            cells=(20, 20),
            dl=(0.1, 0.1),
            model_options=["MHDModel"],
            max_mhd_level=1,
            reconstruction="WENOZ",
            limiter="None",
            riemann="Rusanov",
            mhd_timestepper="TVDRK3",
            **kwargs,
        )

    def test_inner_boundary_fixed_state_is_accepted(self):
        sim = self.simulation(inner_boundary=self.body())
        dp = RecordingPopulator()
        sim.inner_boundary.populate_dict(dp)
        base = "simulation/inner_boundary"
        self.assertEqual(dp.written[f"{base}/condition_type"], "fixed-state")
        self.assertEqual(dp.written[f"{base}/shape"], "sphere")
        self.assertEqual(dp.written[f"{base}/name"], "earth")
        self.assertEqual(dp.written[f"{base}/center"], [1.0, 2.0])
        self.assertEqual(dp.written[f"{base}/radius"], 0.5)
        self.assertEqual(dp.written[f"{base}/density"], 3.0)
        self.assertEqual(dp.written[f"{base}/pressure"], 0.25)

    def test_inner_boundary_fixed_density_is_accepted(self):
        ib = self.body(condition_type="fixed-density")
        del ib["pressure"]
        sim = self.simulation(inner_boundary=ib)
        dp = RecordingPopulator()
        sim.inner_boundary.populate_dict(dp)
        base = "simulation/inner_boundary"
        self.assertEqual(dp.written[f"{base}/condition_type"], "fixed-density")
        self.assertEqual(dp.written[f"{base}/density"], 3.0)
        self.assertNotIn(f"{base}/pressure", dp.written)

    def test_inner_boundary_field_aligned_is_accepted(self):
        sim = self.simulation(inner_boundary=self.body(condition_type="field-aligned"))
        dp = RecordingPopulator()
        sim.inner_boundary.populate_dict(dp)
        base = "simulation/inner_boundary"
        self.assertEqual(dp.written[f"{base}/condition_type"], "field-aligned")
        self.assertEqual(dp.written[f"{base}/density"], 3.0)
        self.assertEqual(dp.written[f"{base}/pressure"], 0.25)

    def test_inner_boundary_field_aligned_requires_pressure(self):
        ib = self.body(condition_type="field-aligned")
        del ib["pressure"]
        with self.assertRaisesRegex(ValueError, "pressure"):
            self.simulation(inner_boundary=ib)

    def test_inner_boundary_electric_field_antisymmetric_is_accepted(self):
        ib = self.body(condition_type="field-aligned", electric_field="antisymmetric")
        sim = self.simulation(inner_boundary=ib)
        dp = RecordingPopulator()
        sim.inner_boundary.populate_dict(dp)
        base = "simulation/inner_boundary"
        self.assertEqual(dp.written[f"{base}/electric_field"], "antisymmetric")

    def test_inner_boundary_electric_field_defaults_to_zero(self):
        sim = self.simulation(inner_boundary=self.body())
        dp = RecordingPopulator()
        sim.inner_boundary.populate_dict(dp)
        self.assertEqual(dp.written["simulation/inner_boundary/electric_field"], "zero")

    def test_inner_boundary_electric_field_rejects_unknown(self):
        with self.assertRaisesRegex(ValueError, "electric_field"):
            self.simulation(inner_boundary=self.body(electric_field="bogus"))

    def test_inner_boundary_parallel_velocity_flux_tube_is_accepted(self):
        ib = self.body(condition_type="field-aligned", parallel_velocity="flux-tube")
        sim = self.simulation(inner_boundary=ib)
        dp = RecordingPopulator()
        sim.inner_boundary.populate_dict(dp)
        base = "simulation/inner_boundary"
        self.assertEqual(dp.written[f"{base}/parallel_velocity"], "flux-tube")

    def test_inner_boundary_parallel_velocity_zero_normal_is_accepted(self):
        ib = self.body(condition_type="field-aligned", parallel_velocity="zero-normal")
        sim = self.simulation(inner_boundary=ib)
        dp = RecordingPopulator()
        sim.inner_boundary.populate_dict(dp)
        base = "simulation/inner_boundary"
        self.assertEqual(dp.written[f"{base}/parallel_velocity"], "zero-normal")

    def test_inner_boundary_parallel_velocity_zero_normal_rejects_antisymmetric(self):
        ib = self.body(
            condition_type="field-aligned",
            parallel_velocity="zero-normal",
            electric_field="antisymmetric",
        )
        with self.assertRaisesRegex(ValueError, "requires electric_field"):
            self.simulation(inner_boundary=ib)

    def test_inner_boundary_parallel_velocity_requires_field_aligned(self):
        with self.assertRaisesRegex(ValueError, "parallel_velocity"):
            self.simulation(inner_boundary=self.body(parallel_velocity="flux-tube"))

    def test_inner_boundary_parallel_velocity_rejects_unknown(self):
        ib = self.body(condition_type="field-aligned", parallel_velocity="bogus")
        with self.assertRaisesRegex(ValueError, "parallel_velocity"):
            self.simulation(inner_boundary=ib)

    def test_inner_boundary_fixed_density_rejects_pressure(self):
        with self.assertRaisesRegex(ValueError, "pressure"):
            self.simulation(inner_boundary=self.body(condition_type="fixed-density"))

    def test_inner_boundary_fixed_density_requires_density(self):
        ib = self.body(condition_type="fixed-density")
        del ib["pressure"]
        del ib["density"]
        with self.assertRaisesRegex(ValueError, "density"):
            self.simulation(inner_boundary=ib)

    def test_no_inner_boundary_by_default(self):
        self.assertIsNone(self.simulation().inner_boundary)

    def test_inner_boundary_rejects_plane(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            self.simulation(inner_boundary=self.body(shape="plane"))

    def test_inner_boundary_rejects_unknown_condition(self):
        with self.assertRaisesRegex(ValueError, "condition_type"):
            self.simulation(inner_boundary=self.body(condition_type="reflective"))

    def test_inner_boundary_requires_density_and_pressure(self):
        for key in ("density", "pressure"):
            ib = self.body()
            del ib[key]
            with self.assertRaisesRegex(ValueError, key):
                self.simulation(inner_boundary=ib)
            global_vars.sim = None

    def test_inner_boundary_rejects_non_positive_state(self):
        with self.assertRaisesRegex(ValueError, "density"):
            self.simulation(inner_boundary=self.body(density=0.0))

    def test_inner_boundary_center_must_match_dimension(self):
        with self.assertRaisesRegex(ValueError, "center"):
            self.simulation(inner_boundary=self.body(center=(1.0, 2.0, 3.0)))

    def test_inner_boundary_rejects_unknown_safe_state_key(self):
        with self.assertRaisesRegex(ValueError, "inactive_safe_state"):
            self.simulation(inner_boundary=self.body(inactive_safe_state={"B": 1.0}))

    def test_inner_boundary_safe_state_b1_broadcast(self):
        sim = self.simulation(
            inner_boundary=self.body(
                inactive_safe_state={
                    "B1": 2.0,
                    "density": 4.0,
                    "velocity": (1.0, 0.0, 0.5),
                }
            )
        )
        dp = RecordingPopulator()
        sim.inner_boundary.populate_dict(dp)
        base = "simulation/inner_boundary/inactive_safe_state"
        for c in "xyz":
            self.assertEqual(dp.written[f"{base}/B1/{c}"], 2.0)
        self.assertEqual(dp.written[f"{base}/density"], 4.0)
        self.assertEqual(dp.written[f"{base}/pressure"], 1.0)
        self.assertEqual(dp.written[f"{base}/velocity/x"], 1.0)
        self.assertEqual(dp.written[f"{base}/velocity/z"], 0.5)


class TestPositivityFloors(unittest.TestCase):
    def setUp(self):
        global_vars.sim = None

    def tearDown(self):
        global_vars.sim = None

    def simulation(self, **kwargs):
        return simulation.Simulation(
            time_step=0.001, time_step_nbr=10, cells=(20, 20), dl=(0.1, 0.1), **kwargs
        )

    def test_floors_default_to_zero(self):
        sim = self.simulation()
        self.assertEqual(sim.pressure_floor, 0.0)
        self.assertEqual(sim.mass_density_floor, 0.0)

    def test_floors_are_stored(self):
        sim = self.simulation(pressure_floor=1e-6, mass_density_floor=1e-2)
        self.assertEqual(sim.pressure_floor, 1e-6)
        self.assertEqual(sim.mass_density_floor, 1e-2)

    def test_an_inner_boundary_needs_mhd(self):
        body = dict(
            name="b", shape="sphere", center=(1.0, 1.0), radius=0.3, density=1.0, pressure=1.0
        )
        with self.assertRaisesRegex(ValueError, "inner_boundary needs the MHDModel"):
            self.simulation(inner_boundary=body)

    def test_negative_floor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "pressure_floor must be"):
            self.simulation(pressure_floor=-1.0)


if __name__ == "__main__":
    unittest.main()
