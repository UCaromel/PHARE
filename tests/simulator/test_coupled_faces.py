#!/usr/bin/env python3
#
# MHD on level 0 with physical faces, hybrid on level 1:
# - a uniform wind entering at the lower x face and leaving at the open upper one goes through
#   level 1 unchanged within the noise of the particles, y periodic or open;
# - level 1 may be 3 cells of level 0 away from a face, not 2 (4 and 3 with a second hybrid level
#   at interpolation order 2): the messenger stops the run, on boxes that pharein did not see;
#   a tagged level never comes that close, nor to a body, whatever is tagged;
# - in the field of a dipole, with faces in every direction, a plasma at rest between open faces
#   stays at rest, and a run with a wind entering at the lower x face stays finite;
# - the MHD level may hold a body, 3 cells of level 0 or more away from level 1.
# A refused run has its own process, a failed initialization leaves the hierarchy unusable.

import subprocess
import sys
import unittest
from dataclasses import replace

import numpy as np

import pyphare.pharein as ph
from pyphare.core.box import Box
from pyphare.pharein import global_vars
from pyphare.simulator.simulator import Simulator, startMPI
from tests.simulator import coupled_utils as cu

# the pressures of this file are those of the ions: 1 with the electrons, of Te = 0.1
wind = {"density": 1.0, "velocity": (4.0, 0.0, 0.0), "B": (0.5, 0.4, 0.3), "pressure": 0.9}
inflow = {"type": "super-magnetofast-inflow", **wind}
is_open = {"type": "open"}
wind_faces = {"xlower": inflow, "xupper": is_open}
open_faces = {f"{d}{side}": is_open for d in "xy" for side in ("lower", "upper")}


def bump(x, y, x0, y0, amplitude=0.6, radius=1.5):
    r2 = ((x - x0) ** 2 + (y - y0) ** 2) / radius**2
    return amplitude * np.where(r2 < 1, (1 - r2) ** 3, 0.0)


def config(faces, state=wind, time_step_nbr=1, ppc=50, bz=None, dipole=None, **kwargs):
    global_vars.sim = None
    levels = {"refinement_boxes": {"L0": {"B0": Box((8, 8), (23, 15))}}}
    if "refinement" in kwargs:
        levels = {"max_nbr_levels": 2}
    sim = ph.Simulation(
        **{
            **dict(
                time_step=0.005,
                time_step_nbr=time_step_nbr,
                cells=(32, 24),
                dl=(0.5, 0.5),
                max_mhd_level=1,
                model_options=["MHDModel", "HybridModel"],
                interp_order=1,
                smallest_patch_size=6,
                reconstruction="WENOZ",
                limiter="None",
                riemann="Rusanov",
                mhd_timestepper="TVDRK3",
                hall=True,
                refinement_limiter="mc_gate",
                domain_boundaries=faces,
            ),
            **levels,
            **kwargs,
        }
    )
    if dipole is not None:
        ph.DipoleExternalField(**dipole)
    (vx, vy, vz), (b1x, b1y, b1z) = state["velocity"], state["B"]
    ph.MHDModel(
        density=state["density"],
        p=state["pressure"],
        vx=vx,
        vy=vy,
        vz=vz,
        b1x=b1x,
        b1y=b1y,
        b1z=b1z if bz is None else bz,
        protons={"nbr_part_per_cell": ppc, "init": {"seed": 2026}},
    )
    ph.ElectronModel(closure="isothermal", Te=0.1)
    return sim


def run_boxes(l0_box, l1_box=None, **kwargs):
    """initializes and advances a run with these boxes, which pharein does not check"""
    far = {"L0": {"B0": Box((8, 8), (23, 15))}}
    boxes = {"L0": [Box(*l0_box)]}
    if l1_box is not None:
        far["L1"] = {"B0": Box((20, 20), (31, 27))}
        boxes["L1"] = [Box(*l1_box)]
    sim = config(open_faces, ppc=10, refinement_boxes=far, **kwargs)
    sim.refinement_boxes = boxes
    Simulator(sim).run()


def body_at(x):
    return {
        "name": "planet",
        "shape": "sphere",
        "center": (x, 6.0),
        "radius": 2.0,
        "density": 1.0,
        "pressure": 0.9,
    }


def run_next_to_a_body(x):
    """level 1 and the 3 cells around it end at x = 9.5; pharein sees another body"""
    sim = config(
        open_faces,
        ppc=10,
        inner_boundary=body_at(12.0),
        refinement_boxes={"L0": {"B0": Box((4, 8), (15, 15))}},
    )
    sim.inner_boundary = replace(sim.inner_boundary, center=(x, 6.0))
    Simulator(sim).run()


def run_moving_level():
    """a bump of Bz, which level 1 follows, carried by the wind to the open face"""
    sim = config(
        wind_faces,
        time_step_nbr=150,
        ppc=10,
        bz=lambda x, y: wind["B"][2] + bump(x, y, 10.0, 6.0, amplitude=1.5),
        refinement="tagging",
        regrid="always",
        tagging_threshold=0.2,
    )
    Simulator(sim).run()


def outcome(call):
    result = subprocess.run(
        [sys.executable, "-c", f"from tests.simulator import test_coupled_faces as t; t.{call}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout + result.stderr


class CoupledFacesTest(unittest.TestCase):
    def setUp(self):
        startMPI()
        self.simulator = None

    def tearDown(self):
        if self.simulator is not None:
            self.simulator.reset()
        global_vars.sim = None

    def advance(self, sim, steps):
        self.simulator = Simulator(sim)
        self.simulator.initialize()
        for _ in range(steps):
            self.simulator.advance()
        return self.simulator.data_wrangler()

    def domain_values(self, dw, quantity):
        """of the cells, or the faces, of level 0"""
        g = [patch[quantity].ghosts for patch in cu.mhd_state(dw, 0)]
        values = [
            patch[quantity].data[n:-n, n:-n].ravel()
            for n, patch in zip(g, cu.mhd_state(dw, 0))
        ]
        return np.concatenate(values)

    def test_a_uniform_wind_goes_through(self):
        expected = {"rho": 1.0, "rhoVx": 4.0, "rhoVy": 0.0, "Bx": 0.5, "By": 0.4, "Bz": 0.3}
        for name, faces in (
            ("periodic y", wind_faces),
            ("open y", {**open_faces, **wind_faces}),
        ):
            with self.subTest(name):
                sim = config(
                    faces, time_step_nbr=20, refinement_boxes={"L0": [Box((3, 3), (28, 20))]}
                )
                dw = self.advance(sim, 20)
                self.assertEqual(dw.getNumberOfLevels(), 2)
                for quantity, value in expected.items():
                    values = self.domain_values(dw, quantity)
                    self.assertTrue(np.all(np.isfinite(values)))
                    # the noise of a mean over some 50 * 4 particles of thermal speed 1 is 0.07
                    self.assertLess(abs(np.mean(values) - value), 0.03, quantity)
                    self.assertLess(np.std(values), 0.15, quantity)
                self.simulator.reset()
                self.simulator = None

    def assertRuns(self, call):
        code, output = outcome(call)
        self.assertEqual(code, 0, output)

    def assertRefused(self, call, message):
        code, output = outcome(call)
        self.assertNotEqual(code, 0, output)
        self.assertRegex(output, message)

    def test_a_level_made_too_close_to_a_face_is_refused(self):
        self.assertRuns("run_boxes(((3, 3), (28, 20)))")
        for box, face in (
            ("((2, 3), (28, 20))", "xlower"),
            ("((3, 3), (29, 20))", "xupper"),
            ("((3, 2), (28, 20))", "ylower"),
            ("((3, 3), (28, 21))", "yupper"),
        ):
            with self.subTest(face):
                self.assertRefused(
                    f"run_boxes({box})",
                    f"comes to 2 cells of level 0 from the {face} face.*at least 3 cells",
                )

    def test_a_second_hybrid_level_reads_farther_at_order_2(self):
        # level 2 as close to the border of level 1 as the nesting allows
        options = "interp_order=2, nesting_buffer=1"
        self.assertRuns(f"run_boxes(((4, 4), (27, 19)), ((9, 9), (54, 38)), {options})")
        self.assertRefused(
            f"run_boxes(((3, 4), (27, 19)), ((9, 9), (54, 38)), {options})",
            "comes to 3 cells of level 0 from the xlower face.*at least 4 cells",
        )

    def test_a_level_that_moves_to_a_face_stops_before_it(self):
        self.assertRuns("run_moving_level()")

    def test_a_level_made_too_close_to_a_body_is_refused(self):
        self.assertRuns("run_next_to_a_body(11.6)")
        self.assertRefused("run_next_to_a_body(11.4)", "too close to the inner boundary planet")

    def test_the_floors_hold_after_the_step_is_redone(self):
        """level 0 redoes its step from the state saved before it: the floors, above the initial
        state here, must be in the state the step ends with, next to a body or not"""
        rest = {"density": 1.0, "velocity": (0.0, 0.0, 0.0), "B": (0.5, 0.4, 0.3), "pressure": 0.9}
        for name, body in (("no body", {}), ("body", {"inner_boundary": body_at(12.0)})):
            with self.subTest(name):
                sim = config(
                    open_faces,
                    state=rest,
                    time_step_nbr=2,
                    mass_density_floor=1.2,
                    refinement_boxes={"L0": {"B0": Box((4, 8), (15, 15))}},
                    **body,
                )
                dw = self.advance(sim, 2)
                self.assertEqual(dw.getNumberOfLevels(), 2)
                outside = [
                    values
                    for values in self.domain_values(dw, "rho")
                    if values != body.get("inner_boundary", {}).get("density")
                ]
                self.assertGreaterEqual(np.min(outside), 1.2 * (1 - 1e-12))
                self.simulator.reset()
                self.simulator = None

    def test_a_wind_on_a_body_downstream_of_the_hybrid_level(self):
        """the body stops the wind in the MHD level only: the hybrid level sees the uniform wind,
        faster than any wave, and the body keeps the plasma out of it"""
        sim = config(
            {**open_faces, **wind_faces},
            time_step_nbr=60,
            ppc=100,
            inner_boundary=body_at(12.0),
            refinement_boxes={"L0": {"B0": Box((4, 8), (15, 15))}},
        )
        dw = self.advance(sim, 60)
        self.assertEqual(dw.getNumberOfLevels(), 2)
        for quantity in ("rho", "rhoVx", "rhoVy", "Bx", "By", "Bz"):
            self.assertTrue(np.all(np.isfinite(self.domain_values(dw, quantity))), quantity)
        self.assertGreater(np.max(self.domain_values(dw, "rho")), 1.2)  # piles up at the body

    def test_a_dipole_in_a_box_with_faces_in_every_direction(self):
        """a plasma at rest between open faces; a wind entering at the lower x face, which the
        dipole deflects: finite only"""
        rest = {"density": 1.0, "velocity": (0.0, 0.0, 0.0), "B": (0.0, 0.0, 0.0), "pressure": 0.9}
        dipole = {"position": (8.06, 5.93), "moment": (3.0, -4.0), "radius": 1.0}
        for name, faces, state in (
            ("at rest", open_faces, rest),
            ("wind", {**open_faces, "xlower": inflow}, wind),
        ):
            with self.subTest(name):
                sim = config(faces, state=state, time_step_nbr=20, dipole=dipole, ppc=100)
                dw = self.advance(sim, 20)
                expected = {"rho": state["density"]}
                for c, v, b in zip("xyz", state["velocity"], state["B"]):
                    expected |= {"rhoV" + c: state["density"] * v, "B" + c: b}
                for quantity, value in expected.items():
                    values = self.domain_values(dw, quantity)
                    self.assertTrue(np.all(np.isfinite(values)), quantity)
                    if name == "at rest":
                        self.assertLess(abs(np.mean(values) - value), 0.03, quantity)
                        self.assertLess(np.std(values), 0.15, quantity)
                self.simulator.reset()
                self.simulator = None


if __name__ == "__main__":
    unittest.main()
