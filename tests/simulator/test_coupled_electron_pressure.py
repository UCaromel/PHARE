#!/usr/bin/env python3
#
# Isothermal electrons apart in the energy of the MHD levels of a run with both models:
# Simulation(Te=...) equal to the Te of the ElectronModel. The pressure of the MHD state is then that
# of the ions, which the spawn takes as it is. The electron pressure term of Ohm's law is a gradient,
# so it may change no B1: at the border of level 1 only if the E handed back to level 0 is without it,
# as the E of level 0 is.

import unittest

import numpy as np

from pyphare.pharein import global_vars
from pyphare.simulator.simulator import Simulator, startMPI
from tests.simulator import coupled_utils as cu


def electron_energy(rho):
    return cu.Te * rho * np.log(rho)


class CoupledElectronPressureTest(unittest.TestCase):
    def setUp(self):
        startMPI()
        self.simulator = None

    def tearDown(self):
        if self.simulator is not None:
            self.simulator.reset()

    def initialized(self, sim):
        self.simulator = Simulator(sim)
        self.simulator.initialize()
        return self.simulator.data_wrangler()

    def ion_pressure(self, patch, i, j):
        """from Etot1, the electron energy taken out (cell_state takes Te n from a whole pressure)"""
        rho = patch["rho"].at(i, j)
        n, _, Pi, _ = cu.cell_state(patch, i, j, self.pops)
        return Pi + cu.Te * rho - (cu.gamma - 1) * electron_energy(rho)

    def test_the_pressure_is_that_of_the_ions(self):
        """p of the deck on level 0, and in the particles of level 1"""
        ppc = 100
        dw = self.initialized(cu.config(ppc=ppc, Te=cu.Te))
        self.pops = cu.populations(ppc)
        (coarse,) = cu.mhd_state(dw, 0)
        for i in range(32):
            for j in range(32):
                x, y = (i + 0.5) * cu.dl[0], (j + 0.5) * cu.dl[1]
                self.assertAlmostEqual(
                    self.ion_pressure(coarse, i, j), cu.pressure(x, y), delta=1e-13
                )

        particles = dw.getPatchLevel(1).getParticles()
        by_pop = {
            name: cu.particles_by_cell(particles[name]["domain"]) for name in self.pops
        }
        z = []
        for patch in cu.mhd_state(dw, 1):
            for i in patch["rho"].amr_range(0, 0):
                for j in patch["rho"].amr_range(1, 0):
                    n, V, _, _ = cu.cell_state(patch, i, j, self.pops)
                    Pi = self.ion_pressure(patch, i, j)
                    pressure, variance = 0.0, 0.0
                    for name, pop in self.pops.items():
                        w, v, _ = by_pop[name][(i, j)]
                        pressure += pop["mass"] * (w @ ((v - V) ** 2).sum(axis=1)) / 3
                        variance += (pop["fraction"] * Pi) ** 2 * (2 / 3) / ppc
                    z.append((pressure - Pi) / np.sqrt(variance))
        z = np.array(z)
        self.assertLess(abs(z.mean()), 5 / np.sqrt(z.size))
        self.assertAlmostEqual(z.std(), 1.0, delta=0.1)

    def B1z_beside_level_1(self, mhd_Te, steps):
        """the largest |B1z| of level 0 in the cells that touch level 1 from outside, for a density
        that varies along the border, at rest, without a magnetic field"""
        global_vars.sim = None
        k = 2 * np.pi / cu.domain[1]
        total = 0.8

        def n(x, y):
            return 1 + 0.2 * np.sin(k * y) + 0 * x

        zero = lambda x, y: 0 * x  # noqa: E731
        ion_pressure = lambda x, y: total - cu.Te * n(x, y)  # noqa: E731
        sim = cu.config(
            ppc=50,
            Te=mhd_Te,
            rho=n,
            p=ion_pressure if mhd_Te else lambda x, y: total + 0 * x,
            time_step_nbr=steps,
            profiles={q: zero for q in ("vx", "vy", "vz", "bx", "by", "bz")},
        )
        dw = self.initialized(sim)
        for _ in range(steps):
            self.simulator.advance()
        (coarse,) = cu.mhd_state(dw, 0)
        beside = [
            abs(coarse["Bz"].at(i, j)) for i in (7, 24) for j in range(8, 24)
        ]
        self.simulator.reset()
        self.simulator = None
        # Te d_y ln(n) t / dx, what the term of one side makes; time step of cu.config
        one_side = cu.Te * 0.2 * k * steps * 0.001 / cu.dl[0]
        return max(beside) / one_side

    def test_the_pressure_term_makes_no_field_at_the_border(self):
        steps = 10
        apart = self.B1z_beside_level_1(cu.Te, steps)
        together = self.B1z_beside_level_1(0.0, steps)
        print(f"B1z beside level 1 / one-sided term: apart {apart:.3e}, together {together:.3e}")
        self.assertGreater(together, 0.5)
        self.assertLess(apart, 1e-10)


if __name__ == "__main__":
    unittest.main()
