#!/usr/bin/env python3
#
# Particles of the first hybrid level cannot be made from an MHD cell with no mass or with less
# pressure than the electrons carry: the run stops, naming the level, the cell and the time.
# Each deck runs in its own process, a failed initialization leaves the hierarchy unusable.

import subprocess
import sys
import unittest

deck = """
import numpy as np
from pyphare.simulator.simulator import Simulator, startMPI
from tests.simulator import coupled_utils as cu
startMPI()
# the electrons in the pressure of the MHD level: it may be less than theirs
Simulator(cu.config(ppc=4, Te=0.0, {kwargs})).initialize()
"""


def run(kwargs):
    return subprocess.run(
        [sys.executable, "-c", deck.format(kwargs=kwargs)],
        capture_output=True,
        text=True,
        check=False,
    )


class CoupledSpawnErrorsTest(unittest.TestCase):
    def assertSpawnError(
        self, kwargs, message, where="MHD-hybrid particle spawn: level 1, cell"
    ):
        result = run(kwargs)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(where, result.stderr)
        self.assertIn(message, result.stderr)

    def test_negative_density(self):
        # rho < 0 in a band of the refined region
        self.assertSpawnError(
            "rho=lambda x, y: np.where(np.abs(x - 8) < 0.6, -0.5, 1.0), "
            "refinement_limiter='none'",
            "mass density rho =",
        )

    def test_pressure_below_electron_pressure(self):
        # P = 0.05 < Pe = n Te = 0.1
        self.assertSpawnError(
            "rho=lambda x, y: 1.0 + 0 * x, p=lambda x, y: 0.05 + 0 * x, "
            "refinement_limiter='none'",
            "ion pressure Pi = P - Pe =",
        )

    def test_coarse_cell_below_electron_pressure_with_a_limiter(self):
        # the ion pressure is refined from the coarse cells: the run names the coarse one
        self.assertSpawnError(
            "rho=lambda x, y: 1.0 + 0 * x, p=lambda x, y: 0.05 + 0 * x",
            "ion pressure Pi = P - Pe =",
            "in a coarse cell no ion can be made from, level 0, cell",
        )

    def test_coarse_cell_of_negative_density_with_a_limiter(self):
        self.assertSpawnError(
            "rho=lambda x, y: np.where(np.abs(x - 8) < 0.6, -0.5, 1.0)",
            "mass density rho =",
            "in a coarse cell no ion can be made from, level 0, cell",
        )

    def test_coarse_cells_no_ion_is_made_from(self):
        """level 1 is the level 0 cells 8 to 23. Its ions fill one fine cell beyond, in the coarse
        cell 7; its fields two coarse cells, 6 and 7. Pi < 0 in the cell 6 stops nothing, in the
        cell 7 it stops the run, even where the slope of Pi, -5.1, -0.05, 0.9 in the cells 6 to 8,
        would make its fine cell next to level 1 positive"""
        for p6, p7, stops in ((0.05, 1.0, False), (1.0, 0.05, True), (-5.0, 0.05, True)):
            p = (
                "lambda x, y: np.select([np.floor(x / 0.5) == 6, np.floor(x / 0.5) == 7], "
                f"[{p6}, {p7}], 1.0)"
            )
            kwargs = f"rho=lambda x, y: 1.0 + 0 * x, p={p}"
            with self.subTest(p6=p6, p7=p7):
                if stops:
                    self.assertSpawnError(
                        kwargs,
                        "ion pressure Pi = P - Pe =",
                        "in a coarse cell no ion can be made from, level 0, cell (7,",
                    )
                else:
                    result = run(kwargs)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
