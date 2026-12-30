"""The isothermal electron pressure term is a gradient: it must not create B, also at the
border of a refined level (issue #1654).

Uniform plasma at rest, uniform Bx, one refined box. Particle noise makes n differ between
the levels. Bz is compared in the uncovered coarse cells next to the box ("ring") and in the
other uncovered coarse cells ("far").
"""

import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare.core.box import Box2D
from pyphare.pharesee.hierarchy import hierarchy_from
from pyphare.simulator.simulator import Simulator

from tests.simulator import SimulatorTest

LO, HI = 10, 29
CELLS = 40
DT, NSTEPS = 0.001, 10
MAX_RATIO = 2.0  # about 1.1 without the defect, above 20 with it


def config(te, amr, diag_dir):
    ph.global_vars.sim = None
    sim = ph.Simulation(
        time_step=DT,
        time_step_nbr=NSTEPS,
        cells=(CELLS, CELLS),
        dl=(0.2, 0.2),
        refinement_boxes={"L0": {"B0": Box2D(LO, HI)}} if amr else {},
        diag_options={
            "format": "phareh5",
            "options": {"dir": diag_dir, "mode": "overwrite"},
        },
        hyper_resistivity=0.0,
        resistivity=0.0,
        strict=True,
    )

    def constant(value):
        return lambda x, y: value + 0.0 * x

    ph.MaxwellianFluidModel(
        bx=constant(1.0),
        by=constant(0.0),
        bz=constant(0.0),
        protons={
            "charge": 1,
            "mass": 1.0,
            "density": constant(1.0),
            **{f"vbulk{c}": constant(0.0) for c in "xyz"},
            **{f"vth{c}": constant(0.1) for c in "xyz"},
            "nbr_part_per_cell": 100,
            "init": {"seed": 1},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=te)
    ph.ElectromagDiagnostics(quantity="B", write_timestamps=[0.0, DT * NSTEPS])
    return sim


def ring_and_far_rms(diag_dir):
    time = DT * NSTEPS
    hier = hierarchy_from(h5_filename=f"{diag_dir}/EM_B.h5", times=time)
    bz = np.full((CELLS, CELLS), np.nan)
    for patch in hier.level(0, time).patches:
        lower, upper = patch.box.lower, patch.box.upper
        bz[lower[0] : upper[0] + 1, lower[1] : upper[1] + 1] = patch.patch_datas["Bz"][
            patch.box
        ]
    assert not np.isnan(bz).any()

    grown = np.zeros_like(bz, dtype=bool)
    grown[LO - 1 : HI + 2, LO - 1 : HI + 2] = True
    ring = grown.copy()
    ring[LO : HI + 1, LO : HI + 1] = False
    # corner cells share only a node with the box, no edge written by the reflux
    ring[[LO - 1, LO - 1, HI + 1, HI + 1], [LO - 1, HI + 1, LO - 1, HI + 1]] = False

    def rms(values):
        return np.sqrt(np.mean(values**2))

    return rms(bz[ring]), rms(bz[~grown])


class PressureTermAMRTest(SimulatorTest):
    def ratio(self, te, amr):
        diag_dir = f"phare_outputs/pressure_term_amr/te{te}_amr{int(amr)}"
        self.register_diag_dir_for_cleanup(diag_dir)
        Simulator(config(te, amr, diag_dir)).run().reset()
        ring, far = ring_and_far_rms(diag_dir)
        print(f"Te={te} amr={amr}: ring {ring:.3e} far {far:.3e} ratio {ring / far:.2f}")
        return ring / far

    def test_no_bz_at_the_level_border(self):
        self.assertLess(self.ratio(te=1.0, amr=True), MAX_RATIO)

    def test_controls(self):
        self.assertLess(self.ratio(te=0.0, amr=True), MAX_RATIO)
        self.assertLess(self.ratio(te=1.0, amr=False), MAX_RATIO)


if __name__ == "__main__":
    unittest.main()
