#!/usr/bin/env python3
#
# The levels of job_three_levels.py.in with a refinement limiter, and a state with jumps of one
# coarse cell: a band along x, whose edges cross the borders of levels 1 and 2.

import numpy as np

import pyphare.pharein as ph
from pyphare.core.box import Box, Box2D

cells = (32, 32)
dl = (0.5, 0.5)


def band(inside, outside):
    return lambda x, y: np.where(np.abs(y - 8.0) < 2.1, inside, outside) + 0.0 * x


ph.Simulation(
    time_step=0.001,
    time_step_nbr=2,
    cells=cells,
    dl=dl,
    refinement_boxes={
        "L0": {"B0": Box2D(8, 23)},
        "L1": {"B0": Box((17, 17), (30, 30)), "B1": Box((31, 17), (46, 30))},
    },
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
)

ph.MHDModel(
    density=band(1.0, 0.5),
    vx=band(0.3, -0.3),
    vy=band(-0.1, 0.1),
    vz=band(0.2, 0.0),
    bx=band(1.0, 0.6),
    by=lambda x, y: 0.0 * x,
    bz=band(0.5, 0.0),
    p=band(0.9, 0.55),  # of the ions: 1 and 0.6 with the electrons
    protons={
        "mass": 1.0,
        "nbr_part_per_cell": 20,
        "init": {"seed": 2026},
    },
)
ph.ElectronModel(closure="isothermal", Te=0.1)
