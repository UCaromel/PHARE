#!/usr/bin/env python3
#
# MHD on level 0, hybrid on level 1, for test_mhd_hybrid_periodic_ghosts.cpp. Level 1 reaches the
# periodic borders: some of its boxes join across them, others stop one cell of level 0 before.
# PHARE_TEST_CASE: "one_direction", y is periodic, x has physical faces; "two_directions", both are
# periodic, and level 1 joins across the corner of the box, but for one of its four quarters.

import os

import numpy as np

import pyphare.pharein as ph
from pyphare.core.box import Box

case = os.environ.get("PHARE_TEST_CASE", "one_direction")
cells = (32, 32)
dl = (0.5, 0.5)
k = 2 * np.pi / 16.0
velocity = (4.0, 0.0, 0.0)
B = (0.5, 0.4, 0.3)

if case == "one_direction":
    boxes = [
        Box((4, 0), (11, 7)),
        Box((4, 24), (11, 31)),
        Box((18, 0), (25, 7)),
        Box((18, 24), (25, 30)),
    ]
    options = {
        "domain_boundaries": {
            "xlower": {
                "type": "super-magnetofast-inflow",
                "density": 1.0,
                "velocity": velocity,
                "B": B,
                "pressure": 0.9,  # of the ions, as below
            },
            "xupper": {"type": "open"},
        }
    }
else:
    boxes = [
        Box((0, 0), (7, 7)),
        Box((24, 0), (31, 7)),
        Box((0, 24), (7, 31)),
        Box((0, 12), (7, 19)),
        Box((24, 12), (30, 19)),
    ]
    options = {}

sim = ph.Simulation(
    time_step=0.001,
    time_step_nbr=1,
    cells=cells,
    dl=dl,
    refinement_boxes={"L0": [Box((12, 12), (19, 19))]},  # replaced below
    regrid="always",  # the test asks for a regrid
    max_mhd_level=1,
    model_options=["MHDModel", "HybridModel"],
    interp_order=3,
    smallest_patch_size=6,
    reconstruction="WENOZ",
    limiter="None",
    riemann="Rusanov",
    mhd_timestepper="TVDRK3",
    hall=True,
    refinement_limiter="mc_gate",
    **options,
)
# tagging makes levels that reach a periodic border, but boxes that do are refused as input
sim.refinement_boxes = {"L0": boxes}


# zero at the faces along x, varying across the border along y
def wave(x, y):
    return np.sin(k * x / 2) ** 2 * np.sin(k * (y + 1.0))


ph.MHDModel(
    density=lambda x, y: 1.0 + 0.2 * wave(x, y),
    vx=velocity[0],
    vy=velocity[1],
    vz=velocity[2],
    bx=B[0],
    by=B[1],
    bz=B[2],
    p=lambda x, y: 0.9 + 0.08 * wave(x, y),  # of the ions: 1 + 0.1 wave with the electrons
    protons={"nbr_part_per_cell": 10, "init": {"seed": 2026}},
)
ph.ElectronModel(closure="isothermal", Te=0.1)
