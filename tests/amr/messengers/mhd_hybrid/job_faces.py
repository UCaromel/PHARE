#!/usr/bin/env python3
#
# A uniform wind along x through a hybrid level 1, for test_mhd_hybrid_faces.cpp: inflow at the
# lower x face, open at the upper one, y periodic or open (environment variable PHARE_TEST_CASE,
# "periodic_y" or "open_y"). Level 1 is as close to the faces as it can be, 3 cells of level 0.

import os

import pyphare.pharein as ph
from pyphare.core.box import Box

cells = (24, 16)
density, pressure = 1.0, 0.9  # of the ions: 1 with the electrons
velocity = (4.0, 0.0, 0.0)
B = (0.5, 0.4, 0.3)

faces = {
    "xlower": {
        "type": "super-magnetofast-inflow",
        "density": density,
        "velocity": velocity,
        "B": B,
        "pressure": pressure,
    },
    "xupper": {"type": "open"},
}
if os.environ.get("PHARE_TEST_CASE", "periodic_y") == "open_y":
    faces |= {"ylower": {"type": "open"}, "yupper": {"type": "open"}}

ph.Simulation(
    time_step=0.005,
    time_step_nbr=20,
    cells=cells,
    dl=(0.5, 0.5),
    refinement_boxes={"L0": {"B0": Box((3, 3), (20, 12))}},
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
)
ph.MHDModel(
    density=density,
    vx=velocity[0],
    vy=velocity[1],
    vz=velocity[2],
    bx=B[0],
    by=B[1],
    bz=B[2],
    p=pressure,
    protons={"nbr_part_per_cell": 50, "init": {"seed": 2026}},
)
ph.ElectronModel(closure="isothermal", Te=0.1)
