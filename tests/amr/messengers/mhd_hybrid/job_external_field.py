#!/usr/bin/env python3
#
# MHD on level 0, hybrid on level 1 over a fixed box, a uniform plasma. test_mhd_hybrid_external_field.cpp
# gives the velocity, the magnetic field, the external field and the boundary flux of each case.

import pyphare.pharein as ph
from pyphare.core.box import Box2D

ph.Simulation(
    time_step=0.005,
    time_step_nbr=4,
    cells=(32, 32),
    dl=(0.5, 0.5),
    refinement_boxes={"L0": {"B0": Box2D(8, 23)}},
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

ph.MHDModel(
    density=lambda x, y: 1.0 + 0 * x,
    vx=lambda x, y: 0 * x,
    vy=lambda x, y: 0 * x,
    vz=lambda x, y: 0 * x,
    b1x=lambda x, y: 0 * x,
    b1y=lambda x, y: 0 * x,
    b1z=lambda x, y: 0 * x,
    p=lambda x, y: 1.0 + 0 * x,  # of the ions: 1.2 with the electrons
    protons={
        "mass": 1.0,
        "charge": 1.0,
        "fraction": 0.8,
        "nbr_part_per_cell": 100,
        "init": {"seed": 2026},
    },
    alphas={
        "mass": 4.0,
        "charge": 4.0,  # with the Hall term in MHD: one charge per unit mass (pharein)
        "fraction": 0.2,
        "nbr_part_per_cell": 100,
        "init": {"seed": 2027},
    },
)
ph.ElectronModel(closure="isothermal", Te=0.2)
