"""
Simulator of a FullyKineticModel whose refinement boxes change at given steps, see
tests/simulator/scheduled_boxes.

SAMRAI regrids every two steps for this model: the steps of the schedule must be even.
"""

import importlib

from pyphare import cpp
from pyphare.simulator.simulator import Simulator


def scheduled_simulator(sim, schedule):
    """schedule: {step: {level the boxes are drawn on: [(lower, upper), ..]}}, from step 0, lower and
    upper cells included. No box on a level: no finer level. At the start all the levels of
    `refinement_boxes`, which only gives their number, must have some."""
    assert min(schedule) == 0 and all(step % 2 == 0 for step in schedule)
    assert len(schedule[0]) == sim.max_nbr_levels - 1

    simulator_id = cpp.simulator_id(sim)
    lib = importlib.import_module(f"pybindlibs.scheduled_boxes_{simulator_id}")
    lib.set_schedule(
        {
            step: {
                ilvl: [[list(lower), list(upper)] for lower, upper in boxes]
                for ilvl, boxes in levels.items()
                if boxes
            }
            for step, levels in schedule.items()
        }
    )
    cpp._libs[f"pybindlibs.cpp_{simulator_id}"] = lib
    return Simulator(sim)
