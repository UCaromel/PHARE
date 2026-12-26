from ..fully_kinetic import check_fully_kinetic
from .dict_populator import DictPopulator
from .hybrid import _populate_electromagnetic, _populate_populations


def populateDict(sim):
    """all species, electrons included, are populations of the MaxwellianFluidModel;
    there is no ElectronModel and no Ohm's law"""
    check_fully_kinetic(sim)
    dp = DictPopulator()

    dp.add_bool("simulation/fully_kinetic", True)
    dp.add_double("simulation/c_over_va", sim.c_over_va)
    dp.add_int("simulation/current_filter_passes", sim.current_filter_passes)

    if sim.ecsim is not None:
        path, options = "simulation/ecsim/", sim.ecsim
        dp.add_bool(path + "half_step_rotation", options["rotation"] == "half_step")
        dp.add_bool(path + "poison_ghosts", options["poison_ghosts"])
        for key in ("tolerance", "first_tolerance"):
            dp.add_double(path + key, options[key])
        for key in (
            "restart",
            "max_iterations",
            "shift_passes",
            "shift_iterations",
            "report_every",
        ):
            dp.add_int(path + key, options[key])

    _populate_populations(dp, sim)
    _populate_electromagnetic(dp, sim)
