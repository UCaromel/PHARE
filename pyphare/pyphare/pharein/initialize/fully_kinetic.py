from ..fully_kinetic import check_fully_kinetic
from .dict_populator import DictPopulator
from .hybrid import (
    _populate_electromagnetic,
    _populate_populations,
    populate_tagging,
)


def populateDict(sim):
    """all species, electrons included, are populations of the MaxwellianFluidModel;
    there is no ElectronModel and no Ohm's law"""
    check_fully_kinetic(sim)
    dp = DictPopulator()

    populate_tagging(dp, sim)
    dp.add_bool("simulation/fully_kinetic", True)
    dp.add_double("simulation/c_over_va", sim.c_over_va)
    dp.add_int("simulation/current_filter_passes", sim.current_filter_passes)

    if sim.ecsim is not None:
        path, options = "simulation/ecsim/", sim.ecsim
        dp.add_bool(path + "half_step_rotation", options["rotation"] == "half_step")
        dp.add_string(path + "filter", options["filter"])
        poison = options["poison_ghosts"]
        dp.add_int(path + "poison_ghosts", -1 if poison is None else poison)
        dp.add_bool(path + "composite", options["composite"])
        for key in ("filter_blend", "tolerance", "first_tolerance"):
            dp.add_double(path + key, options[key])
        for key in (
            "restart",
            "max_iterations",
            "shift_passes",
            "shift_iterations",
            "report_every",
            "filter_bridge",
        ):
            dp.add_int(path + key, options[key])

    _populate_populations(dp, sim)
    _populate_electromagnetic(dp, sim)
    if "ex" in sim.model.model_dict:
        for k in "xyz":
            dp.add_init_function(
                sim.ndim,
                f"simulation/electromag/electric/initializer/{k}_component",
                sim.model.model_dict[f"e{k}"],
            )
