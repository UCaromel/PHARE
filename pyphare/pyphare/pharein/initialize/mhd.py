from pyphare import cpp

from ..simulation import is_coupled
from ..vector_potential import populate_magnetic_initializer
from .dict_populator import DictPopulator


def populateDict(sim):
    dp = DictPopulator()

    if is_coupled(sim.model_options):
        if sim.electrons is None:
            raise RuntimeError("Error - no electrons registered to this Simulation")
        cpp.print_rank0(coupled_pressure_message(sim))

    dp.add_int("simulation/AMR/max_mhd_level", sim.max_mhd_level)

    if sim.refinement == "tagging":
        dp.add_string(
            "simulation/AMR/refinement/tagging/mhd_method", sim.tagging.method
        )
        dp.add_int(
            "simulation/AMR/refinement/tagging/mhd_denoise",
            sim.tagging.denoise_for("mhd", sim.ndim),
        )

    _populate_algo(dp, sim)
    _populate_state(dp, sim)


def coupled_pressure_message(sim):
    """What the pressures of the deck of a run with both models are"""
    given = "p of MHDModel, pressure_floor and the pressure of an inflow face or inner_boundary"
    if sim.Te > 0:
        return (
            f"MHD and hybrid levels: isothermal electrons of Te = {sim.Te} on the MHD levels too."
            f" {given} are ION pressures. Simulation(Te=0) makes them total pressures"
        )
    return (
        "MHD and hybrid levels: the electrons are in the pressure of the MHD levels (Te = 0)."
        f" {given} are TOTAL pressures, ions and electrons"
    )


def _populate_algo(dp, sim):
    dp.add_double("simulation/algo/fv_method/resistivity", sim.eta)
    dp.add_double("simulation/algo/fv_method/hyper_resistivity", sim.nu)
    dp.add_double("simulation/algo/fv_method/heat_capacity_ratio", sim.gamma)
    dp.add_double("simulation/algo/fv_method/electron_temperature", sim.Te)
    if is_coupled(sim.model_options) or sim.inner_boundary is not None:
        # a gradient changes no B but where some edges lack it: at the borders of levels of the two
        # models, and next to a body, which sets E on its own edges
        dp.add_bool("simulation/algo/fv_method/electron_pressure_in_E", False)
    dp.add_enum_int("simulation/algo/fv_method/hyper_mode", "HyperMode", sim.hyper_mode)
    dp.add_enum_int(
        "simulation/algo/time_integrator_type",
        "TimeIntegratorType",
        sim.mhd_timestepper,
    )
    dp.add_bool("simulation/algo/fv_method/hall", sim.hall)
    _populate_hall_density(dp, sim)
    if is_coupled(sim.model_options):
        dp.add_string(
            "simulation/algo/coupling/boundary_flux", sim.coupled_boundary_flux
        )
    dp.add_double("simulation/algo/to_primitive/pressure_floor", sim.pressure_floor)
    dp.add_double("simulation/algo/to_primitive/density_floor", sim.mass_density_floor)
    dp.add_double("simulation/algo/to_primitive/heat_capacity_ratio", sim.gamma)
    dp.add_double("simulation/algo/to_primitive/electron_temperature", sim.Te)
    dp.add_double("simulation/algo/to_conservative/heat_capacity_ratio", sim.gamma)
    dp.add_double("simulation/algo/to_conservative/electron_temperature", sim.Te)
    dp.add_double("simulation/algo/constrained_transport/resistivity", sim.eta)
    dp.add_double("simulation/algo/constrained_transport/hyper_resistivity", sim.nu)
    dp.add_enum_int(
        "simulation/algo/constrained_transport/hyper_mode", "HyperMode", sim.hyper_mode
    )


def _populate_hall_density(dp, sim):
    # one electron fluid: the Hall term has the same density on the levels of both models
    owner = sim.electrons if is_coupled(sim.model_options) else sim
    if owner is None:
        raise RuntimeError("Error - no electrons registered to this Simulation")
    if owner.density_floor is not None:
        dp.add_double("simulation/algo/fv_method/density_floor", owner.density_floor)
    dp.add_double(
        "simulation/algo/fv_method/hall_limiter_coefficient",
        owner.hall_limiter_coefficient,
    )


def _populate_state(dp, sim):
    modelDict = sim.model.model_dict

    dp.add_string("simulation/mhd_state/name", "mhd_state")
    dp.add_double(
        "simulation/mhd_state/to_conservative_init/heat_capacity_ratio", sim.gamma
    )
    dp.add_double(
        "simulation/mhd_state/to_conservative_init/electron_temperature", sim.Te
    )

    dp.add_init_function(
        sim.ndim, "simulation/mhd_state/density/initializer", modelDict["density"]
    )

    velinit_path = "simulation/mhd_state/velocity/initializer/"
    for k in ["x", "y", "z"]:
        dp.add_init_function(
            sim.ndim, velinit_path + f"{k}_component", modelDict[f"v{k}"]
        )
    populate_magnetic_initializer(
        dp, sim.ndim, "simulation/mhd_state/magnetic/initializer/", modelDict
    )

    dp.add_bool("simulation/mhd_state/magnetic/total", modelDict["b_is_total"])

    dp.add_init_function(
        sim.ndim, "simulation/mhd_state/pressure/initializer", modelDict["p"]
    )
