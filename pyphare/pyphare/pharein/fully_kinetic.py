"""
Setup checks of a FullyKineticModel simulation, in PHARE units (B0, n0, V_A, d_i, 1/Omega_ci):
the plasma frequency of a species is omega_p = (c/V_A) |q| sqrt(n/m), its cyclotron frequency
Omega_c = |q| B / m and its Debye length v_th / omega_p.

Errors are setups the scheme cannot run (unstable, or without a solution for E), warnings are
setups it runs inaccurately, errors as well with Simulation(strict=True). The limits on the light
CFL, the plasma period and the Debye length are those of the explicit scheme only: ECsim has none.
"""

import warnings

import numpy as np

accurate_plasma_period = 0.2
accurate_cyclotron_period = 0.3
max_dx_over_debye = 3.0
# the pusher is not relativistic
max_speed_over_light = 0.3
net_charge_tolerance = 1e-6

ecsim_filters = ("two_pass", "binomial", "none")

ecsim_defaults = {
    "rotation": "half_step",
    "filter": "two_pass",
    "filter_blend": 0.05,
    "filter_bridge": 0,
    "tolerance": 1e-8,
    "first_tolerance": 1e-3,
    "restart": 60,
    "max_iterations": 1000,
    "shift_passes": 1,
    "shift_iterations": 3,
    "report_every": 0,
    "poison_ghosts": None,
    "composite": False,
}


def check_ecsim_options(ecsim, model_options, interp_order):
    """None: explicit scheme. Else the options, defaults added"""
    if ecsim is None or ecsim is False:
        return None
    if "FullyKineticModel" not in model_options:
        raise ValueError("Error: ecsim is only used by FullyKineticModel")
    if interp_order != 1:
        raise ValueError("Error: ecsim needs interp_order=1")

    given = {} if ecsim is True else dict(ecsim)
    unknown = set(given) - set(ecsim_defaults)
    if unknown:
        raise ValueError(f"Error: unknown ecsim options {sorted(unknown)}")
    options = {**ecsim_defaults, **given}

    if options["rotation"] not in ("half_step", "start"):
        raise ValueError("Error: ecsim rotation must be 'half_step' or 'start'")
    if options["filter"] not in ecsim_filters:
        raise ValueError(f"Error: ecsim filter must be one of {ecsim_filters}")
    if not 0 <= options["filter_blend"] < 1:
        raise ValueError("Error: ecsim filter_blend must be in [0, 1)")
    for key in ("tolerance", "first_tolerance"):
        if not 0 < options[key] < 1:
            raise ValueError(f"Error: ecsim {key} must be between 0 and 1")
    for key, least in {
        "restart": 1,
        "max_iterations": 1,
        "shift_passes": 0,
        "shift_iterations": 1,
        "report_every": 0,
        "filter_bridge": 0,
        "poison_ghosts": 0,
    }.items():
        value = options[key]
        if key == "poison_ghosts" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise ValueError(f"Error: ecsim {key} must be an integer >= {least}")
    if options["filter_bridge"] > 0 and options["filter"] == "none":
        raise ValueError("Error: ecsim filter_bridge needs a filter")
    if not isinstance(options["composite"], bool):
        raise ValueError("Error: ecsim composite must be True or False")
    return options


# coarse cells between a refined patch and the border of the coarser level (CompositeLevels)
refined_nesting = 4


def check_fully_kinetic_simulation(**kwargs):
    """checks needing only the Simulation arguments, raised at its construction"""
    if kwargs["time_stepper"].mode != "constant":
        raise ValueError(
            "Error: FullyKineticModel needs a constant time step, E is staggered by dt/2"
        )

    dt = kwargs["time_stepper"].time_step
    dl = np.asarray(kwargs["dl"])
    c = kwargs["c_over_va"]
    light = c * dt * np.sqrt(np.sum(1.0 / dl**2))
    if light >= 1 and kwargs["ecsim"] is None:
        raise ValueError(
            f"Error: FullyKineticModel light CFL c dt sqrt(sum 1/dx^2) = {light:.3f} >= 1"
        )

    if kwargs["max_nbr_levels"] != 1 and kwargs["ecsim"] is None:
        raise ValueError("Error: FullyKineticModel needs ecsim to have several levels")
    if (
        kwargs["max_nbr_levels"] > 2
        and np.min(kwargs["nesting_buffer"]) < refined_nesting
    ):
        raise ValueError(
            f"Error: FullyKineticModel needs nesting_buffer={refined_nesting} with more than"
            " two levels"
        )

    if kwargs["max_nbr_levels"] > 1 and np.ptp(dl) > 1e-12 * dl.max():
        # the fills of E on coarse edges next to a border assume it (border_maps.hpp)
        raise ValueError(
            f"Error: FullyKineticModel needs equal cells in all directions with several levels,"
            f" got dl = {dl.tolist()}"
        )

    if kwargs["refinement"] == "tagging" and kwargs["max_nbr_levels"] > 1:
        # between two regrid offers, light goes 2 c dt and an electron 2 of the finest cells at
        # most: they must not cross the buffer around the finest level, in cells twice as large
        finest = dl.min() / 2 ** (kwargs["max_nbr_levels"] - 1)
        least = max(1, int(np.ceil(c * dt / finest - 1e-9)))
        if kwargs["tag_buffer"] < least:
            raise ValueError(
                f"Error: FullyKineticModel needs tag_buffer >= {least}: light crosses"
                f" {c * dt / finest:.2f} finest cells per step"
            )

    if kwargs["ecsim"] is not None and kwargs["max_nbr_levels"] > 1:
        # one path, whatever the number of levels at a given time
        kwargs["ecsim"]["composite"] = True

    if kwargs["restart_options"] is not None:
        raise ValueError("Error: FullyKineticModel does not support restarts yet")


def _cell_centers(sim):
    axes = [(np.arange(n) + 0.5) * d for n, d in zip(sim.cells, sim.dl)]
    return np.meshgrid(*axes, indexing="ij")


def check_no_charge_noise(pops, density):
    """The ECsim shift moves the electrons until Gauss's law holds with E^0 = 0: loaded away from the
    ions, they would be moved on top of them at the first step, and heated. The charges of the
    populations loaded at the same positions must cancel."""
    groups = {}
    for name, pop in pops.items():
        seed = (pop.get("init") or {}).get("position_seed")
        if seed is None:
            raise ValueError(
                f"Error: population {name} needs an init position_seed, shared with populations"
                " of the opposite charge: ecsim starts without charge density"
            )
        key = (seed, pop["nbrParticlesPerCell"])
        groups[key] = groups.get(key, 0.0) + pop["charge"] * density[name]
    for (seed, ppc), charge in groups.items():
        if np.abs(charge).max() > net_charge_tolerance:
            raise ValueError(
                f"Error: the charges of the populations with position_seed {seed} and {ppc}"
                " particles per cell do not cancel: ecsim starts without charge density"
            )


def check_fully_kinetic(sim):
    """checks needing the populations, done before the C++ dictionary is filled"""
    if sim.load_balancer is not None:
        raise ValueError("Error: FullyKineticModel does not support load balancing yet")
    if sim.external_field is not None:
        raise ValueError("Error: FullyKineticModel does not support external fields")

    model = sim.model
    coords = _cell_centers(sim)
    directions = "xyz"[: sim.ndim]
    dt = sim.time_stepper.time_step
    c = sim.c_over_va
    dl = np.asarray(sim.dl)

    def sample(fn):
        return np.asarray(fn(*coords), dtype=float) * np.ones_like(coords[0])

    B = np.sqrt(sum(sample(model.model_dict[f"b{k}"]) ** 2 for k in "xyz"))
    pops = {name: model.model_dict[name] for name in model.populations}
    for name, pop in pops.items():
        if pop["charge"] == 0 or pop["mass"] <= 0:
            raise ValueError(
                f"Error: population {name} needs a non zero charge and a positive mass"
            )

    density = {name: sample(pop["density"]) for name, pop in pops.items()}
    vbulk = {
        name: {k: sample(pop[f"v{k}"]) for k in "xyz"} for name, pop in pops.items()
    }
    vth = {
        name: {k: sample(pop[f"vth{k}"]) for k in "xyz"} for name, pop in pops.items()
    }

    if all(np.all(n == 0) for n in density.values()):
        return  # vacuum
    # E starts at zero, so the Gauss residual div E - c^2 rho stays at -c^2 rho(t=0): a charge
    # density present at t=0 is invisible to the fields, a frozen neutralizing background.
    # Until E^0 can be initialized (Poisson), refuse a local charge separation.
    charge_density = sum(pop["charge"] * density[name] for name, pop in pops.items())
    abs_charge_density = sum(
        abs(pop["charge"]) * density[name] for name, pop in pops.items()
    )
    separation = np.abs(charge_density).max() / abs_charge_density.max()
    if separation > net_charge_tolerance:
        raise ValueError(
            f"Error: charge density {separation:.3g} (relative): E^0 = 0, an initial charge"
            " density would act as a frozen background"
        )

    if sim.ecsim is not None and sim.ecsim["shift_passes"] > 0:
        check_no_charge_noise(pops, density)

    def plasma_frequency2(name):
        pop = pops[name]
        return c**2 * pop["charge"] ** 2 * density[name] / pop["mass"]

    # Yee + leapfrog in a cold plasma: sin^2(w dt / 2) = (w_p dt / 2)^2 + c^2 dt^2 sum k_grid^2,
    # with the total plasma frequency
    w_p = np.sqrt(sum(plasma_frequency2(name) for name in pops)).max()
    stability = (w_p * dt / 2) ** 2 + (c * dt) ** 2 * np.sum(1.0 / dl**2)
    if stability >= 1 and sim.ecsim is None:
        raise ValueError(
            f"Error: (w_p dt / 2)^2 + c^2 dt^2 sum 1/dx^2 = {stability:.3f} >= 1,"
            " the leapfrog is unstable"
        )

    problems = []
    if w_p * dt > accurate_plasma_period and sim.ecsim is None:
        problems.append(f"total plasma frequency times dt = {w_p * dt:.3f}")

    nbr_cells = np.prod(sim.cells)
    # a particle may cross one cell of its level per step
    finest_dl = dl / 2 ** (sim.max_nbr_levels - 1)
    for name, pop in pops.items():
        omega_c = abs(pop["charge"]) * B.max() / pop["mass"]
        if omega_c * dt > accurate_cyclotron_period:
            problems.append(f"{name} cyclotron frequency times dt = {omega_c * dt:.3f}")

        # the displacement guard stops the run if a particle crosses a cell in a step;
        # the largest of N gaussian samples is about sqrt(2 ln N) thermal velocities
        tail = np.sqrt(2 * np.log(nbr_cells * pop["nbrParticlesPerCell"])) + 1
        for d, k in enumerate(directions):
            bulk = np.abs(vbulk[name][k]).max()
            if bulk * dt >= finest_dl[d]:
                raise ValueError(
                    f"Error: {name} bulk velocity times dt = {bulk * dt:.3g} >= finest d{k}"
                )
            fastest = (np.abs(vbulk[name][k]) + tail * vth[name][k]).max()
            if fastest * dt >= finest_dl[d]:
                problem = (
                    f"{name} thermal velocity: (|v_bulk| + {tail:.1f} v_th) dt ="
                    f" {fastest * dt:.3g} >= finest d{k}, tail particles will stop the run"
                )
                # the finest cells may then be anywhere
                if sim.refinement == "tagging" and sim.max_nbr_levels > 1:
                    raise ValueError(f"Error: {problem}")
                problems.append(problem)

        speed = max(np.abs(vbulk[name][k]).max() for k in "xyz") + 3 * max(
            vth[name][k].max() for k in "xyz"
        )
        if speed / c > max_speed_over_light:
            problems.append(
                f"{name} (|v_bulk| + 3 v_th) / c = {speed / c:.2f} > {max_speed_over_light},"
                " the pusher is not relativistic, compare with the speed of light"
            )

    # finite grid heating is driven by the lightest species, in each simulated direction
    # by the thermal speed along it
    lightest = min(pop["mass"] for pop in pops.values())
    for d, k in enumerate(directions):
        inverse_debye2 = sum(
            plasma_frequency2(name) / vth[name][k] ** 2
            for name, pop in pops.items()
            if pop["mass"] == lightest
        )
        debye = 1 / np.sqrt(inverse_debye2.max())
        if dl[d] > max_dx_over_debye * debye and sim.ecsim is None:
            problems.append(
                f"Debye length {debye:.3g} of the lightest species along {k}: d{k} /"
                f" lambda_D = {dl[d] / debye:.1f} > {max_dx_over_debye:g},"
                " expect numerical heating"
            )

    for problem in problems:
        if sim.strict:
            raise RuntimeError(f"FullyKineticModel: {problem}")
        warnings.warn(f"FullyKineticModel: {problem}", UserWarning, stacklevel=2)
