#
# Helpers for the tests of runs with MHD on level 0 and hybrid on level 1: the deck, and the
# patch data of the data wrangler as numpy arrays indexed by AMR index.

import numpy as np

import pyphare.pharein as ph
from pyphare.core.box import Box2D
from pyphare.pharein import global_vars
from pyphare.pharein.maxwellian_fluid_model import PARTICLE_ADIABATIC_INDEX

cells = (32, 32)
dl = (0.5, 0.5)
Te = 0.1
gamma = PARTICLE_ADIABATIC_INDEX
domain = tuple(c * d for c, d in zip(cells, dl))
kx, ky = 2 * np.pi / domain[0], 2 * np.pi / domain[1]


# a smooth state with every quantity varying, B divergence free
def density(x, y):
    return 1.0 + 0.3 * np.sin(kx * x) * np.cos(ky * y)


def vx(x, y):
    return 0.2 * np.cos(ky * y)


def vy(x, y):
    return 0.15 * np.sin(kx * x)


def vz(x, y):
    return 0.1 * np.sin(kx * x + ky * y)


def bx(x, y):
    return 1.0 + 0.2 * np.cos(ky * y)


def by(x, y):
    return 0.3 * np.sin(kx * x)


def bz(x, y):
    return 0.25 * np.cos(kx * x)


def pressure(x, y):
    """of the ions and electrons together"""
    return 1.0 + 0.25 * np.cos(kx * x) * np.sin(ky * y)


def ion_pressure(x, y):
    return pressure(x, y) - Te * density(x, y)


def periodic_dipoles(center, moment, radius):
    """The potential a0z(x, y) of one 2D dipole per box and its periodic images, each the uniformly
    magnetized cylinder of DipoleExternalField: B0 is periodic, and carries no current but on the
    surface of the cylinder. For the square box of this file. The sum over the images of a row is
    a cotangent; those of the rows tend to a constant, exponentially."""
    L = domain[0]
    assert domain[0] == domain[1]

    def a0z(x, y):
        z = np.remainder(x - center[0] + L / 2, L) - L / 2 + 1j * (y - center[1])
        nearest = z - 1j * L * np.round(z.imag / L)
        images = sum(np.pi / L / np.tan(np.pi / L * (z - 1j * k * L)) for k in range(-8, 9))
        # conj(1 / z) = z / |z|^2, |z| not below the radius in the nearest cylinder
        r = np.conj(images - 1 / nearest) + nearest / np.maximum(np.abs(nearest), radius) ** 2
        return (moment[0] * r.imag - moment[1] * r.real) / (2 * np.pi)

    return a0z


# in the box of level 1 of `config`, off the nodes of the levels and off the points where the
# declaration checks that B0 carries no current; |B0| is 8 inside, 0.5 at 2 from the center
dipoles = periodic_dipoles(center=(7.81, 7.81), moment=(7.5, -10.0), radius=0.5)


def populations(ppc, seed=2026):
    """two populations of different mass and number fraction, one charge per unit mass each:
    with the Hall term in MHD the ions must carry one charge per unit mass (pharein);
    seed=None leaves them without a seed"""
    return {
        "protons": {
            "mass": 1.0,
            "charge": 1.0,
            "fraction": 0.8,
            "nbr_part_per_cell": ppc,
            "init": {"seed": seed},
        },
        "heavy": {
            "mass": 4.0,
            "charge": 4.0,
            "fraction": 0.2,
            "nbr_part_per_cell": ppc,
            "init": {"seed": None if seed is None else seed + 1},
        },
    }


def evolved_field(x, y, z):
    """the arguments of MHDModel that make this field the evolved one, B1. Without an external field
    it is the total one"""
    if global_vars.sim.external_field is None:
        return {"bx": x, "by": y, "bz": z}
    return {"b1x": x, "b1y": y, "b1z": z}


def config(
    ppc=50,
    boxes=None,
    coupled=True,
    seed=2026,
    rho=density,
    p=None,
    time_step_nbr=1,
    level1_boxes=None,
    interp_order=1,
    external_field=None,
    profiles=None,
    **kwargs,
):
    """level 1 inside the level 0 boxes `boxes`, level 2 inside the level 1 boxes
    `level1_boxes` if given; MHD on level 0 and hybrid above, or MHD everywhere; p is the pressure
    of the MHD state, by default that of the ions with isothermal electrons on the MHD levels, the
    whole one without (MHD everywhere, or Te=0); external_field
    is the potential a0z of an external field, which the fields of this deck are then added to;
    profiles replaces some of the velocity and field profiles of this file, by name"""
    global_vars.sim = None
    if p is None:
        p = ion_pressure if kwargs.get("Te", Te if coupled else 0) else pressure
    boxes = boxes if boxes is not None else {"B0": Box2D(8, 23)}
    refinement_boxes = {"L0": boxes}
    if level1_boxes is not None:
        refinement_boxes["L1"] = level1_boxes
    nbr_levels = len(refinement_boxes) + 1
    kwargs["max_mhd_level"] = 1 if coupled else nbr_levels
    if "final_time" in kwargs:  # instead of a number of steps
        time_step_nbr = None
    sim = ph.Simulation(
        time_step=0.001,
        time_step_nbr=time_step_nbr,
        cells=cells,
        dl=dl,
        refinement_boxes=refinement_boxes,
        model_options=["MHDModel", "HybridModel"] if coupled else ["MHDModel"],
        interp_order=interp_order,
        smallest_patch_size=6,
        reconstruction="WENOZ",
        limiter="None",
        riemann="Rusanov",
        mhd_timestepper="TVDRK3",
        hall=True,
        **kwargs,
    )
    if external_field is not None:
        ph.UserDefinedExternalField(a0z=external_field)
    pops = populations(ppc, seed) if coupled else {}
    f = {"vx": vx, "vy": vy, "vz": vz, "bx": bx, "by": by, "bz": bz} | (profiles or {})
    velocity = {name: f[name] for name in ("vx", "vy", "vz")}
    ph.MHDModel(
        density=rho,
        p=p,
        **velocity,
        **evolved_field(f["bx"], f["by"], f["bz"]),
        **pops,
    )
    if coupled:
        ph.ElectronModel(closure="isothermal", Te=Te)
    return sim


def by_suffix(data, suffix):
    """the entry of a name -> patch datas dict whose name ends with suffix"""
    keys = [k for k in data if k.endswith(suffix)]
    assert len(keys) == 1, (suffix, list(data))
    return data[keys[0]]


class PatchArray:
    """a field of one patch, indexed by AMR index: centering is 'primal' or 'dual' per
    direction"""

    def __init__(self, patch_data, centering):
        self.lower = np.asarray(patch_data.lower, dtype=int)
        self.upper = np.asarray(patch_data.upper, dtype=int)
        self.ghosts = int(patch_data.nGhosts)
        self.centering = centering
        shape = [
            u - l + 1 + (1 if c == "primal" else 0) + 2 * self.ghosts
            for l, u, c in zip(self.lower, self.upper, centering)
        ]
        self.data = np.asarray(patch_data.data).reshape(shape)

    def at(self, i, j):
        g = self.ghosts
        return self.data[i - self.lower[0] + g, j - self.lower[1] + g]

    def amr_range(self, d, ghosts=None):
        g = self.ghosts if ghosts is None else ghosts
        up = self.upper[d] + (1 if self.centering[d] == "primal" else 0)
        return range(self.lower[d] - g, up + g + 1)


B_centerings = {
    "x": ("primal", "dual"),
    "y": ("dual", "primal"),
    "z": ("dual", "dual"),
}
cell_centered = ("dual", "dual")


def mhd_state(dw, level):
    """per patch (in the order of the patches), the MHD state as PatchArrays. "Bx", "By", "Bz" are
    the evolved field, the total one without an external field"""
    st = dw.getMHDState(level)

    def name(match):
        return next(k for k in st if match(k))

    names = {
        "rho": (name(lambda k: k.endswith("rho")), cell_centered),
        "Etot1": (name(lambda k: k.endswith("Etot1")), cell_centered),
    }
    for c in "xyz":
        names["rhoV" + c] = (
            name(lambda k, c=c: "rhoV" in k and k.endswith(c)),
            cell_centered,
        )
        names["B" + c] = (
            name(lambda k, c=c: "rhoV" not in k and k.endswith("_" + c)),
            B_centerings[c],
        )
    npatches = len(st[names["rho"][0]])
    return [
        {q: PatchArray(st[name][ip], cen) for q, (name, cen) in names.items()}
        for ip in range(npatches)
    ]


def hybrid_B(dw, level):
    pl = dw.getPatchLevel(level)
    comps = {"x": pl.getBx(), "y": pl.getBy(), "z": pl.getBz()}
    return [
        {c: PatchArray(comps[c][ip], B_centerings[c]) for c in "xyz"}
        for ip in range(len(comps["x"]))
    ]


def cell_state(patch, i, j, pops):
    """what the spawn makes in cell (i, j) of a patch of the MHD state: n, V, Pi, and rho"""
    rho = patch["rho"].at(i, j)
    V = np.array([patch["rhoV" + c].at(i, j) for c in "xyz"]) / rho
    B = np.array(
        [
            0.5 * (patch["Bx"].at(i, j) + patch["Bx"].at(i + 1, j)),
            0.5 * (patch["By"].at(i, j) + patch["By"].at(i, j + 1)),
            patch["Bz"].at(i, j),
        ]
    )
    thermal = patch["Etot1"].at(i, j) - 0.5 * rho * V @ V - 0.5 * B @ B
    mbar = sum(pop["fraction"] * pop["mass"] for pop in pops.values())
    n = rho / mbar
    ne = n * sum(pop["fraction"] * pop["charge"] for pop in pops.values())
    if global_vars.sim.Te:  # the electrons apart in the energy
        Pi = (gamma - 1) * (thermal - Te * ne * np.log(ne))
    else:
        Pi = (gamma - 1) * thermal - ne * Te
    return n, V, Pi, rho


def particles_by_cell(patch_datas):
    """AMR cell -> (weights, velocities, deltas) of the particles of a list of patch datas"""
    cells = {}
    for pd in patch_datas:
        part = pd.data
        icell = np.asarray(part.iCell).reshape(-1, 2)
        w = np.asarray(part.weight)
        v = np.asarray(part.v).reshape(-1, 3)
        delta = np.asarray(part.delta).reshape(-1, 2)
        for k, c in enumerate(map(tuple, icell)):
            cells.setdefault(c, []).append((w[k], v[k], delta[k]))
    return {
        c: (
            np.array([p[0] for p in ps]),
            np.array([p[1] for p in ps]),
            np.array([p[2] for p in ps]),
        )
        for c, ps in cells.items()
    }


def sorted_particles(weights, velocities, deltas):
    """the particles of a cell as rows (w, v, delta), sorted, to compare two holders"""
    rows = np.column_stack([weights, velocities, deltas])
    return rows[np.lexsort(rows.T[::-1])]
