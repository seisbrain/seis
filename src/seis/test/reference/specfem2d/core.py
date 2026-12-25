"""Write the files of a run, run xmeshfem2D and xspecfem2D, read the result."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from seis.exceptions import ProgramError
from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory

#: Settings that never change here. The original stops unless every name it
#: knows is in the file.
_PARAMETERS = """\
title = seis
SIMULATION_TYPE = 1
NOISE_TOMOGRAPHY = 0
SAVE_FORWARD = .false.
NPROC = 1
time_stepping_scheme = 1
AXISYM = .false.
PARTITIONING_TYPE = 1
NGNOD = 4
setup_with_binary_database = 0
MODEL = default
SAVE_MODEL = default
N_SLS = 3
READ_VELOCITIES_AT_f0 = .true.
USE_SOLVOPT = .false.
ATTENUATION_PORO_FLUID_PART = .false.
Q0_poroelastic = 1
freq0_poroelastic = 10
UNDO_ATTENUATION_AND_OR_PML = .false.
NT_DUMP_ATTENUATION = 500
NO_BACKWARD_RECONSTRUCTION = .false.
force_normal_to_surface = .false.
initialfield = .false.
add_Bielak_conditions_bottom = .false.
add_Bielak_conditions_right = .false.
add_Bielak_conditions_top = .false.
add_Bielak_conditions_left = .false.
ACOUSTIC_FORCING = .false.
noise_source_time_function_type = 4
write_moving_sources_database = .false.
NTSTEP_BETWEEN_OUTPUT_SAMPLE = 1
USE_TRICK_FOR_BETTER_PRESSURE = .false.
save_ASCII_seismograms = .false.
save_binary_seismograms_single = .false.
save_binary_seismograms_double = .true.
SU_FORMAT = .false.
use_existing_STATIONS = .true.
nreceiversets = 1
anglerec = 0.d0
rec_normal_to_surface = .false.
nrec = 1
xdeb = 0.d0
zdeb = 0.d0
xfin = 0.d0
zfin = 0.d0
record_at_surface_same_vertical = .false.
save_ASCII_kernels = .false.
NTSTEP_BETWEEN_COMPUTE_KERNELS = 1
APPROXIMATE_HESS_KL = .false.
PML_BOUNDARY_CONDITIONS = .false.
NELEM_PML_THICKNESS = 3
ROTATE_PML_ACTIVATE = .false.
ROTATE_PML_ANGLE = 30.
K_MIN_PML = 1.0d0
K_MAX_PML = 1.0d0
damping_change_factor_acoustic = 0.5d0
damping_change_factor_elastic = 1.0d0
PML_PARAMETER_ADJUSTMENT = .false.
STACEY_ABSORBING_CONDITIONS = .true.
ADD_PERIODIC_CONDITIONS = .false.
PERIODIC_HORIZ_DIST = 0.d0
TOMOGRAPHY_FILE = none
read_external_mesh = .true.
mesh_file = ./DATA/mesh
nodes_coords_file = ./DATA/nodes
materials_file = ./DATA/materials
free_surface_file = ./DATA/free
axial_elements_file = none
absorbing_surface_file = ./DATA/absorbing
acoustic_forcing_surface_file = none
absorbing_cpml_file = none
tangential_detection_curve_file = none
NTSTEP_BETWEEN_OUTPUT_INFO = 100000000
output_grid_Gnuplot = .false.
output_grid_ASCII = .false.
OUTPUT_ENERGY = .false.
NTSTEP_BETWEEN_OUTPUT_ENERGY = 100000000
COMPUTE_INTEGRATED_ENERGY_FIELD = .false.
NTSTEP_BETWEEN_OUTPUT_IMAGES = 100000000
cutsnaps = 1.
output_color_image = .false.
imagetype_JPEG = 3
factor_subsample_image = 1.0d0
USE_CONSTANT_MAX_AMPLITUDE = .false.
CONSTANT_MAX_AMPLITUDE_TO_USE = 1.d0
POWER_DISPLAY_COLOR = 0.30d0
DRAW_SOURCES_AND_RECEIVERS = .false.
DRAW_WATER_IN_BLUE = .false.
USE_SNAPSHOT_NUMBER_IN_FILENAME = .false.
output_postscript_snapshot = .false.
imagetype_postscript = 1
meshvect = .false.
modelvect = .false.
boundvect = .false.
interpol = .false.
pointsdisp = 6
subsamp_postscript = 1
sizemax_arrows = 1.d0
US_LETTER = .false.
output_wavefield_dumps = .false.
imagetype_wavefield_dumps = 1
use_binary_for_wavefield_dumps = .false.
NUMBER_OF_SIMULTANEOUS_RUNS = 1
BROADCAST_SAME_MESH_AND_MODEL = .true.
GPU_MODE = .false.
"""

#: Numbers of the sides of an element, and the corners along them (numbered
#: from the bottom left anticlockwise).
_SIDES = {"bottom": (1, 0, 1), "right": (2, 1, 2), "top": (3, 3, 2), "left": (4, 0, 3)}
_SEISMOTYPE = {"displacement": 1, "velocity": 2, "acceleration": 3, "pressure": 4}


def _f(value: float) -> str:
    """A number as double precision, every digit kept."""
    return f"{value:.17e}".replace("e", "d")


def _yes(value) -> str:
    return ".true." if value else ".false."


def _table(path: Path, rows) -> None:
    lines = [" ".join(map(str, row)) for row in rows]
    path.write_text("\n".join([str(len(lines)), *lines]) + "\n")


def _quality(m) -> str:
    """The quality factors of the bulk (in a section, that of lambda + mu)
    and of the shear modulus of a material; 9999 is none."""
    if m.vs == 0:
        bulk, shear = m.qp, math.inf
    else:
        loss = (m.vp**2 / m.qp - m.vs**2 / m.qs) / (m.vp**2 - m.vs**2)
        bulk, shear = 1 / loss if loss > 1e-12 else math.inf, m.qs
    return " ".join(_f(q) if math.isfinite(q) else "9999" for q in (bulk, shear))


def write_mesh(mesh, absorbing, directory) -> list[str]:
    """
    Write a mesh as SPECFEM2D's external mesh.

    Parameters
    ----------
    mesh : seis.synthetic.specfem2d.Mesh
        The mesh.
    absorbing : sequence of str
        Its absorbing edges.
    directory : path-like
        Where to write ``mesh``, ``nodes``, ``materials``, ``free`` and
        ``absorbing``.

    Returns
    -------
    list of str
        The lines of the materials for the ``Par_file``.
    """
    directory = Path(directory)
    x, z, material = mesh.x[::-1], -mesh.depth[::-1], mesh.material[::-1]
    nz, nx = material.shape
    corner = np.arange((nz + 1) * (nx + 1)).reshape(nz + 1, nx + 1)
    quads = np.stack(
        [corner[:-1, :-1], corner[:-1, 1:], corner[1:, 1:], corner[1:, :-1]], axis=-1
    )
    solid = material >= 0
    number = np.full(material.shape, -1)
    number[solid] = np.arange(solid.sum())
    # corners no element has would stay without a number in the original
    used, renumbered = np.unique(quads[solid], return_inverse=True)
    quads[solid] = renumbered.reshape(-1, 4)
    _table(directory / "mesh", (quads[solid] + 1).tolist())
    nodes = zip(x.ravel()[used].tolist(), z.ravel()[used].tolist(), strict=True)
    _table(directory / "nodes", ((_f(a), _f(b)) for a, b in nodes))
    (directory / "materials").write_text(
        "".join(f"{m + 1}\n" for m in material[solid].tolist())
    )
    edges = {
        "bottom": (0, slice(None)),
        "top": (-1, slice(None)),
        "left": (slice(None), 0),
        "right": (slice(None), -1),
    }
    rows = {"free": [], "absorbing": []}
    for name, where in edges.items():
        code, a, b = _SIDES[name]
        side = number[where] >= 0
        for e, q in zip(number[where][side], quads[where][side], strict=True):
            row = [e + 1, 2, q[a] + 1, q[b] + 1]
            if name in absorbing:
                rows["absorbing"].append([*row, code])
            else:
                rows["free"].append(row)
    for name, table in rows.items():
        _table(directory / name, table)
    return [
        f"{k + 1} 1 {_f(m.density)} {_f(m.vp)} {_f(m.vs)} 0 0 {_quality(m)} 0 0 0 0 0 0"
        for k, m in enumerate(mesh.materials.itertuples())
    ]


def seismograms(
    mesh,
    sources,
    x,
    depth,
    *,
    frequency: float,
    step: float,
    n_steps: int,
    lead: float,
    waves: str = "P-SV",
    quantity: str = "displacement",
    absorbing=("left", "right", "bottom"),
    workdir: str | os.PathLike | None = None,
    timeout: float | None = 3600.0,
) -> dict[str, np.ndarray]:
    """
    Run SPECFEM2D on a mesh of `seis.synthetic.specfem2d`.

    Its sources are times a Ricker wavelet, which it multiplies with -1; the
    amplitudes are given to it with the opposite sign, so that the peak of
    what acts here is positive.

    Parameters
    ----------
    mesh : seis.synthetic.specfem2d.Mesh
        The mesh.
    sources : list of dict
        ``x`` and ``depth`` (m) and ``force``, the parts along x and up (N/m;
        for SH waves one number, across the section), or ``moment``, the
        parts xx, zz and xz (N·m/m), or in a fluid ``explosion`` (N·m/m).
    x, depth : array_like
        Positions of the receivers (m).
    frequency : float
        Of the Ricker wavelet (Hz), whose peak is at time 0.
    step : float
        Time step (s).
    n_steps : int
        Number of steps.
    lead : float
        The first step is this long before time 0 (s).
    waves : str, default "P-SV"
        ``"P-SV"`` or ``"SH"``.
    quantity : str, default "displacement"
        Or ``"velocity"``, ``"acceleration"`` or ``"pressure"`` (which the
        original gives in solids too).
    absorbing : sequence of str
        The absorbing edges.
    workdir : path-like, optional
        Directory for the files (kept); a temporary one if None.
    timeout : float, optional
        Seconds before each program is stopped.

    Returns
    -------
    dict of numpy.ndarray
        ``x`` and ``z`` (up), or ``y``, or ``p``, each ``(receiver, step)``.
    """
    sh = waves == "SH"
    with working_directory(workdir) as wd:
        wd = Path(wd)
        data = wd / "DATA"
        data.mkdir(parents=True, exist_ok=True)
        (wd / "OUTPUT_FILES").mkdir(exist_ok=True)
        materials = write_mesh(mesh, absorbing, data)
        solid = mesh.materials["vs"].to_numpy() > 0
        lossy = np.isfinite(mesh.materials[["qp", "qs"]].to_numpy()).any(axis=1)
        settings = {
            "NSTEP": n_steps,
            "DT": _f(step),
            "P_SV": ".false." if sh else ".true.",
            "NSOURCES": len(sources),
            "seismotype": _SEISMOTYPE[quantity],
            "NTSTEP_BETWEEN_OUTPUT_SEISMOS": n_steps,
            "USER_T0": _f(lead),
            "ATTENUATION_VISCOELASTIC": _yes(lossy[solid].any()),
            "ATTENUATION_VISCOACOUSTIC": _yes(lossy[~solid].any()),
            "ATTENUATION_f0_REFERENCE": _f(frequency),
            "nbmodels": len(materials),
        }
        text = _PARAMETERS + "".join(f"{k} = {v}\n" for k, v in settings.items())
        (data / "Par_file").write_text(text + "\n".join(materials) + "\n")
        blocks = []
        for s in sources:
            force = "moment" not in s
            fx, fz = (0.0, -s["force"]) if sh and force else s.get("force", (0.0, 0.0))
            size = math.hypot(fx, fz) * (np.sign(s["force"]) if sh and force else 1.0)
            if "explosion" in s:
                # its potential is the pressure's with the other sign
                size = -s["explosion"]
            xx, zz, xz = s.get("moment", (0.0, 0.0, 0.0))
            blocks.append(
                {
                    "source_surf": ".false.",
                    "xs": _f(s["x"]),
                    "zs": _f(-s["depth"]),
                    "source_type": 1 if force else 2,
                    "time_function_type": 1,
                    "name_of_source_file": "none",
                    "burst_band_width": "0.",
                    "f0": _f(frequency),
                    "tshift": "0.d0",
                    "anglesource": _f(math.degrees(math.atan2(fx, -fz))),
                    "Mxx": _f(xx),
                    "Mzz": _f(zz),
                    "Mxz": _f(xz),
                    "factor": _f(-size if force else -1.0),
                    "vx": "0.d0",
                    "vz": "0.d0",
                }
            )
        (data / "SOURCE").write_text(
            "".join(f"{k} = {v}\n" for block in blocks for k, v in block.items())
        )
        x, depth = np.broadcast_arrays(np.atleast_1d(x), depth)
        (data / "STATIONS").write_text(
            "".join(
                f"S{k:05d} AA {a:.17g} {-b:.17g} 0.0 0.0\n"
                for k, (a, b) in enumerate(zip(x, depth, strict=True))
            )
        )
        for program in ("xmeshfem2D", "xspecfem2D"):
            done = run_program(
                program, cwd=wd, timeout=timeout, env={"OMP_NUM_THREADS": "1"}
            )
        out = {}
        names = ("p",) if quantity == "pressure" else ("y",) if sh else ("x", "z")
        for name in names:
            files = sorted((wd / "OUTPUT_FILES").glob(f"U{name}_file_double*.bin"))
            if len(files) != 1:
                # (it ends with exit code 0 where it refuses a run)
                raise ProgramError(
                    "xspecfem2D", done.returncode, done.stdout, done.stderr
                )
            out[name] = np.fromfile(files[0]).reshape(len(x), -1)
        return out
