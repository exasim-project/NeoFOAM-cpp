# SPDX-FileCopyrightText: 2026 NeoFOAM authors
#
# SPDX-License-Identifier: Unlicense
"""The validation cases and how a run of one is set up.

A :class:`Case` names a source case (a benchmark of neofoam_tutorials or a tutorial of this
repository), the C++ solver, the OpenFOAM solver it is compared with, and the edits that
make the run short and deterministic: a fixed time step, a number of steps, the mesh size.
:func:`setup` copies the source case into a work directory, applies the edits and meshes it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from foamlib import FoamFile

#: every linear system solved to round-off: the comparison then sees the discretisation, not
#: how far two different linear solvers got
_EXACT = {"tolerance": 1e-10, "relTol": 0, "maxIter": 20000}
#: explicit names, no regular expressions: not every solver version resolves those
EXACT_SOLVERS = {
    **{name: {"solver": "PCG", "preconditioner": "diagonal", **_EXACT} for name in ("p", "pFinal")},
    **{
        f"{name}{final}": {"solver": "PBiCGStab", "preconditioner": "DILU", **_EXACT}
        for name in ("U", "k", "epsilon", "omega", "nuTilda")
        for final in ("", "Final")
    },
}
#: neoPimpleFoam reads its loop controls from PIMPLE; one outer corrector makes it PISO
PIMPLE = {
    "momentumPredictor": True,
    "nOuterCorrectors": 1,
    "nCorrectors": 2,
    "nNonOrthogonalCorrectors": 0,
    "pRefCell": 0,
    "pRefValue": 0,
}
#: OpenFOAM's pitzDaily blocks halved (neofoam_tutorials' pitzDaily ``coarse``)
PITZ_DAILY_COARSE = [[9, 15, 1], [90, 14, 1], [90, 15, 1], [13, 14, 1], [13, 15, 1]]
HEX_CELLS = re.compile(r"(hex\s*\([^)]*\)\s*)\(\s*\d+\s+\d+\s+\d+\s*\)")


@dataclass(frozen=True)
class Case:
    """One validation run: a source case, the solvers and the edits of the run."""

    name: str
    source: str  # "tutorials:<benchmark>" (neofoam_tutorials) or "repo:<path>" (this repository)
    solver: str  # the C++ solver
    openfoam: str = ""  # the OpenFOAM solver it is compared with
    steady: bool = False
    steps: int = 5
    delta_t: float = 0.0  # 0: keep the case's
    blocks: list[list[int]] | None = None  # the cells of the blockMeshDict hex blocks
    block_entries: dict[str, Any] = field(default_factory=dict)  # blockMeshDict entries
    snappy: dict[str, Any] | None = None  # snappyHexMeshDict entries; None: no snappyHexMesh
    geometry: str = ""  # a file of $FOAM_TUTORIALS/resources/geometry for constant/triSurface
    fv_solution: dict[str, Any] = field(default_factory=dict)  # replaced top-level entries
    fv_schemes: dict[tuple[str, str], str | tuple[str, ...]] = field(default_factory=dict)
    finals: tuple[str, ...] = ()  # add <field>Final solvers copied from <field>
    exact: bool = True  # solve every linear system to round-off (EXACT_SOLVERS)
    fields: tuple[str, ...] = ("U", "p")
    #: a known difference (to OpenFOAM, or of the parallel run): reported, but it only fails
    #: the run when the difference exceeds ``deviation_bound`` (it must not grow unnoticed)
    known_deviation: str = ""
    deviation_bound: float = 0.0

    def variant(self, name: str, **changes: Any) -> Case:
        return replace(self, name=name, **changes)


def source_dir(case: Case, tutorials: Path, repo: Path) -> Path:
    kind, path = case.source.split(":", 1)
    return tutorials / "benchmarks" / path / "case" if kind == "tutorials" else repo / path


def _set_block_cells(block_mesh_dict: Path, blocks: list[list[int]]) -> None:
    text = block_mesh_dict.read_text()
    matches = list(HEX_CELLS.finditer(text))
    if len(matches) != len(blocks):
        raise RuntimeError(f"{block_mesh_dict}: {len(matches)} hex blocks, {len(blocks)} given")
    for match, cells in zip(reversed(matches), reversed(blocks)):
        new = f"{match.group(1)}({' '.join(map(str, cells))})"
        text = text[: match.start()] + new + text[match.end() :]
    block_mesh_dict.write_text(text)


def _set_nested(file: FoamFile, entries: dict[str, Any]) -> None:
    """Set ``a/b/c``-keyed entries of a dictionary file."""
    for key, value in entries.items():
        file[tuple(key.split("/"))] = value


def _copy_source(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True)
    zero = src / "0" if (src / "0").is_dir() else src / "0.orig"
    shutil.copytree(zero, dst / "0")
    shutil.copytree(src / "system", dst / "system")
    shutil.copytree(src / "constant", dst / "constant", ignore=shutil.ignore_patterns("polyMesh"))


def _control_dict(case: Case, path: Path, executor: str) -> None:
    control = FoamFile(path)
    delta_t = 1.0 if case.steady else (case.delta_t or float(control["deltaT"]))
    start = float(control.get("startTime", 0))
    if "functions" in control:
        del control["functions"]
    control["startFrom"] = "startTime"
    control["stopAt"] = "endTime"
    control["deltaT"] = delta_t
    control["endTime"] = start + case.steps * delta_t
    control["adjustTimeStep"] = False
    control["writeControl"] = "timeStep"
    control["writeInterval"] = case.steps
    control["writeFormat"] = "ascii"
    control["writePrecision"] = 12
    control["timePrecision"] = 12
    control["executor"] = executor


def _fv_solution(case: Case, path: Path) -> None:
    solution = FoamFile(path)
    for key, value in case.fv_solution.items():
        solution[key] = value
    if case.exact:
        solution["solvers"] = EXACT_SOLVERS
        return
    for name in case.finals:
        settings = dict(solution["solvers"][name])
        settings["relTol"] = 0
        solution["solvers"][f"{name}Final"] = settings


def run_tool(cmd: list[str], cwd: Path, log: str, timeout: float | None = None) -> None:
    """Run an OpenFOAM utility, its output in ``cwd/log``; raise with the log's tail on failure."""
    with open(cwd / log, "w") as out:
        result = subprocess.run(
            cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, timeout=timeout, check=False
        )
    if result.returncode != 0:
        tail = "\n".join((cwd / log).read_text().splitlines()[-20:])
        raise RuntimeError(f"{' '.join(cmd)} failed ({result.returncode}):\n{tail}")


def setup(case: Case, src: Path, dst: Path, executor: str) -> None:
    """``dst``: ``src`` with the case's edits, meshed."""
    if dst.exists():
        shutil.rmtree(dst)
    _copy_source(src, dst)
    system = dst / "system"
    if case.blocks:
        _set_block_cells(system / "blockMeshDict", case.blocks)
    if case.block_entries:
        _set_nested(FoamFile(system / "blockMeshDict"), case.block_entries)
    _control_dict(case, system / "controlDict", executor)
    _fv_solution(case, system / "fvSolution")
    schemes = FoamFile(system / "fvSchemes")
    for (section, key), value in case.fv_schemes.items():
        schemes[section, key] = value
    run_tool(["blockMesh"], dst, "log.blockMesh")
    if case.snappy is None:
        return
    if case.geometry:
        surfaces = dst / "constant" / "triSurface"
        surfaces.mkdir(parents=True, exist_ok=True)
        geometry = Path(os.environ["FOAM_TUTORIALS"]) / "resources" / "geometry" / case.geometry
        shutil.copy(geometry, surfaces)
    _set_nested(FoamFile(system / "snappyHexMeshDict"), case.snappy)
    run_tool(["surfaceFeatureExtract"], dst, "log.surfaceFeatureExtract")
    run_tool(["snappyHexMesh", "-overwrite"], dst, "log.snappyHexMesh")


CAVITY = Case(
    name="cavity",
    source="tutorials:singlePhase/cavity",
    solver="neoIcoFoam",
    openfoam="icoFoam",
    delta_t=0.005,
    blocks=[[20, 20, 1]],
)
PITZ_DAILY = Case(
    name="pitzDaily",
    source="tutorials:singlePhase/pitzDaily",
    solver="neoSimpleFoam",
    openfoam="simpleFoam",
    steady=True,
    blocks=PITZ_DAILY_COARSE,
    fields=("U", "p", "k", "epsilon"),
    known_deviation="k-epsilon differs from simpleFoam's in the interior cells from the first "
    "iteration (k, epsilon, nut; U and p match to 1e-12 after it): 3.3e-2 after 20 iterations",
    deviation_bound=0.1,
)
PITZ_DAILY_LAMINAR = Case(
    name="pitzDailyLaminar",
    source="repo:tutorials/neoPimpleFoam/pitzDaily",
    solver="neoPimpleFoam",
    openfoam="pimpleFoam",
    delta_t=1e-5,
    blocks=PITZ_DAILY_COARSE,
)
PITZ_DAILY_DDES = Case(
    name="pitzDailyDDES",
    source="repo:tutorials/neoPisoFoam/pitzDaily",
    solver="neoPisoFoam",
    openfoam="pisoFoam",
    delta_t=1e-5,
    blocks=PITZ_DAILY_COARSE,
    fields=("U", "p", "nuTilda"),
    known_deviation="with Spalart-Allmaras DDES, U and p differ from pisoFoam's (nuTilda "
    "matches): 7.1e-3 after 5 steps",
    deviation_bound=0.05,
)
WIND = Case(
    name="windAroundBuildings",
    source="repo:tutorials/neoSimpleFoam/windAroundBuildings",
    solver="neoSimpleFoam",
    openfoam="simpleFoam",
    steady=True,
    block_entries={"domain/xCells": 13, "domain/yCells": 10, "domain/zCells": 5},
    snappy={},
    geometry="buildings.obj.gz",
    exact=False,
)
MOTOR_BIKE = Case(
    name="motorBike",
    source="repo:tutorials/neoSimpleFoam/motorBike",
    solver="neoSimpleFoam",
    openfoam="simpleFoam",
    steady=True,
    # a coarse mesh for a smoke run: the tutorial's feature edges alone refine to level 6
    snappy={
        "castellatedMeshControls/refinementSurfaces/motorBike/level": [2, 3],
        "castellatedMeshControls/refinementRegions/refinementBox/levels": [[1e15, 1]],
        "castellatedMeshControls/features": [],
        "snapControls/explicitFeatureSnap": False,
        "snapControls/implicitFeatureSnap": True,
        "addLayers": False,
    },
    geometry="motorBike.obj.gz",
    exact=False,
)

_CAVITY_SOLVERS = [
    CAVITY.variant("cavity-neoIcoFoam"),
    CAVITY.variant("cavity-neoPisoFoam", solver="neoPisoFoam", openfoam="pisoFoam"),
    CAVITY.variant(
        "cavity-neoPimpleFoam",
        solver="neoPimpleFoam",
        openfoam="pimpleFoam",
        fv_solution={"PIMPLE": PIMPLE},
        finals=("p", "U"),
    ),
]

#: does every solver start and run a few steps (no crash, finite fields)
SMOKE = [
    *(c.variant(c.name, exact=False) for c in _CAVITY_SOLVERS),
    PITZ_DAILY.variant("pitzDaily-neoSimpleFoam", exact=False),
    PITZ_DAILY_LAMINAR.variant("pitzDailyLaminar-neoPimpleFoam", exact=False),
    PITZ_DAILY_DDES.variant("pitzDailyDDES-neoPisoFoam", exact=False),
    WIND.variant("windAroundBuildings-neoSimpleFoam"),
    MOTOR_BIKE.variant("motorBike-neoSimpleFoam"),
]
#: the C++ solver against OpenFOAM's on the same case and numerics
PARITY = [
    *(c.variant(c.name, steps=200) for c in _CAVITY_SOLVERS),
    PITZ_DAILY_LAMINAR.variant("pitzDailyLaminar-neoPimpleFoam", steps=20),
    PITZ_DAILY.variant("pitzDaily-neoSimpleFoam", steps=20),
    PITZ_DAILY_DDES.variant("pitzDailyDDES-neoPisoFoam", steps=5),
]
#: one case through the convection and time schemes, each against OpenFOAM
_SCHEMES = {
    "linearUpwind": ("Gauss", "linearUpwind", "grad(U)"),
    "CDS": ("Gauss", "linear"),
}
_TIME = {"BDF1": "Euler", "BDF2": "backward"}
#: BDF2 matches pimpleFoam to 1e-11 for two steps and differs from the third on, the first
#: step whose old-old time level is a solution (p 5e-2 after 3 steps, 3.9e-3 after 20)
_BDF2_DEVIATION = "backward (BDF2) differs from pimpleFoam from the third time step on"
REGRESSION = [
    PITZ_DAILY_LAMINAR.variant(
        f"pitzDailyLaminar-{conv}-{time}",
        steps=20,
        fv_schemes={("divSchemes", "div(phi,U)"): scheme, ("ddtSchemes", "default"): ddt},
        known_deviation=_BDF2_DEVIATION if time == "BDF2" else "",
        deviation_bound=0.05 if time == "BDF2" else 0.0,
    )
    for conv, scheme in _SCHEMES.items()
    for time, ddt in _TIME.items()
]
#: the decomposed run against the serial one. OpenFOAM's icoFoam on 2 ranks matches its
#: serial run to 3e-12 on the cavity; NeoFOAM's distributed runs do not yet (draft PR #37)
_PARALLEL_DEVIATION = "the decomposed run differs from the serial one (draft PR #37)"
PARALLEL = [
    *(
        c.variant(c.name, steps=50, known_deviation=_PARALLEL_DEVIATION, deviation_bound=2e-3)
        for c in _CAVITY_SOLVERS
    ),
    PITZ_DAILY_LAMINAR.variant(
        "pitzDailyLaminar-neoPimpleFoam",
        steps=20,
        known_deviation=_PARALLEL_DEVIATION,
        deviation_bound=5e-4,
    ),
    PITZ_DAILY.variant(
        "pitzDaily-neoSimpleFoam",
        steps=20,
        known_deviation=_PARALLEL_DEVIATION,
        deviation_bound=0.5,
    ),
]
