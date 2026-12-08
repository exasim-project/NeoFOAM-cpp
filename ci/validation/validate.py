#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 NeoFOAM authors
#
# SPDX-License-Identifier: Unlicense
"""Validate the C++ solvers on the benchmarks of neofoam_tutorials.

https://github.com/exasim-project/neofoam_tutorials holds reproducible benchmarks with
their reference data and a published snapshot of NeoFOAM's results
(``doc/_generated/<category>/<name>/results.csv``). This script runs the C++ solvers on
those benchmark cases and fails when a result moves drastically from that snapshot,
judged by the suite's own rule (``neofoam_tutorials.suite.changes.compare``: a metric off
by more than a factor of 2, or NaN, or a missing case). An error against a reference
(:data:`ERRORS`, e.g. the distance to Ghia's profiles) fails only when it grows: a solver
that gets closer to the reference passes.

Per case:

1. copy the benchmark's ``case/`` and apply the mesh variant of ``benchmark.yaml``
   (the cells of the ``blockMeshDict`` blocks) and the solver's overlay (e.g. the
   ``PIMPLE`` dict neoPimpleFoam needs);
2. ``blockMesh``, then the solver (serial, or ``decomposePar`` + MPI + ``reconstructPar``)
   with its log as ``log.solver``;
3. the benchmark's ``metrics.py``. Where it reads NeoFOAM's postProcess tables, they are
   computed from the written fields first (:func:`write_tables`);
4. the last row compared with the snapshot row of the same mesh and executor.

Needs numpy, pandas, foamlib and PyYAML, and OpenFOAM sourced. Example::

    python3 ci/validation/validate.py --bin build/develop/bin --executor Serial
    python3 ci/validation/validate.py --bin build/develop/bin --executor GPU --np 2
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import yaml
from foamlib import FoamFile

TUTORIALS_URL = "https://github.com/exasim-project/neofoam_tutorials.git"
#: the neofoam_tutorials commit the validation runs against
TUTORIALS_REV = "ac17ede5b739c093bb113a21db5194fe1470bb90"

#: neoPimpleFoam reads its loop controls from PIMPLE and solves the final corrector with
#: the *Final solvers; one outer corrector makes it the PISO run of the cavity benchmark
PIMPLE_OVERLAY: dict[str, Any] = {
    "PIMPLE": {
        "momentumPredictor": True,
        "nOuterCorrectors": 1,
        "nCorrectors": 2,
        "nNonOrthogonalCorrectors": 0,
        "pRefCell": 0,
        "pRefValue": 0,
    },
    "finals": ["p", "U"],
}


@dataclass
class Case:
    """A C++ solver on a benchmark of neofoam_tutorials."""

    benchmark: str  # benchmarks/<category>/<name> of neofoam_tutorials
    solver: str
    #: the snapshot's metric columns the run is judged on; the others are reported only
    judged: list[str]
    overlay: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{Path(self.benchmark).name}-{self.solver}"


#: errors against a reference (lower is better): they fail only when they grow
ERRORS = {"u_L2", "u_Linf", "v_L2", "v_Linf", "profile_err"}
CAVITY_METRICS = ["u_L2", "u_Linf", "v_L2", "v_Linf", "maxU"]
PITZDAILY_METRICS = ["x_r_h", "Umin_xh1", "Umin_xh3", "Umin_xh5", "profile_err"]
CASES = [
    Case("singlePhase/cavity", "neoIcoFoam", CAVITY_METRICS),
    Case("singlePhase/cavity", "neoPisoFoam", CAVITY_METRICS),
    Case("singlePhase/cavity", "neoPimpleFoam", CAVITY_METRICS, PIMPLE_OVERLAY),
    Case("singlePhase/pitzDaily", "neoSimpleFoam", PITZDAILY_METRICS),
]


def log(message: str) -> None:
    print(f"[validate] {message}", flush=True)


def fetch_tutorials(target: Path, rev: str) -> Path:
    """A checkout of neofoam_tutorials at ``rev`` in ``target``."""
    if not (target / ".git").is_dir():
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(target)], check=True)
        subprocess.run(
            ["git", "-C", str(target), "remote", "add", "origin", TUTORIALS_URL], check=True
        )
    head = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,  # no HEAD yet in a fresh checkout
    ).stdout.strip()
    if head != rev:
        subprocess.run(
            ["git", "-C", str(target), "fetch", "-q", "--depth", "1", "origin", rev], check=True
        )
        subprocess.run(["git", "-C", str(target), "checkout", "-q", "FETCH_HEAD"], check=True)
    return target


def load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{path.parent.name}_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------
# case setup
# --------------------------------------------------------------------------------------
HEX_CELLS = re.compile(r"(hex\s*\([^)]*\)\s*)\(\s*\d+\s+\d+\s+\d+\s*\)")


def set_block_cells(block_mesh_dict: Path, blocks: list[dict[str, Any]]) -> None:
    """The cells of the ``blockMeshDict``'s hex blocks, in order, from a mesh variant."""
    text = block_mesh_dict.read_text()
    matches = list(HEX_CELLS.finditer(text))
    if len(matches) != len(blocks):
        raise RuntimeError(
            f"{block_mesh_dict}: {len(matches)} hex blocks, variant has {len(blocks)}"
        )
    for match, block in zip(reversed(matches), reversed(blocks)):
        cells = " ".join(str(n) for n in block["cells"])
        text = text[: match.start()] + f"{match.group(1)}({cells})" + text[match.end() :]
    block_mesh_dict.write_text(text)


def apply_overlay(case: Path, overlay: dict[str, Any]) -> None:
    fv_solution = FoamFile(case / "system" / "fvSolution")
    if "PIMPLE" in overlay:
        fv_solution["PIMPLE"] = overlay["PIMPLE"]
    for name in overlay.get("finals", []):
        solver = dict(fv_solution["solvers"][name])
        solver["relTol"] = 0
        fv_solution["solvers"][f"{name}Final"] = solver


def write_decompose_par_dict(case: Path, n: int) -> None:
    path = case / "system" / "decomposeParDict"
    path.write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
        f"numberOfSubdomains {n};\nmethod scotch;\n"
    )


# --------------------------------------------------------------------------------------
# NeoFOAM postProcess tables from the written fields
# --------------------------------------------------------------------------------------
def time_directories(case: Path) -> list[Path]:
    times = []
    for entry in case.iterdir():
        try:
            times.append((float(entry.name), entry))
        except ValueError:
            continue
    return [entry for _, entry in sorted(times)]


def write_tables(case: Path, tables: list[dict[str, Any]], foam: ModuleType) -> None:
    """``postProcessing/<name>.csv`` of each table of ``postProcess.yaml``, from the fields.

    The C++ solvers have no NeoFOAM postProcess, so the tables are computed from the
    written time directories: the pipelines ``box`` (cells whose centre is inside),
    ``rows`` (one row per cell: its centre and value), ``mag``, ``change`` (the cell
    change since the previous write) and ``max``; others raise.
    """
    mesh = foam.PolyMesh.read(case)
    centres, n_cells = mesh.cell_centres, mesh.n_cells
    out = case / "postProcessing"
    out.mkdir(exist_ok=True)
    times = [t for t in time_directories(case) if float(t.name) > 0]
    for table in tables:
        source = table["source"]
        if source.get("type") != "internal":
            raise NotImplementedError(f"table {table['name']}: source {source}")
        rows: list[pd.DataFrame] = []
        previous = foam.read_internal_field(case / "0" / source["field"], n_cells)
        for time in times:
            values = foam.read_internal_field(time / source["field"], n_cells)
            current, cells = values, np.arange(n_cells)
            frame: pd.DataFrame | None = None
            for step in table["pipeline"]:
                kind = step["type"]
                if kind == "box":
                    lo, hi = np.asarray(step["min"]), np.asarray(step["max"])
                    inside = np.all((centres[cells] >= lo) & (centres[cells] <= hi), axis=1)
                    cells, current = cells[inside], current[inside]
                elif kind == "mag":
                    current = np.linalg.norm(current.reshape(len(cells), -1), axis=1)
                elif kind == "change":
                    diff = (values - previous)[cells].reshape(len(cells), -1)
                    current = np.linalg.norm(diff, axis=1)
                elif kind == "max":
                    frame = pd.DataFrame(
                        {"time": [float(time.name)], step["name"]: [current.max()]}
                    )
                elif kind == "rows":
                    data = current.reshape(len(cells), -1)
                    frame = pd.DataFrame(
                        {
                            "time": float(time.name),
                            "x": centres[cells, 0],
                            "y": centres[cells, 1],
                            "z": centres[cells, 2],
                        }
                    )
                    if data.shape[1] == 1:  # a scalar: one column, a vector: <name>_<i>
                        frame[step["name"]] = data[:, 0]
                    else:
                        for i in range(data.shape[1]):
                            frame[f"{step['name']}_{i}"] = data[:, i]
                else:
                    raise NotImplementedError(f"table {table['name']}: pipeline step {kind}")
            if frame is None:
                raise NotImplementedError(f"table {table['name']}: no max or rows step")
            rows.append(frame)
            previous = values
        pd.concat(rows, ignore_index=True).to_csv(out / f"{table['name']}.csv", index=False)


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------
def run(cmd: list[str], cwd: Path, log_name: str) -> None:
    with open(cwd / log_name, "w") as out:
        result = subprocess.run(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0:
        tail = (cwd / log_name).read_text().splitlines()[-40:]
        raise RuntimeError(f"{' '.join(cmd)} failed ({result.returncode}):\n" + "\n".join(tail))


def run_case(case: Path, binary: Path, executor: str, n_procs: int, mpiexec: str) -> None:
    run(["blockMesh"], case, "log.blockMesh")
    solver = [str(binary), "-executor", executor]
    if n_procs > 1:
        write_decompose_par_dict(case, n_procs)
        run(["decomposePar"], case, "log.decomposePar")
        run([mpiexec, "-np", str(n_procs), *solver, "-parallel"], case, "log.solver")
        run(["reconstructPar"], case, "log.reconstructPar")
    else:
        run(solver, case, "log.solver")


def validate(
    spec: Case,
    tutorials: Path,
    work: Path,
    binaries: Path,
    executor: str,
    mesh: str,
    n_procs: int,
    mpiexec: str,
    foam: ModuleType,
    compare: Any,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str]]:
    folder = tutorials / "benchmarks" / spec.benchmark
    benchmark = yaml.safe_load((folder / "benchmark.yaml").read_text())
    case = work / f"{spec.name}-{mesh}-{executor}-np{n_procs}"
    if case.exists():
        shutil.rmtree(case)
    shutil.copytree(folder / "case", case)
    variant = benchmark["dimensions"]["mesh"][mesh]
    set_block_cells(case / "system" / "blockMeshDict", variant["block_mesh_dict_config"]["blocks"])
    apply_overlay(case, spec.overlay)

    log(f"{case.name}: running")
    run_case(case, binaries / spec.solver, executor, n_procs, mpiexec)
    post_process = case / "system" / "postProcess.yaml"
    if post_process.is_file():
        write_tables(case, yaml.safe_load(post_process.read_text())["tables"], foam)
    history = load_module(folder / "metrics.py").metrics(case)
    for table in benchmark.get("collect", {}).get("tables", []):
        path = case / table
        if path.suffix == ".csv" and path.is_file():
            extra = pd.read_csv(path).rename(columns={"time": "Time"})
            history = history.merge(extra, on="Time", how="left", suffixes=("_metrics", ""))
    result = history.tail(1).assign(case=f"{mesh}_{executor}", mesh=mesh, executor=executor)

    snapshot = pd.read_csv(tutorials / "doc" / "_generated" / spec.benchmark / "results.csv")
    snapshot = snapshot[(snapshot["mesh"] == mesh) & (snapshot["executor"] == executor)]
    if snapshot.empty:
        raise RuntimeError(f"{spec.benchmark}: no snapshot row for mesh {mesh}, {executor}")
    keep = ["case", "mesh", "executor", *spec.judged]
    changes = compare(result[keep], snapshot[keep], keys=["mesh", "executor"])
    (case / "results.csv").write_text(result.to_csv(index=False))
    return result, changes, [c for c in snapshot.columns if c in result.columns and c not in keep]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bin", type=Path, required=True, help="the solvers' bin directory")
    parser.add_argument("--executor", default="Serial", choices=["Serial", "CPU", "GPU"])
    parser.add_argument("--np", type=int, default=1, help="MPI ranks (1: serial)")
    parser.add_argument("--work", type=Path, default=Path("build/validation"))
    parser.add_argument(
        "--tutorials", type=Path, help="a neofoam_tutorials checkout (default: fetch TUTORIALS_REV)"
    )
    parser.add_argument(
        "--all-meshes",
        action="store_true",
        help="every mesh variant (default: the benchmark's smoke meshes)",
    )
    parser.add_argument(
        "--only", nargs="*", default=[], help="case names to run, e.g. cavity-neoIcoFoam"
    )
    args = parser.parse_args()

    work = args.work.resolve()
    tutorials = args.tutorials or fetch_tutorials(work / "neofoam_tutorials", TUTORIALS_REV)
    tutorials = tutorials.resolve()
    sys.path.insert(0, str(tutorials / "src"))
    from neofoam_tutorials import foam
    from neofoam_tutorials.suite.changes import FLAGGED, compare

    mpiexec = os.environ.get("MPIEXEC") or "mpirun"
    cases = [c for c in CASES if not args.only or c.name in args.only]
    failures: list[str] = []
    summary: list[str] = []
    for spec in cases:
        benchmark = yaml.safe_load(
            (tutorials / "benchmarks" / spec.benchmark / "benchmark.yaml").read_text()
        )
        meshes = (
            list(benchmark["dimensions"]["mesh"]) if args.all_meshes else benchmark["smoke"]["mesh"]
        )
        for mesh in meshes:
            label = f"{spec.name} {mesh} {args.executor} np{args.np}"
            try:
                result, changes, _ = validate(
                    spec,
                    tutorials,
                    work,
                    args.bin.resolve(),
                    args.executor,
                    mesh,
                    args.np,
                    mpiexec,
                    foam,
                    compare,
                )
            except Exception as error:  # noqa: BLE001 -- report every case, then fail
                failures.append(f"{label}: {error}")
                summary.append(f"| {label} | error | {str(error).splitlines()[0]} |")
                continue
            flagged = [
                c
                for c in changes
                if c["kind"] in FLAGGED
                and not (c["kind"] == "ratio" and c["column"] in ERRORS and c["new"] < c["old"])
            ]
            values = ", ".join(f"{c}={result[c].iloc[0]:.4g}" for c in spec.judged)
            if flagged:
                details = "; ".join(
                    f"{c['column'] or 'case'} {c['kind']} {c['old']} -> {c['new']}" for c in flagged
                )
                failures.append(f"{label}: {details}")
                summary.append(f"| {label} | changed | {details} |")
            else:
                summary.append(f"| {label} | ok | {values} |")
            log(f"{label}: {'changed' if flagged else 'ok'} ({values})")

    report = [
        f"## Validation on neofoam_tutorials@{TUTORIALS_REV[:9]}",
        "",
        "Judged against the published snapshot: a metric changed by more than a factor of 2,",
        "or NaN, fails; an error against a reference fails only when it grows.",
        "",
        "| case | result | metrics |",
        "| --- | --- | --- |",
        *summary,
    ]
    print("\n".join(report))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            out.write("\n".join(report) + "\n")
    for failure in failures:
        print(f"FAILED {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
