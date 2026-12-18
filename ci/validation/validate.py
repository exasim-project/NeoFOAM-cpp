#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 NeoFOAM authors
#
# SPDX-License-Identifier: Unlicense
"""Validate the C++ solvers in four categories and write a validation report.

* ``smoke`` -- every solver starts and runs 5 steps without crashing, its fields finite;
  60 s per case, 10 min for the category;
* ``parity`` -- each solver against OpenFOAM's on the same case and numerics, every linear
  system solved to round-off: the final U and p (and turbulence fields) must agree to
  :data:`TOLERANCE`; 30 min;
* ``regression`` -- one challenging case (laminar pitzDaily, separating shear layer) through
  linearUpwind and central (CDS) convection and Euler (BDF1) and backward (BDF2) time
  stepping, each against OpenFOAM with the same schemes; 20 min;
* ``parallel`` -- the decomposed run (``--np`` ranks) against the serial one; 15 min.

The cases (``cases.py``) come from https://github.com/exasim-project/neofoam_tutorials (a
pinned commit) and this repository's tutorials. A case with a known difference to OpenFOAM
is reported but does not fail the run. Every run writes ``validation-report.md`` and
``validation-report.json`` to the work directory (and the Markdown to
``$GITHUB_STEP_SUMMARY``); the exit code is 1 if a category failed.

Needs numpy and foamlib, and OpenFOAM sourced. Example::

    python3 ci/validation/validate.py --bin build/develop/bin
    python3 ci/validation/validate.py --bin build/develop/bin --category smoke parity
    python3 ci/validation/validate.py --bin build/develop/bin --executor GPU --np 2
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from foamlib import FoamFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases as validation_cases  # noqa: E402
import report  # noqa: E402
from cases import Case, run_tool, setup, source_dir  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TUTORIALS_URL = "https://github.com/exasim-project/neofoam_tutorials.git"
#: the neofoam_tutorials commit the cases come from
TUTORIALS_REV = "ac17ede5b739c093bb113a21db5194fe1470bb90"
#: the largest relative difference of a compared field (L-infinity over the cells, relative
#: to the reference's largest magnitude; p as the deviation from its mean)
TOLERANCE = 1e-6


@dataclass
class Result:
    """The outcome of one case."""

    category: str
    case: str
    solver: str
    reference: str
    status: str  # pass, fail, known deviation, timeout, crash, error, skipped
    seconds: float = 0.0
    details: str = ""
    differences: dict[str, float] = field(default_factory=dict)


@dataclass
class Settings:
    binaries: Path
    tutorials: Path
    work: Path
    executor: str
    ranks: int
    mpiexec: str


class Crash(RuntimeError):
    """A solver died from a signal (segmentation fault, floating point exception)."""


# --------------------------------------------------------------------------------------
# runs
# --------------------------------------------------------------------------------------
def _signal_name(code: int) -> str:
    number = -code if code < 0 else code - 128
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def run_solver(cmd: list[str], cwd: Path, deadline: float) -> None:
    """Run a solver, its output in ``cwd/log.solver``; raise :class:`Crash` on a signal."""
    with open(cwd / "log.solver", "w") as out:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=out,
            stderr=subprocess.STDOUT,
            timeout=max(deadline - time.monotonic(), 1),
            check=False,
        )
    if result.returncode == 0:
        return
    tail = "\n".join((cwd / "log.solver").read_text(errors="replace").splitlines()[-15:])
    if result.returncode < 0 or result.returncode > 128:
        raise Crash(f"{Path(cmd[0]).name} died from {_signal_name(result.returncode)}:\n{tail}")
    raise RuntimeError(f"{Path(cmd[0]).name} exited with {result.returncode}:\n{tail}")


def last_time(case_dir: Path) -> Path:
    times = []
    for entry in case_dir.iterdir():
        try:
            times.append((float(entry.name), entry))
        except ValueError:
            continue
    return max(times)[1]


def internal_field(time_dir: Path, name: str) -> np.ndarray:
    values = np.asarray(FoamFile(time_dir / name)["internalField"], dtype=float)
    return values.reshape(len(values), -1) if values.ndim else values.reshape(1, 1)


def relative_difference(name: str, values: np.ndarray, reference: np.ndarray) -> float:
    if values.shape != reference.shape:
        values, reference = np.broadcast_arrays(values, reference)
    if name.startswith("p"):  # pressure is defined up to a constant
        values, reference = values - values.mean(), reference - reference.mean()
    scale = np.linalg.norm(reference, axis=1).max()
    difference = np.linalg.norm(values - reference, axis=1).max()
    return float(difference / scale) if scale > 0 else float(difference)


def compare(case: Case, ours: Path, theirs: Path) -> dict[str, float]:
    """The relative difference per field at the two runs' last times."""
    a, b = last_time(ours), last_time(theirs)
    if abs(float(a.name) - float(b.name)) > 1e-9 * max(1.0, abs(float(b.name))):
        raise RuntimeError(f"the runs ended at different times: {a.name} and {b.name}")
    return {
        name: relative_difference(name, internal_field(a, name), internal_field(b, name))
        for name in case.fields
    }


def judge(case: Case, differences: dict[str, float]) -> tuple[str, str]:
    worst = max(differences.values())
    if case.known_deviation:
        if worst <= TOLERANCE:
            return "pass", f"known deviation no longer reproduces: {case.known_deviation}"
        if worst > case.deviation_bound:
            return "fail", (
                f"max relative difference {worst:.2e} grew beyond the known deviation's bound "
                f"{case.deviation_bound:g}: {case.known_deviation}"
            )
        return "known deviation", case.known_deviation
    if worst <= TOLERANCE:
        return "pass", ""
    return "fail", f"max relative difference {worst:.2e} > {TOLERANCE:g}"


def decompose(case_dir: Path, ranks: int) -> None:
    (case_dir / "system" / "decomposeParDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
        f"numberOfSubdomains {ranks};\nmethod scotch;\n"
    )
    run_tool(["decomposePar", "-force"], case_dir, "log.decomposePar")


# --------------------------------------------------------------------------------------
# categories
# --------------------------------------------------------------------------------------
def _solver_cmd(case: Case, s: Settings) -> list[str]:
    return [str(s.binaries / case.solver), "-executor", s.executor]


def run_smoke(case: Case, s: Settings, deadline: float) -> Result:
    run = s.work / "smoke" / case.name
    setup(case, source_dir(case, s.tutorials, REPO), run, s.executor)
    run_solver(_solver_cmd(case, s), run, deadline)
    final = last_time(run)
    result = Result("smoke", case.name, case.solver, "", "pass", details=f"{case.steps} steps")
    if float(final.name) <= 0:
        result.status, result.details = "fail", "no time step written"
        return result
    bad = [name for name in case.fields if not np.isfinite(internal_field(final, name)).all()]
    if bad:
        result.status, result.details = "fail", f"not finite after {case.steps} steps: {bad}"
    return result


def run_against_openfoam(category: str) -> Callable[[Case, Settings, float], Result]:
    def run(case: Case, s: Settings, deadline: float) -> Result:
        base = s.work / category / case.name
        ours, theirs = base / "neofoam", base / "openfoam"
        shutil.rmtree(base, ignore_errors=True)
        setup(case, source_dir(case, s.tutorials, REPO), ours, s.executor)
        shutil.copytree(ours, theirs)
        run_solver(_solver_cmd(case, s), ours, deadline)
        run_solver([case.openfoam], theirs, deadline)
        differences = compare(case, ours, theirs)
        status, details = judge(case, differences)
        return Result(
            category, case.name, case.solver, case.openfoam, status, 0, details, differences
        )

    return run


def run_parallel(case: Case, s: Settings, deadline: float) -> Result:
    base = s.work / "parallel" / case.name
    serial, parallel = base / "serial", base / f"np{s.ranks}"
    shutil.rmtree(base, ignore_errors=True)
    setup(case, source_dir(case, s.tutorials, REPO), serial, s.executor)
    shutil.copytree(serial, parallel)
    run_solver(_solver_cmd(case, s), serial, deadline)
    decompose(parallel, s.ranks)
    cmd = [s.mpiexec, "-np", str(s.ranks), *_solver_cmd(case, s), "-parallel"]
    run_solver(cmd, parallel, deadline)
    run_tool(["reconstructPar", "-latestTime"], parallel, "log.reconstructPar")
    differences = compare(case, parallel, serial)
    status, details = judge(case, differences)
    return Result("parallel", case.name, case.solver, "serial run", status, 0, details, differences)


@dataclass(frozen=True)
class Category:
    cases: list[Case]
    budget: float  # seconds for the whole category
    case_timeout: float  # seconds for one case
    run: Callable[[Case, Settings, float], Result]
    description: str


CATEGORIES = {
    "smoke": Category(
        validation_cases.SMOKE,
        600,
        60,
        run_smoke,
        "every solver runs 5 steps without crashing, its fields finite",
    ),
    "parity": Category(
        validation_cases.PARITY,
        1800,
        900,
        run_against_openfoam("parity"),
        f"against OpenFOAM on the same case and numerics, to {TOLERANCE:g}",
    ),
    "regression": Category(
        validation_cases.REGRESSION,
        1200,
        600,
        run_against_openfoam("regression"),
        f"linearUpwind/CDS x BDF1/BDF2 against OpenFOAM with the same schemes, to {TOLERANCE:g}",
    ),
    "parallel": Category(
        validation_cases.PARALLEL,
        900,
        600,
        run_parallel,
        f"the decomposed run against the serial one, to {TOLERANCE:g}",
    ),
}


def run_case(name: str, category: Category, case: Case, s: Settings, remaining: float) -> Result:
    start = time.monotonic()
    timeout = min(category.case_timeout, remaining)
    reference = case.openfoam if name in ("parity", "regression") else ""
    result = Result(name, case.name, case.solver, reference, "error")
    try:
        result = category.run(case, s, start + timeout)
    except subprocess.TimeoutExpired:
        result.status, result.details = "timeout", f"over {timeout:.0f} s"
    except Crash as error:
        result.status, result.details = "crash", str(error)
    except Exception as error:  # noqa: BLE001 -- report every case, then fail
        result.details = str(error)
    result.seconds = time.monotonic() - start
    return result


def run_category(name: str, category: Category, s: Settings, only: list[str]) -> list[Result]:
    results: list[Result] = []
    spent = 0.0
    for case in category.cases:
        if only and case.name not in only:
            continue
        if spent >= category.budget:
            results.append(
                Result(name, case.name, case.solver, "", "skipped", details="time budget used up")
            )
            continue
        result = run_case(name, category, case, s, category.budget - spent)
        spent += result.seconds
        results.append(result)
        first = result.details.splitlines()[0] if result.details else ""
        print(f"[{name}] {case.name}: {result.status} ({result.seconds:.0f} s) {first}", flush=True)
    return results


def fetch_tutorials(target: Path, rev: str) -> Path:
    git = ["git", "-C", str(target)]
    if not (target / ".git").is_dir():
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(target)], check=True)
        subprocess.run([*git, "remote", "add", "origin", TUTORIALS_URL], check=True)
    head = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    if head != rev:
        subprocess.run([*git, "fetch", "-q", "--depth", "1", "origin", rev], check=True)
        subprocess.run([*git, "checkout", "-q", "FETCH_HEAD"], check=True)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bin", type=Path, required=True, help="the solvers' bin directory")
    parser.add_argument("--category", nargs="+", choices=list(CATEGORIES), default=list(CATEGORIES))
    parser.add_argument("--executor", default="Serial", choices=["Serial", "CPU", "GPU"])
    parser.add_argument("--np", type=int, default=2, help="MPI ranks of the parallel category")
    parser.add_argument("--work", type=Path, default=REPO / "build" / "validation")
    parser.add_argument("--tutorials", type=Path, help="a neofoam_tutorials checkout")
    parser.add_argument("--only", nargs="*", default=[], help="run only these case names")
    parser.add_argument("--skip", nargs="*", default=[], help="leave out these case names")
    args = parser.parse_args()

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    tutorials = args.tutorials or fetch_tutorials(work / "neofoam_tutorials", TUTORIALS_REV)
    mpiexec = os.environ.get("MPIEXEC") or "mpirun"
    s = Settings(args.bin.resolve(), tutorials.resolve(), work, args.executor, args.np, mpiexec)
    results: list[Result] = []
    for name in args.category:
        category = CATEGORIES[name]
        kept = [case for case in category.cases if case.name not in args.skip]
        category = Category(
            kept, category.budget, category.case_timeout, category.run, category.description
        )
        results += run_category(name, category, s, args.only)

    meta = report.metadata(REPO, TUTORIALS_REV, args.executor, args.np)
    categories = {n: (CATEGORIES[n].budget, CATEGORIES[n].description) for n in args.category}
    markdown, failed = report.write(work, [asdict(r) for r in results], categories, meta)
    print(markdown)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            out.write(markdown + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
