# SPDX-FileCopyrightText: 2026 NeoFOAM authors
#
# SPDX-License-Identifier: Unlicense
"""The validation report: ``validation-report.md`` and ``validation-report.json``.

Per category the cases' outcomes, the time against the category's budget and whether it
passed; per case the solver, what it was compared with, the largest relative difference
per field and the time. A category fails on a failed, crashed, timed-out or skipped case,
or when it took longer than its budget; a known deviation is listed, not failed.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

FAILING = ("fail", "crash", "timeout", "error", "skipped")
ICONS = {
    "pass": "✅",
    "known deviation": "⚠️",
    "fail": "❌",
    "crash": "💥",
    "timeout": "⏱️",
    "error": "❌",
    "skipped": "⏭️",
}


def metadata(repo: Path, tutorials_rev: str, executor: str, ranks: int) -> dict[str, str]:
    """What the run was: the commit, OpenFOAM, the executor, the machine."""
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "commit": commit or "unknown",
        "openfoam": os.environ.get("WM_PROJECT_VERSION", "unknown"),
        "executor": executor,
        "ranks (parallel)": str(ranks),
        "neofoam_tutorials": tutorials_rev[:9],
        "machine": f"{platform.system()} {platform.machine()}",
        "runner": os.environ.get("CI_RUNNER_DESCRIPTION") or os.environ.get("RUNNER_NAME", ""),
    }


def _differences(row: dict[str, Any]) -> str:
    return ", ".join(f"{name} {value:.1e}" for name, value in row["differences"].items())


def _summary(rows: list[dict[str, Any]], budget: float) -> dict[str, Any]:
    seconds = sum(r["seconds"] for r in rows)
    counts = {status: sum(r["status"] == status for r in rows) for status in ICONS}
    failed = any(counts[s] for s in FAILING) or seconds > budget
    return {
        "cases": len(rows),
        "seconds": round(seconds, 1),
        "budget": budget,
        "over_budget": seconds > budget,
        "counts": {k: v for k, v in counts.items() if v},
        "passed": not failed,
    }


def _category_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| case | solver | compared with | result | time [s] | max relative difference | details |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        details = r["details"].splitlines()[0] if r["details"] else ""
        lines.append(
            f"| {r['case']} | {r['solver']} | {r['reference']} | {ICONS[r['status']]} "
            f"{r['status']} | {r['seconds']:.0f} | {_differences(r)} | {details} |"
        )
    return lines


def write(
    out: Path,
    rows: list[dict[str, Any]],
    categories: dict[str, tuple[float, str]],
    meta: dict[str, str],
) -> tuple[str, bool]:
    """Write the report to ``out``; return its Markdown and whether a category failed."""
    summaries = {
        name: _summary([r for r in rows if r["category"] == name], budget)
        for name, (budget, _) in categories.items()
    }
    failed = not all(s["passed"] for s in summaries.values())
    lines = [
        f"# Validation report {'❌ failed' if failed else '✅ passed'}",
        "",
        " · ".join(f"**{key}** {value}" for key, value in meta.items() if value),
        "",
        "| category | what it checks | cases | result | time / budget [s] |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, (budget, description) in categories.items():
        s = summaries[name]
        counts = ", ".join(f"{n} {status}" for status, n in s["counts"].items())
        over = " (over budget)" if s["over_budget"] else ""
        mark = "✅" if s["passed"] else "❌"
        lines.append(
            f"| {mark} {name} | {description} | {s['cases']} | {counts} | "
            f"{s['seconds']:.0f} / {budget:.0f}{over} |"
        )
    for name in categories:
        lines += [
            "",
            f"## {name}",
            "",
            *_category_table([r for r in rows if r["category"] == name]),
        ]
    problems = [r for r in rows if r["status"] in FAILING or r["status"] == "known deviation"]
    if problems:
        lines += ["", "## Details", ""]
        for r in problems:
            lines += [f"**{r['category']} / {r['case']}** ({r['status']})", "", "```"]
            lines += [r["details"] or "(no details)", "```", ""]
    markdown = "\n".join(lines) + "\n"
    (out / "validation-report.md").write_text(markdown)
    payload = {"meta": meta, "passed": not failed, "categories": summaries, "cases": rows}
    (out / "validation-report.json").write_text(json.dumps(payload, indent=2) + "\n")
    return markdown, failed
