"""Turn a downloaded table into a recorded `Result`, so every reported number has an id.

The `Result` id is a hash of the inputs (data checksum, columns, cutoff or adjustment set,
scale): the same data and choices always give the same id, and any change gives a new one.
Each result also records how it was made (code commit, package lock, the exact tool call and
a plain sentence), so a reader can trace and rerun the number; these never change the id.
"""

import hashlib
import json
import logging
import subprocess
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import pandas as pd

from causal_genie.agent.state import Result
from causal_genie.log import log_step
from causal_genie.tools.stats import backdoor_effect, rct_effect

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[3]


@cache
def git_sha() -> str | None:
    """The checkout's commit, with "-dirty" if it had local changes; None outside a git
    checkout (e.g. an installed package), which is logged."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        log.warning("no git commit recorded on results: %s", e)
        return None
    return out.stdout.strip()


@cache
def lock_hash() -> str | None:
    """sha256 of uv.lock, which pins every package version; None if it isn't there."""
    lock = REPO / "uv.lock"
    if not lock.exists():
        log.warning("no uv.lock at %s; no lock hash recorded on results", lock)
        return None
    return hashlib.sha256(lock.read_bytes()).hexdigest()


def estimate_rct(
    table: pd.DataFrame,
    data_sha256: str,
    exposure: str,
    outcome: str,
    scale: Literal["risk_difference", "mean_difference"],
    mapped_from: dict[str, str],
) -> Result:
    """Estimate a randomized effect from the analysis table (one column per node, cutoffs
    already applied), analyzed as assigned.

    `mapped_from` says which columns each node came from, for the report. Rows missing the
    exposure or outcome are excluded and counted, never silently dropped.
    """
    inputs = {
        "data_sha256": data_sha256,
        "exposure": exposure,
        "outcome": outcome,
        "scale": scale,
        "mapped_from": mapped_from,
    }
    with log_step("estimate", **inputs) as rec:
        data = table[[exposure, outcome]].dropna()
        outputs = rct_effect(data, exposure, outcome, scale) | {
            "rows": len(table),
            "rows_excluded_missing": len(table) - len(data),
            "mapped_from": mapped_from,
        }
        rec["output"] = outputs
        args = {"treatment": exposure, "outcome": outcome, "scale": scale}
        n_missing = len(table) - len(data)
        how = (
            f"{scale.replace('_', ' ').capitalize()} between {outputs['n_treated']} treated "
            f"and {outputs['n_control']} control rows, analyzed as assigned, with a "
            f"{outputs['level']:.0%} {outputs['method']} interval; {rows(n_missing)} missing "
            "the exposure or outcome left out."
        )
        return result("rct_effect", inputs, outputs, args, how)


def rows(n: int) -> str:
    return f"{n} row" if n == 1 else f"{n} rows"


def result(tool: str, inputs: dict, outputs: dict, args: dict, how: str) -> Result:
    """A `Result` whose id is a hash of the inputs, so the same choices give the same id,
    with how it was made: `args` are the tool's arguments other than the table."""
    inputs_hash = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return Result(
        id=f"res-{inputs_hash[:8]}",
        tool=tool,
        tool_version=version("causal-genie"),
        inputs_hash=inputs_hash,
        outputs=outputs,
        git_sha=git_sha(),
        lock_hash=lock_hash(),
        call={"function": f"causal_genie.tools.stats.{tool}", "args": args},
        how=how,
    )


def estimate_backdoor(
    table: pd.DataFrame,
    data_sha256: str,
    exposure: str,
    outcome: str,
    adjust_for: list[str],
    scale: Literal["risk_difference", "mean_difference", "odds_ratio"],
    precision: list[str],
    mapped_from: dict[str, str],
    cluster: str | None = None,
) -> Result:
    """Estimate an observational effect from the analysis table (one column per node),
    adjusting for the backdoor set from `identify` plus the `precision` variables (causes of
    the outcome only), which are recorded apart so the report does not call them confounders.
    With `cluster` (see `cluster_column`), standard errors are cluster-robust by that column.

    Rows missing any used column are excluded and counted, never silently dropped.
    """
    inputs = {
        "data_sha256": data_sha256,
        "exposure": exposure,
        "outcome": outcome,
        "adjust_for": adjust_for,
        "precision": precision,
        "scale": scale,
        "mapped_from": mapped_from,
    }
    if cluster is not None:  # only when set, so earlier results keep their ids
        inputs["cluster"] = cluster
    with log_step("estimate", **inputs) as rec:
        covariates = [*adjust_for, *precision]
        used = [exposure, outcome, *covariates, *([cluster] if cluster else [])]
        data = table[used].dropna()
        outputs = backdoor_effect(data, exposure, outcome, covariates, scale, cluster=cluster) | {
            "clustered_by": cluster,
            "adjusted_for": adjust_for,
            "precision": precision,
            "rows": len(table),
            "rows_excluded_missing": len(table) - len(data),
            "mapped_from": mapped_from,
        }
        rec["output"] = outputs
        args = {
            "treatment": exposure,
            "outcome": outcome,
            "adjust_for": covariates,
            "scale": scale,
            "cluster": cluster,
        }
        adjusting = f", adjusting for {', '.join(covariates)}" if covariates else ", unadjusted"
        clustered = f", standard errors clustered by {cluster}" if cluster else ""
        how = (
            f"Regression of {outcome} on {exposure}{adjusting} ({outputs['method']}"
            f"{clustered}), on {rows(len(data))}; "
            f"{rows(len(table) - len(data))} with a missing value left out."
        )
        return result("backdoor_effect", inputs, outputs, args, how)


def cluster_column(table: pd.DataFrame, time: str | None) -> str | None:
    """The time column if several rows share a time value (e.g. one row per state per day),
    since rows on one date share that date's exposure and are not independent; else None."""
    if time is not None and table[time].duplicated().any():
        return time
    return None
