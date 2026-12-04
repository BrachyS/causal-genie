"""Mapping step (PRD M6): which columns of the accepted table hold which DAG nodes.

The small model proposes the mapping from column names and summaries only (rows never go to a
model), starting from data discovery's coverage guess. The harness then checks it: columns
must exist, derive rules must come from the fixed menu with the inputs they need, and only
DAG nodes count. On runs since T14.12 a cutoff must also cite a documented study definition
that states its number, and a numeric outcome stays numeric when the question asks for a
mean difference; a refused cutoff leaves the column as is, or the node unmapped. The user
confirms; with nobody to ask, the mapping is kept but marked unconfirmed so the report can
say so.
"""

import logging
import re
from collections.abc import Callable

from causal_genie.agent.state import Claim, Mapping, NodeMapping, RunState
from causal_genie.agent.steps.data import dag_nodes, paper_key
from causal_genie.llm.client import LLMClient
from causal_genie.log import log_step
from causal_genie.tools.derive import DATE_RULES

log = logging.getLogger(__name__)


def unmapped(node: str) -> NodeMapping:
    return NodeMapping(
        node=node, columns=[], derive=None, cutoff=None, categorical=False, level=None
    )


def check_node(m: NodeMapping, columns: set[str]) -> NodeMapping:
    """The node as proposed if its columns exist and fit its rule; otherwise unmapped (logged)."""
    if unknown := [c for c in m.columns if c not in columns]:
        problem = f"unknown columns {unknown}"
    elif m.derive in DATE_RULES and len(m.columns) not in (0, 1, 3):
        problem = f"rule {m.derive} needs one date column or year, month, day"
    elif m.derive == "cutoff" and (m.cutoff is None or not m.columns):
        problem = "rule cutoff needs columns and a cutoff value"
    elif m.derive == "equals" and (m.level is None or len(m.columns) != 1):
        problem = "rule equals needs one column and a level"
    elif m.derive is None and len(m.columns) > 1:
        problem = f"several columns {m.columns} but no rule to combine them"
    else:
        return m
    log.warning("mapping: %s unmapped: %s", m.node, problem)
    return unmapped(m.node)


def check_mapping(proposed: Mapping, nodes: list[str], columns: list[str]) -> Mapping:
    """One checked entry per DAG node, in DAG order; unknown nodes and panel columns dropped."""
    given = {m.node: m for m in proposed.nodes}
    if extra := sorted(set(given) - set(nodes)):
        log.warning("mapping: ignored nodes not in the DAG %s", extra)
    names = set(columns)
    panel = {}
    for role, column in (("unit", proposed.unit), ("time", proposed.time)):
        if column is not None and column not in names:
            log.warning("mapping: %s column %r not in the table", role, column)
            column = None
        panel[role] = column
    checked = [check_node(given[n], names) if n in given else unmapped(n) for n in nodes]
    return Mapping(nodes=checked, unit=panel["unit"], time=panel["time"])


def definitions(state: RunState) -> dict[str, Claim]:
    """Ledger claims a cutoff may cite: a definition from the accepted table's own paper
    (read by the paper step), its quote found in the paper's text."""
    accepted = next((c for c in state.datasets if c.accepted), None)
    key = paper_key(accepted) if accepted else None
    return {
        c.id: c
        for c in state.claims
        if c.kind == "definition"
        and c.status == "documented"
        and c.grounding == "quote_found"
        and key is not None
        and c.id.startswith(f"{key}-")
    }


def states_number(quote: str, number: float) -> bool:
    """Whether the quote writes `number` (e.g. 0 in "any pain score greater than 0")."""
    return any(float(n) == number for n in re.findall(r"\d+(?:\.\d+)?", quote.replace(",", "")))


def check_cutoffs(mapping: Mapping, state: RunState) -> Mapping:
    """The mapping with every cutoff the harness can't back refused (T14.12): on the outcome
    when the question asks for a mean difference, or anywhere when the cited definition is
    missing or doesn't state the number. Better no cutoff than a guessed one. A refused
    node keeps its one column as is; an exposure (which must be yes/no) or a node built
    from several columns is left unmapped. Each refusal is logged."""
    assert state.query is not None
    cited = definitions(state)
    checked, refused = [], []
    for m in mapping.nodes:
        claim = cited.get(m.cutoff_claim or "")
        if m.derive != "cutoff":
            checked.append(m)
            continue
        assert m.cutoff is not None
        if m.node == state.query.outcome.name and state.query.effect_scale == "mean_difference":
            problem = "cutoff dropped: the question asks for a mean_difference"
        elif claim is None:
            problem = f"cutoff refused: {m.cutoff:g} cites no documented study definition"
        elif not states_number(claim.quote or "", m.cutoff):
            problem = f"cutoff refused: {m.cutoff:g} is not in {claim.id}'s quote"
        else:
            checked.append(m)
            continue
        refused.append(f"{m.node}: {problem} ({source(m)})")
        log.warning("mapping: %s", refused[-1])
        if m.node == state.query.exposure.name or len(m.columns) != 1:
            checked.append(unmapped(m.node))
        else:
            checked.append(
                m.model_copy(update={"derive": None, "cutoff": None, "cutoff_claim": None})
            )
    return mapping.model_copy(update={"nodes": checked, "refused": refused})


def words_of(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def match_levels(mapping: Mapping, state: RunState) -> Mapping:
    """The mapping with each `equals` level the model guessed set to the one label of its
    column it names (e.g. "high_CO2" → "High": the label's words are all in the guess, or
    the guess's in the label), checked against the profile's labels. With no label or
    several matching, the guess stays, so `equals` finds no rows and the node is left out."""
    assert state.profile is not None
    labels = {c.name: c.labels for c in state.profile.columns if c.labels}
    nodes = []
    for m in mapping.nodes:
        options = labels.get(m.columns[0]) if m.derive == "equals" and m.columns else None
        if options is None or m.level is None or m.level in options:
            nodes.append(m)
            continue
        guess = words_of(m.level)
        found = [o for o in options if (w := words_of(o)) and (w <= guess or guess <= w)]
        if len(found) == 1:
            log.info("mapping: %s level %r matched to the label %r", m.node, m.level, found[0])
            m = m.model_copy(update={"level": found[0]})
        else:
            log.warning("mapping: %s level %r matches %s of %s", m.node, m.level, found, options)
        nodes.append(m)
    return mapping.model_copy(update={"nodes": nodes})


def experiment_exposure(mapping: Mapping, state: RunState) -> Mapping:
    """The mapping with the exposure set by the paper's experiment (control level vs its
    treatment levels), not by the model: the harness checked the levels against the paper."""
    assert state.query is not None and state.experiment is not None
    e = state.experiment
    exposure = NodeMapping(
        node=state.query.exposure.name,
        columns=[e.exposure_column],
        derive=None,
        cutoff=None,
        categorical=False,
        control=e.control,
        treatments=e.treatments,
    )
    log.info("mapping: %s set by the paper's experiment: %s", exposure.node, source(exposure))
    nodes = [exposure if m.node == exposure.node else m for m in mapping.nodes]
    return mapping.model_copy(update={"nodes": nodes})


def source(m: NodeMapping) -> str:
    """Where a node's values come from, e.g. `pain > 0` or `full_moon(date)`."""
    if not m.columns:
        return "(not in the table)"
    if m.control is not None:
        treated = ", ".join(f"{t:g}" for t in m.treatments)
        return f"{m.columns[0]}: {m.control:g} (control) vs {treated}"
    if m.derive == "cutoff":
        if len(m.columns) == 1:
            return f"{m.columns[0]} > {m.cutoff:g}"
        return f"any of {', '.join(m.columns)} > {m.cutoff:g}"
    if m.derive == "equals":
        return f"{m.columns[0]} = {m.level}"
    if m.derive is not None:
        return f"{m.derive}({', '.join(m.columns)})"
    return m.columns[0] + (" (categories)" if m.categorical else "")


def describe(m: NodeMapping) -> str:
    """One mapping line for the user, e.g. `sore_throat ← pain > 0`."""
    return f"{m.node} ← {source(m)}"


def map_columns(
    state: RunState, llm: LLMClient, ask: Callable[[str], str] | None
) -> Mapping | None:
    """Propose, check and confirm the column ↔ node mapping; saved on `state.mapping`.

    Returns None when the user declines it.
    """
    assert state.query is not None and state.profile is not None
    nodes = dag_nodes(state)
    accepted = next(c for c in state.datasets if c.accepted)
    guess = "\n".join(f"- {n}: {accepted.coverage.get(n) or '(none)'}" for n in nodes)
    # Short category labels go to the model on new runs, never for the user's own table.
    show_labels = state.paper_design and accepted.source != "user"
    columns = "\n".join(
        f"- {c.name} ({c.dtype}; {c.missing} missing; {c.unique} distinct"
        + (f"; min {c.min:g}, max {c.max:g}, mean {c.mean:g}" if c.mean is not None else "")
        + (f"; values: {', '.join(c.labels)}" if show_labels and c.labels else "")
        + ")"
        for c in state.profile.columns
    )
    user = (
        f"Exposure: {state.query.exposure.name} ({state.query.exposure.definition})\n"
        f"Outcome: {state.query.outcome.name} ({state.query.outcome.definition})\n"
        f"Population: {state.query.population}\n"
        f"DAG nodes: {', '.join(nodes)}\n\n"
        f"Earlier coverage guess:\n{guess}\n\n"
        f"Table: {accepted.title}, {state.profile.rows} rows\nColumns:\n{columns}"
    )
    if state.paper_design:
        cited = "\n".join(f"- {c.id}: {c.quote}" for c in definitions(state).values())
        user += (
            f"\n\nEffect scale: {state.query.effect_scale}\n"
            f"Study definitions a cutoff may cite:\n{cited or '(none: give no cutoff)'}"
        )
    with log_step("map", nodes=nodes, table=accepted.url) as rec:
        proposed = llm.complete("small", "map", user, Mapping)
        mapping = check_mapping(proposed, nodes, [c.name for c in state.profile.columns])
        if state.paper_design:
            mapping = check_cutoffs(mapping, state)
            mapping = match_levels(mapping, state)
        if state.experiment is not None:
            mapping = experiment_exposure(mapping, state)
        rec["output"] = mapping.model_dump()
    if ask is None:
        log.warning("mapping not confirmed: no user to ask")
        state.mapping, state.mapping_confirmed = mapping, False
        return mapping
    lines = "\n".join(f"  {describe(m)}" for m in mapping.nodes)
    panel = f"\n  panel: unit = {mapping.unit}, time = {mapping.time}" if mapping.unit else ""
    reply = ask(f"Column mapping for {accepted.title}:\n{lines}{panel}\nUse this mapping? (yes/no)")
    if not reply.strip().lower().startswith("y"):
        log.info("mapping declined by the user: %r", reply)
        state.mapping, state.mapping_confirmed = None, False
        return None
    state.mapping, state.mapping_confirmed = mapping, True
    return mapping
