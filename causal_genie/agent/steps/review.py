"""The reviewer: a second model reads the report draft beside the verdict and the cited
entries and flags sentences that would mislead a reader. It only flags; `draft_report`
decides what happens to flagged sentences (one rewrite, then drop)."""

import logging

from causal_genie.agent.state import ReportDraft, ReviewFlag, ReviewFlags, RunState, Sentence
from causal_genie.llm.client import LLMClient

log = logging.getLogger(__name__)

SECTIONS = ("summary", "comparison", "limitations")


def sentence_ids(draft: ReportDraft) -> dict[str, Sentence]:
    """Each prose sentence by id, e.g. `summary[1]`: the same names the lint uses."""
    return {
        f"{section}[{i}]": s
        for section in SECTIONS
        for i, s in enumerate(getattr(draft, section), 1)
    }


def review(
    state: RunState, llm: LLMClient, draft: ReportDraft, entries: dict[str, str]
) -> list[ReviewFlag]:
    """Ask the review model to flag misleading sentences. It sees the verdict and certainty
    (the `F-verdict` and `F-certainty` entries), the PECO and only the entries the draft
    cites. Flags naming a sentence id the draft does not have are dropped (logged)."""
    by_id = sentence_ids(draft)
    if not by_id:
        return []
    q = state.query
    peco = (
        f"Population: {q.population}\nExposure: {q.exposure.definition}\n"
        f"Comparator: {q.comparator}\nOutcome: {q.outcome.definition}\n"
        f"Time window: {q.time_window or 'not specified'}\n"
        if q
        else ""
    )
    sentences = "\n".join(f"[{i}] {s.text} (cites: {', '.join(s.cites)})" for i, s in by_id.items())
    cited = dict.fromkeys(c for s in by_id.values() for c in s.cites if c in entries)
    listing = "\n".join(f"[{c}] {entries[c]}" for c in cited)
    user = (
        f"Question: {state.question}\n{peco}\n"
        f"{entries['F-verdict']}\n{entries.get('F-certainty', 'Certainty: not rated')}\n\n"
        f"Sentences:\n{sentences}\n\nCited entries:\n{listing}"
    )
    flags = llm.complete("review", "review", user, ReviewFlags).flags
    kept = []
    for f in flags:
        if f.sentence_id in by_id:
            log.info("review: %s flagged %s: %s", f.sentence_id, f.code, f.reason)
            kept.append(f)
        else:
            log.warning("review: dropped a flag on unknown sentence %s: %s", f.sentence_id, f)
    return kept


def without(draft: ReportDraft, flags: list[ReviewFlag]) -> tuple[ReportDraft, list[str]]:
    """The draft minus the flagged sentences, and the text of those dropped."""
    flagged = {f.sentence_id for f in flags}
    dropped = [s.text for i, s in sentence_ids(draft).items() if i in flagged]
    kept = {
        section: [
            s for i, s in enumerate(getattr(draft, section), 1) if f"{section}[{i}]" not in flagged
        ]
        for section in SECTIONS
    }
    return ReportDraft(**kept), dropped
