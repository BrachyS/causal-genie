"""The reviewer reads the report's prose beside the verdict and the cited entries and only
flags sentences; the harness decides what happens to them (one rewrite, then drop)."""

import json
from pathlib import Path

import pytest
import yaml

from causal_genie.agent.state import RunState
from causal_genie.agent.steps.report import VERDICT_LABELS, draft_report
from causal_genie.llm.client import MODELS_YAML, load_models

GOOD = "Licorice gargle cut sore throat."
PROXY = "Licorice gargle shortened the recovery-room stay."


def sentence(text: str, *cites: str) -> dict:
    return {"text": text, "cites": list(cites)}


def draft(summary: list[dict], limitations=()) -> str:
    """Report model output as JSON."""
    return json.dumps({"summary": summary, "comparison": [], "limitations": list(limitations)})


def flags(*flagged: tuple[str, str]) -> str:
    """Reviewer output as JSON: (sentence id, code) pairs."""
    return json.dumps(
        {"flags": [{"sentence_id": i, "code": c, "reason": "because"} for i, c in flagged]}
    )


def test_a_clean_draft_is_reviewed_once_and_kept(estimated_state: RunState, make_llm) -> None:
    llm, _ = make_llm([draft([sentence(GOOD, "c1", "res1")]), flags()])

    prose = draft_report(estimated_state, llm, review=True)

    assert [s.text for s in prose.summary] == [GOOD]
    assert [(c.prompt_name, c.tier) for c in llm.calls] == [
        ("report", "large"),
        ("review", "review"),
    ]
    assert estimated_state.review_flags == [] and estimated_state.review_dropped == []


def test_reviewer_sees_sentences_verdict_peco_and_only_cited_entries(
    estimated_state: RunState, make_llm
) -> None:
    llm, _ = make_llm([draft([sentence(GOOD, "c1", "res1")]), flags()])

    draft_report(estimated_state, llm, review=True)

    seen = llm.calls[1].user_content
    assert f"[summary[1]] {GOOD}" in seen
    assert VERDICT_LABELS["estimated"] in seen
    assert "Outcome: sore throat 30 min after extubation" in seen
    assert "[c1]" in seen and "[res1]" in seen
    assert "[F-data]" not in seen  # in the ledger but not cited by any sentence


def test_a_flagged_sentence_is_rewritten_once(estimated_state: RunState, make_llm) -> None:
    first = draft([sentence(PROXY, "c1")], limitations=[sentence("One trial only.", "c1")])
    second = draft([sentence(GOOD, "c1")], limitations=[sentence("One trial only.", "c1")])
    llm, _ = make_llm([first, flags(("summary[1]", "outcome_mismatch")), second, flags()])

    prose = draft_report(estimated_state, llm, review=True)

    assert [c.prompt_name for c in llm.calls] == ["report", "review", "report", "review"]
    rewrite = llm.calls[2].user_content
    assert "summary[1]" in rewrite and "outcome_mismatch" in rewrite and PROXY in rewrite
    assert [s.text for s in prose.summary] == [GOOD]
    assert [s.text for s in prose.limitations] == ["One trial only."]
    assert [f.code for f in estimated_state.review_flags] == ["outcome_mismatch"]


def test_a_sentence_still_flagged_after_the_rewrite_is_dropped(
    estimated_state: RunState, make_llm
) -> None:
    same = draft([sentence(PROXY, "c1"), sentence(GOOD, "c1", "res1")])
    llm, _ = make_llm(
        [same, flags(("summary[1]", "overclaims")), same, flags(("summary[1]", "overclaims"))]
    )

    prose = draft_report(estimated_state, llm, review=True)

    assert len(llm.calls) == 4  # one rewrite, one re-review, no more
    assert [s.text for s in prose.summary] == [GOOD]
    assert estimated_state.review_dropped == [PROXY]


def test_a_lint_only_rewrite_is_still_reviewed(estimated_state: RunState, make_llm) -> None:
    bad = draft([sentence("Licorice halves sore throat, a 50% cut.", "c1")])
    llm, _ = make_llm([bad, flags(), draft([sentence(GOOD, "c1")]), flags()])

    draft_report(estimated_state, llm, review=True)

    assert [c.prompt_name for c in llm.calls] == ["report", "review", "report", "review"]


def test_an_invented_sentence_id_is_ignored(estimated_state: RunState, make_llm, caplog) -> None:
    llm, _ = make_llm([draft([sentence(GOOD, "c1", "res1")]), flags(("summary[9]", "overclaims"))])

    prose = draft_report(estimated_state, llm, review=True)

    assert [s.text for s in prose.summary] == [GOOD]
    assert len(llm.calls) == 2  # no rewrite for a sentence that does not exist
    assert estimated_state.review_flags == []
    assert "summary[9]" in caplog.text


def test_review_is_off_by_default(estimated_state: RunState, make_llm) -> None:
    llm, _ = make_llm([draft([sentence(GOOD, "c1", "res1")])])

    draft_report(estimated_state, llm)

    assert [c.prompt_name for c in llm.calls] == ["report"]


def test_review_tier_uses_a_different_model_from_the_report_writer() -> None:
    models = load_models()
    assert models["review"] != models["large"]


def test_a_missing_review_tier_fails_at_load(tmp_path: Path) -> None:
    config = yaml.safe_load(MODELS_YAML.read_text())
    del config["tiers"]["review"]
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(config))

    with pytest.raises(ValueError, match="review"):
        load_models(path)
