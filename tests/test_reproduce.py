"""The report's reproduce snippet reruns a result from the saved run and the data file.

These tests execute snippets the harness generated from fixture data (our own code, never
model output) to check that the snippet really gives the reported number.
"""

import hashlib
import shutil
from pathlib import Path

import pandas as pd
import pytest

from causal_genie.agent.state import Download, Mapping, NodeMapping, Result, RunState
from causal_genie.agent.steps.estimate import estimate_backdoor, estimate_rct
from causal_genie.agent.steps.report import reproduce_snippet, write_report
from causal_genie.tools.derive import node_table
from causal_genie.tools.profile import read_table

FIXTURES = Path(__file__).parent / "fixtures"


def column(node: str, name: str | None = None) -> NodeMapping:
    columns = [name or node]
    return NodeMapping(node=node, columns=columns, derive=None, cutoff=None, categorical=False)


def saved_run(state: RunState, data_file: Path, mapping: Mapping, result: Result, where: Path):
    """Put the run's state.json and its data file in `where`, as a reader would have them."""
    state.mapping = mapping
    state.downloads = [
        Download(
            url=f"https://example.org/{data_file.name}",
            path=f"cache/downloads/{data_file.name}",
            sha256=hashlib.sha256(data_file.read_bytes()).hexdigest(),
            bytes=data_file.stat().st_size,
            retrieved_at="2026-11-26T00:00:00+00:00",
            doi=None,
            license="CC0-1.0",
        )
    ]
    state.results = [result]
    state.verdict = "estimated"
    shutil.copy(data_file, where / data_file.name)
    (where / "state.json").write_text(state.model_dump_json())


def rerun(snippet: str, where: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Run the snippet from `where` and return the result it computes."""
    monkeypatch.chdir(where)
    namespace: dict = {}
    exec(snippet, namespace)  # harness-generated from fixture data in this test
    return namespace["result"]


def test_snippet_reproduces_an_rct_estimate(
    sample_state: RunState, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_file = FIXTURES / "d3_onboarding_ab.csv"
    mapping = Mapping(nodes=[column("new_flow"), column("activated_7d")], unit=None, time=None)
    table = node_table(read_table(data_file), mapping)
    result = estimate_rct(table, "sha", "new_flow", "activated_7d", "risk_difference", {})
    saved_run(sample_state, data_file, mapping, result, tmp_path)

    snippet = reproduce_snippet(sample_state, result)

    assert snippet is not None
    again = rerun(snippet, tmp_path, monkeypatch)
    assert again["estimate"] == pytest.approx(result.outputs["estimate"], abs=1e-12)
    assert again["ci_low"] == pytest.approx(result.outputs["ci_low"], abs=1e-12)
    assert result.outputs["n_treated"] == again["n_treated"]


def test_snippet_reproduces_an_adjusted_estimate(
    sample_state: RunState, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_file = tmp_path / "source" / "obs.csv"
    data_file.parent.mkdir()
    pd.DataFrame(
        {
            "treat": [1, 1, 0, 0, 1, 0, 1, 0, 1, 0],
            "score": [3.0, 4, 1, 2, 5, 1, None, 2, 4, 2],
            "age": [30, 41, 25, 52, 38, 29, 44, 33, 50, 27],
        }
    ).to_csv(data_file, index=False)
    mapping = Mapping(
        nodes=[column("x", "treat"), column("y", "score"), column("c", "age")],
        unit=None,
        time=None,
    )
    table = node_table(read_table(data_file), mapping)
    result = estimate_backdoor(table, "sha", "x", "y", ["c"], "mean_difference", [], {})
    saved_run(sample_state, data_file, mapping, result, tmp_path)

    snippet = reproduce_snippet(sample_state, result)

    assert snippet is not None
    again = rerun(snippet, tmp_path, monkeypatch)
    assert again["estimate"] == pytest.approx(result.outputs["estimate"], abs=1e-12)
    assert again["n"] == result.outputs["n"]


def test_snippet_names_the_data_file_but_no_local_path(sample_state: RunState, tmp_path) -> None:
    data_file = FIXTURES / "d3_onboarding_ab.csv"
    mapping = Mapping(nodes=[column("new_flow"), column("activated_7d")], unit=None, time=None)
    table = node_table(read_table(data_file), mapping)
    result = estimate_rct(table, "sha", "new_flow", "activated_7d", "risk_difference", {})
    saved_run(sample_state, data_file, mapping, result, tmp_path)

    snippet = reproduce_snippet(sample_state, result)

    assert snippet is not None
    assert "https://example.org/d3_onboarding_ab.csv" in snippet
    assert sample_state.downloads[0].sha256 in snippet
    assert "cache/downloads" not in snippet and str(Path.home()) not in snippet
    assert sample_state.run_id in snippet


def test_report_shows_the_snippet_and_old_results_have_none(
    sample_state: RunState, tmp_path: Path
) -> None:
    data_file = FIXTURES / "d3_onboarding_ab.csv"
    mapping = Mapping(nodes=[column("new_flow"), column("activated_7d")], unit=None, time=None)
    table = node_table(read_table(data_file), mapping)
    result = estimate_rct(table, "sha", "new_flow", "activated_7d", "risk_difference", {})
    saved_run(sample_state, data_file, mapping, result, tmp_path)

    report = write_report(sample_state)

    assert "### Reproduce this number" in report and "```python" in report
    assert result.how is not None and result.how in report

    old = result.model_copy(update={"call": None, "how": None})
    sample_state.results = [old]
    assert reproduce_snippet(sample_state, old) is None
    assert "Reproduce this number" not in write_report(sample_state)
