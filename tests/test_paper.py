import json
from typing import cast

import pytest
from conftest import FakeTavily
from tavily import TavilyClient

from causal_genie.agent.state import (
    ColumnProfile,
    DatasetCandidate,
    ExtractCall,
    PaperDesign,
    RunState,
    TableProfile,
)
from causal_genie.agent.steps.paper import read_paper_design
from causal_genie.tools.search import Searcher

PAPER = (
    "Methods. Patients gargled licorice or sugar water. Sore throat was defined as any throat "
    "pain score greater than 0 on an 11-point scale, 30 minutes after extubation."
)
QUOTE = "Sore throat was defined as any throat pain score greater than 0"


class PaperTavily(FakeTavily):
    """Fake Tavily whose extract returns the paper's methods, or fails for `failing` URLs."""

    def __init__(self, failing: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.failing = failing

    def extract(self, urls: list[str], **kwargs) -> dict:
        self.requests.append({"urls": urls, **kwargs})
        if urls[0] in self.failing:
            return {"results": [], "failed_results": [{"url": urls[0], "error": "blocked"}]}
        return {"results": [{"url": urls[0], "raw_content": PAPER}]}


def defined(outcome: tuple[str, str] | None = None, exposure: tuple[str, str] | None = None):
    """Paper-design model output: (definition, quote) for the outcome and the exposure."""

    def one(d):
        return None if d is None else {"definition": d[0], "quote": d[1]}

    return json.dumps({"outcome": one(outcome), "exposure": one(exposure)})


@pytest.fixture
def linked_state(sample_state: RunState) -> RunState:
    """D1 after data: the accepted table is the data of included study s1."""
    sample_state.paper_design = True
    sample_state.claims = []
    sample_state.datasets = [
        DatasetCandidate(
            url="https://example.org/licorice.csv",
            host="example.org",
            license="CC0",
            access="open",
            coverage={},
            score=1.0,
            rejected_reason=None,
            source="paper",
            title="licorice",
            description="",
            accepted=True,
            study_id="s1",
        )
    ]
    sample_state.profile = TableProfile(
        rows=8,
        columns=[
            ColumnProfile(name=n, dtype="int64", missing=0, unique=2, min=0, max=10, mean=1)
            for n in ("treat", "pacu30min_throatPain")
        ],
    )
    return sample_state


def searcher(tavily: PaperTavily) -> Searcher:
    return Searcher(cast(TavilyClient, tavily))


def test_the_tables_paper_gives_a_documented_definition_with_its_quote(
    make_llm, linked_state
) -> None:
    llm, fake = make_llm([defined(outcome=("any throat pain > 0", QUOTE))])
    tavily = PaperTavily()

    read_paper_design(linked_state, llm, searcher(tavily))

    (claim,) = linked_state.claims
    assert claim.id == "s1-outcome_definition"
    assert (claim.kind, claim.study_id, claim.quote) == ("definition", "s1", QUOTE)
    assert (claim.status, claim.grounding) == ("documented", "quote_found")
    assert tavily.requests[0]["urls"] == ["https://pubmed.ncbi.nlm.nih.gov/23921656"]
    user = fake.requests[0]["messages"][1]["content"]
    assert "<<<SOURCE" in user and "11-point scale" in user and "sore_throat" in user


def test_a_quote_not_in_the_paper_stays_unresolved(make_llm, linked_state) -> None:
    llm, _ = make_llm([defined(exposure=("0.5 g licorice", "licorice 0.5 g in 30 ml water"))])

    read_paper_design(linked_state, llm, searcher(PaperTavily()))

    (claim,) = linked_state.claims
    assert claim.id == "s1-exposure_definition"
    assert (claim.status, claim.grounding) == ("unresolved", "quote_not_found")


def test_the_doi_page_is_tried_when_the_study_page_fails(make_llm, linked_state) -> None:
    llm, _ = make_llm([defined(outcome=("any throat pain > 0", QUOTE))])
    tavily = PaperTavily(failing=("https://pubmed.ncbi.nlm.nih.gov/23921656",))

    read_paper_design(linked_state, llm, searcher(tavily))

    assert [r["urls"][0] for r in tavily.requests] == [
        "https://pubmed.ncbi.nlm.nih.gov/23921656",
        "https://doi.org/10.1213/ANE.0b013e318299a650",
    ]
    assert linked_state.claims[0].status == "documented"


def test_an_unreadable_paper_gives_no_model_call(make_llm, linked_state, step_logs) -> None:
    llm, fake = make_llm([])
    failing = (
        "https://pubmed.ncbi.nlm.nih.gov/23921656",
        "https://doi.org/10.1213/ANE.0b013e318299a650",
    )

    read_paper_design(linked_state, llm, searcher(PaperTavily(failing=failing)))

    assert fake.requests == [] and linked_state.claims == []
    assert "could not be read" in step_logs.text


def test_a_page_research_already_read_is_not_fetched_again(make_llm, linked_state) -> None:
    llm, _ = make_llm([defined(outcome=("any throat pain > 0", QUOTE))])
    tavily = PaperTavily()
    s = searcher(tavily)
    s.extracts.append(
        ExtractCall(
            url="https://pubmed.ncbi.nlm.nih.gov/23921656", content=PAPER, error=None, latency_s=0.1
        )
    )

    read_paper_design(linked_state, llm, s)

    assert tavily.requests == []
    assert linked_state.claims[0].status == "documented"


def test_a_table_not_linked_to_a_study_reads_no_paper(make_llm, linked_state) -> None:
    linked_state.datasets[0].study_id = None
    llm, fake = make_llm([])
    tavily = PaperTavily()

    read_paper_design(linked_state, llm, searcher(tavily))

    assert (fake.requests, tavily.requests, linked_state.claims) == ([], [], [])


# --- The paper's experiment, checked by the harness (T14.12 b, c) ---

MUSSEL = (
    "Mussels were cultured for 9 months under ocean acidification and increasing temperatures "
    "(380, 550, 750, 1000 μatm pCO2, and 750, 1000 μatm pCO2 + 2°C). Temperature was raised "
    "by 2°C in the warmed treatments."
)
LEVELS = "(380, 550, 750, 1000 μatm pCO2, and 750, 1000 μatm pCO2 + 2°C)"
WARMED = "Temperature was raised by 2°C in the warmed treatments."


def experiment(**changes) -> dict:
    base = {
        "exposure_column": "CO2 μatm",
        "control": 380,
        "treatments": [550, 750, 1000],
        "quote": LEVELS,
        "other_factors": [{"column": "temperature", "quote": WARMED}],
    }
    return base | changes


def designed(exp: dict | None) -> str:
    return json.dumps({"exposure": None, "outcome": None, "experiment": exp})


@pytest.fixture
def mussel_state(linked_state: RunState) -> RunState:
    """The linked run, with the mussel table's columns profiled."""
    linked_state.profile = TableProfile(
        rows=24,
        columns=[
            ColumnProfile(name=n, dtype="float64", missing=0, unique=4, min=0, max=1, mean=0)
            for n in ("CO2 μatm", "temperature", "aragonite (mm)")
        ],
    )
    return linked_state


class MusselTavily(PaperTavily):
    def extract(self, urls: list[str], **kwargs) -> dict:
        self.requests.append({"urls": urls, **kwargs})
        return {"results": [{"url": urls[0], "raw_content": MUSSEL}]}


def test_a_quoted_experiment_is_kept_with_its_levels_and_set_factors(
    make_llm, mussel_state
) -> None:
    llm, fake = make_llm([designed(experiment())])

    read_paper_design(mussel_state, llm, searcher(MusselTavily()))

    e = mussel_state.experiment
    assert e is not None
    assert (e.exposure_column, e.control, e.treatments) == ("CO2 μatm", 380, [550, 750, 1000])
    assert [f.column for f in e.other_factors] == ["temperature"]
    user = fake.requests[0]["messages"][1]["content"]
    assert "Table columns: CO2 μatm, temperature, aragonite (mm)" in user


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"quote": "levels of 380 and 1000 were used"}, "quote not found"),
        ({"control": 400}, "400 is not in the quote"),
        ({"treatments": [550, 2000]}, "2000 is not in the quote"),
        ({"exposure_column": "pCO2"}, "not a table column"),
        ({"other_factors": [{"column": "salinity", "quote": WARMED}]}, "not a table column"),
        ({"other_factors": [{"column": "temperature", "quote": "made up"}]}, "quote not found"),
        ({"treatments": []}, "no treatment level"),
    ],
)
def test_an_experiment_failing_a_check_is_not_used(
    make_llm, mussel_state, step_logs, changes, why
) -> None:
    llm, _ = make_llm([designed(experiment(**changes))])

    read_paper_design(mussel_state, llm, searcher(MusselTavily()))

    assert mussel_state.experiment is None
    assert why in step_logs.text


def test_paper_reads_recorded_before_experiments_still_load() -> None:
    old = PaperDesign.model_validate_json(json.dumps({"exposure": None, "outcome": None}))

    assert old.experiment is None
    assert "experiment" in PaperDesign.model_json_schema()["required"]


def test_a_table_naming_a_paper_outside_the_evidence_reads_it_by_its_doi(
    make_llm, linked_state
) -> None:
    table = linked_state.datasets[0]
    table.study_id, table.paper_doi = None, "10.1242/jeb.250787"
    llm, _ = make_llm([defined(outcome=("any throat pain > 0", QUOTE))])
    tavily = PaperTavily()

    read_paper_design(linked_state, llm, searcher(tavily))

    assert tavily.requests[0]["urls"] == ["https://doi.org/10.1242/jeb.250787"]
    (claim,) = linked_state.claims
    assert claim.id == "doi-10.1242/jeb.250787-outcome_definition"
    assert claim.study_id is None and claim.status == "documented"
