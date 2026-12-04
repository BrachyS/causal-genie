import json

import pytest

from causal_genie.agent.state import (
    Claim,
    ColumnProfile,
    DagEdge,
    DatasetCandidate,
    Experiment,
    NodeMapping,
    RunState,
    TableProfile,
)
from causal_genie.agent.steps.identify import map_columns, source


def column(name: str, dtype: str = "int64") -> ColumnProfile:
    return ColumnProfile(name=name, dtype=dtype, missing=0, unique=2, min=0, max=10, mean=1)


@pytest.fixture
def mapped_state(sample_state: RunState) -> RunState:
    """D1 after data discovery: DAG with smoking, the licorice table accepted and profiled."""
    state = sample_state.model_copy(deep=True)
    state.edges = [
        DagEdge(source="licorice_gargle", target="sore_throat", claim_ids=["c1"]),
        DagEdge(source="smoking", target="sore_throat", claim_ids=[]),
    ]
    state.datasets = [
        DatasetCandidate(
            url="https://vincentarelbundock.github.io/Rdatasets/csv/medicaldata/licorice_gargle.csv",
            host="vincentarelbundock.github.io",
            license="MIT",
            access="open",
            coverage={
                "licorice_gargle": "treat",
                "sore_throat": "pacu30min_throatPain",
                "smoking": "preOp_smoking",
            },  # fmt: skip
            score=1.0,
            rejected_reason=None,
            source="repository",
            title="licorice_gargle",
            description="235 rows × 19 columns",
            accepted=True,
        )
    ]
    state.profile = TableProfile(
        rows=235,
        columns=[
            column(c)
            for c in ("treat", "pacu30min_throatPain", "pacu90min_throatPain", "preOp_smoking")
        ],
    )
    return state


def node(name, columns, derive=None, cutoff=None, categorical=False) -> dict:
    return {"node": name, "columns": columns, "derive": derive, "cutoff": cutoff,
            "categorical": categorical}  # fmt: skip


def answer(*nodes: dict, unit=None, time=None) -> str:
    return json.dumps({"nodes": list(nodes), "unit": unit, "time": time})


GOOD = answer(
    node("licorice_gargle", ["treat"]),
    node("sore_throat", ["pacu30min_throatPain"], "cutoff", 0),
    node("smoking", ["preOp_smoking"], categorical=True),
)


def test_model_sees_column_summaries_and_the_coverage_guess_but_never_rows(
    make_llm, mapped_state
) -> None:
    llm, fake = make_llm([GOOD])

    map_columns(mapped_state, llm, ask=lambda q: "yes")

    user = fake.requests[0]["messages"][1]["content"]
    assert "pacu30min_throatPain" in user and "235 rows" in user
    assert "smoking: preOp_smoking" in user  # coverage from data discovery


def test_confirmed_mapping_is_kept_on_the_run(make_llm, mapped_state) -> None:
    llm, _ = make_llm([GOOD])
    asked = []

    mapping = map_columns(mapped_state, llm, ask=lambda q: asked.append(q) or "y")

    assert mapping is not None and mapped_state.mapping == mapping
    assert mapped_state.mapping_confirmed
    assert "sore_throat ← pacu30min_throatPain > 0" in asked[0]


def test_declined_mapping_is_dropped(make_llm, mapped_state) -> None:
    llm, _ = make_llm([GOOD])

    assert map_columns(mapped_state, llm, ask=lambda q: "no") is None
    assert mapped_state.mapping is None


def test_without_a_user_the_mapping_is_kept_unconfirmed(make_llm, mapped_state, step_logs) -> None:
    llm, _ = make_llm([GOOD])

    map_columns(mapped_state, llm, ask=None)

    assert mapped_state.mapping is not None and not mapped_state.mapping_confirmed
    assert "not confirmed" in step_logs.text


def test_harness_unmaps_bad_columns_and_rules_and_drops_unknown_nodes(
    make_llm, mapped_state, step_logs
) -> None:
    bad = answer(
        node("licorice_gargle", ["treat"]),
        node("sore_throat", ["pacu30min_throatPain"], "cutoff", None),  # cutoff missing
        node("smoking", ["smoker_flag"]),  # not a column
        node("age", ["preOp_age"]),  # not a DAG node
        unit="city",  # not a column
    )
    llm, _ = make_llm([bad])

    mapping = map_columns(mapped_state, llm, ask=None)

    assert mapping is not None
    assert [(m.node, m.columns) for m in mapping.nodes] == [
        ("licorice_gargle", ["treat"]),
        ("sore_throat", []),
        ("smoking", []),
    ]
    assert mapping.unit is None
    for logged in ("age", "smoker_flag", "cutoff", "city"):
        assert logged in step_logs.text


def test_node_the_model_skipped_is_unmapped(make_llm, mapped_state) -> None:
    llm, _ = make_llm([answer(node("licorice_gargle", ["treat"]))])

    mapping = map_columns(mapped_state, llm, ask=None)

    assert mapping is not None
    assert {m.node: m.columns for m in mapping.nodes} == {
        "licorice_gargle": ["treat"],
        "sore_throat": [],
        "smoking": [],
    }


def test_cutoff_may_span_several_columns(make_llm, mapped_state) -> None:
    columns = ["pacu30min_throatPain", "pacu90min_throatPain"]
    llm, _ = make_llm(
        [answer(node("licorice_gargle", ["treat"]), node("sore_throat", columns, "cutoff", 0))]
    )

    mapping = map_columns(mapped_state, llm, ask=None)

    assert mapping is not None
    sore = next(m for m in mapping.nodes if m.node == "sore_throat")
    assert sore.columns == columns
    assert source(sore) == "any of pacu30min_throatPain, pacu90min_throatPain > 0"


def test_equals_needs_one_column_and_a_level(make_llm, mapped_state, step_logs) -> None:
    treat = node("licorice_gargle", ["treat"], "equals") | {"level": "licorice"}
    sore = node("sore_throat", ["pacu30min_throatPain"], "equals") | {"level": None}
    llm, _ = make_llm([answer(treat, sore)])

    mapping = map_columns(mapped_state, llm, ask=None)

    assert mapping is not None
    by_node = {m.node: m for m in mapping.nodes}
    assert source(by_node["licorice_gargle"]) == "treat = licorice"
    assert by_node["sore_throat"].columns == []
    assert "rule equals needs one column and a level" in step_logs.text


def test_old_recorded_mappings_without_a_level_still_load() -> None:
    # Runs recorded before `level` existed must still replay.
    old = node("licorice_gargle", ["treat"])
    assert NodeMapping.model_validate(old).level is None


def test_the_model_must_always_give_level_in_strict_mode() -> None:
    schema = NodeMapping.model_json_schema()
    assert "level" in schema["required"]
    assert "default" not in schema["properties"]["level"]


# --- Cutoffs need a cited source (T14.12 a, a2) ---

DEFINITION = Claim(
    id="s1-outcome_definition",
    text="licorice trial: outcome_definition = sore throat: any pain score > 0",
    kind="definition",
    study_id="s1",
    quote="Sore throat was defined as any throat pain score greater than 0 on an 11-point scale.",
    result_id=None,
    status="documented",
    grounding="quote_found",
    support="supports",
)


@pytest.fixture
def cited_state(mapped_state: RunState) -> RunState:
    """D1 mapped under the T14.12 rule, with the trial's documented outcome definition."""
    mapped_state.paper_design = True
    mapped_state.claims = [DEFINITION]
    mapped_state.datasets[0].study_id = "s1"  # the table is the trial's own data
    return mapped_state


def cut(name, columns, cutoff, claim=None) -> dict:
    return node(name, columns, "cutoff", cutoff) | {"cutoff_claim": claim}


def by_node(mapping) -> dict:
    assert mapping is not None
    return {m.node: m for m in mapping.nodes}


def test_a_cutoff_citing_a_definition_that_states_its_number_is_kept(make_llm, cited_state) -> None:
    llm, fake = make_llm(
        [answer(node("licorice_gargle", ["treat"]),
                cut("sore_throat", ["pacu30min_throatPain"], 0, DEFINITION.id))]
    )  # fmt: skip

    sore = by_node(map_columns(cited_state, llm, ask=None))["sore_throat"]

    assert source(sore) == "pacu30min_throatPain > 0"
    user = fake.requests[0]["messages"][1]["content"]
    assert DEFINITION.id in user and "greater than 0" in user  # the model sees definitions
    assert "Effect scale: risk_difference" in user


@pytest.mark.parametrize(
    "claim",
    [None, "s1-nonexistent", DEFINITION.id],  # none cited; unknown id; quote lacks 2.5
)
def test_an_unsourced_outcome_cutoff_is_refused_and_the_column_used_as_is(
    make_llm, cited_state, step_logs, claim
) -> None:
    llm, _ = make_llm(
        [answer(node("licorice_gargle", ["treat"]),
                cut("sore_throat", ["pacu30min_throatPain"], 2.5, claim))]
    )  # fmt: skip

    sore = by_node(map_columns(cited_state, llm, ask=None))["sore_throat"]

    assert (sore.columns, sore.derive, sore.cutoff) == (["pacu30min_throatPain"], None, None)
    assert "cutoff refused" in step_logs.text


def test_a_cutoff_citing_an_unresolved_claim_is_refused(make_llm, cited_state) -> None:
    cited_state.claims = [DEFINITION.model_copy(update={"status": "unresolved"})]
    llm, _ = make_llm([answer(cut("sore_throat", ["pacu30min_throatPain"], 0, DEFINITION.id))])

    sore = by_node(map_columns(cited_state, llm, ask=None))["sore_throat"]

    assert sore.derive is None


def test_an_unsourced_cutoff_over_several_columns_leaves_the_node_unmapped(
    make_llm, cited_state
) -> None:
    columns = ["pacu30min_throatPain", "pacu90min_throatPain"]
    llm, _ = make_llm([answer(cut("sore_throat", columns, 3))])

    assert by_node(map_columns(cited_state, llm, ask=None))["sore_throat"].columns == []


def test_an_unsourced_exposure_cutoff_leaves_the_exposure_unmapped(make_llm, cited_state) -> None:
    llm, _ = make_llm([answer(cut("licorice_gargle", ["treat"], 0.5))])

    assert by_node(map_columns(cited_state, llm, ask=None))["licorice_gargle"].columns == []


def test_a_numeric_outcome_stays_numeric_under_a_mean_difference_even_when_sourced(
    make_llm, cited_state, step_logs
) -> None:
    assert cited_state.query is not None
    cited_state.query.effect_scale = "mean_difference"
    llm, _ = make_llm([answer(cut("sore_throat", ["pacu30min_throatPain"], 0, DEFINITION.id))])

    sore = by_node(map_columns(cited_state, llm, ask=None))["sore_throat"]

    assert (sore.columns, sore.derive) == (["pacu30min_throatPain"], None)
    assert "mean_difference" in step_logs.text


def test_runs_saved_before_t14_12_keep_any_cutoff_and_their_map_input(
    make_llm, mapped_state
) -> None:
    assert mapped_state.paper_design is False
    mapped_state.claims = [DEFINITION]
    llm, fake = make_llm([answer(cut("sore_throat", ["pacu30min_throatPain"], 2.5))])

    sore = by_node(map_columns(mapped_state, llm, ask=None))["sore_throat"]

    assert source(sore) == "pacu30min_throatPain > 2.5"
    user = fake.requests[0]["messages"][1]["content"]
    assert "Effect scale" not in user and DEFINITION.id not in user


def test_old_recorded_mappings_without_a_cutoff_claim_still_load() -> None:
    assert NodeMapping.model_validate(node("x", ["y"])).cutoff_claim is None
    assert "cutoff_claim" in NodeMapping.model_json_schema()["required"]


def test_each_refused_cutoff_is_kept_on_the_mapping_but_not_asked_of_the_model(
    make_llm, cited_state
) -> None:
    llm, fake = make_llm([answer(cut("licorice_gargle", ["treat"], 0.5))])

    mapping = map_columns(cited_state, llm, ask=None)

    assert mapping is not None
    assert mapping.refused == [
        "licorice_gargle: cutoff refused: 0.5 cites no documented study definition (treat > 0.5)"
    ]
    schema = fake.requests[0]["response_format"]["json_schema"]["schema"]
    assert "refused" not in schema["properties"]


def test_only_the_tables_own_paper_can_back_a_cutoff(make_llm, cited_state) -> None:
    cited_state.datasets[0].study_id = "s2"  # the table belongs to another study
    llm, fake = make_llm([answer(cut("sore_throat", ["pacu30min_throatPain"], 0, DEFINITION.id))])

    sore = by_node(map_columns(cited_state, llm, ask=None))["sore_throat"]

    assert sore.derive is None
    assert DEFINITION.id not in fake.requests[0]["messages"][1]["content"]


def test_the_papers_experiment_sets_the_exposure_whatever_the_model_proposed(
    make_llm, cited_state, step_logs
) -> None:
    cited_state.experiment = Experiment(
        exposure_column="treat", control=0, treatments=[1], quote="q", other_factors=[]
    )
    llm, _ = make_llm([answer(cut("licorice_gargle", ["treat"], 0.5, DEFINITION.id))])

    exposure = by_node(map_columns(cited_state, llm, ask=None))["licorice_gargle"]

    assert (exposure.columns, exposure.derive, exposure.control, exposure.treatments) == (
        ["treat"], None, 0, [1],
    )  # fmt: skip
    assert source(exposure) == "treat: 0 (control) vs 1"
    assert "set by the paper's experiment" in step_logs.text


def test_a_definition_from_the_tables_paper_by_doi_can_back_a_cutoff(make_llm, cited_state) -> None:
    table = cited_state.datasets[0]
    table.study_id, table.paper_doi = None, "10.1/x"
    by_doi = DEFINITION.model_copy(update={"id": "doi-10.1/x-outcome_definition", "study_id": None})
    cited_state.claims = [by_doi]
    llm, _ = make_llm([answer(cut("sore_throat", ["pacu30min_throatPain"], 0, by_doi.id))])

    sore = by_node(map_columns(cited_state, llm, ask=None))["sore_throat"]

    assert source(sore) == "pacu30min_throatPain > 0"


# --- Text levels: labels shown, the guessed level matched to them (T14.12 gap 3) ---


@pytest.fixture
def labelled_state(cited_state: RunState) -> RunState:
    assert cited_state.profile is not None
    cited_state.profile.columns.append(
        ColumnProfile(name="arm", dtype="object", missing=0, unique=2, min=None, max=None,
                      mean=None, labels=["High", "Low"])
    )  # fmt: skip
    return cited_state


def equals_on_arm(level: str) -> str:
    treat = node("licorice_gargle", ["arm"], "equals") | {"level": level}
    return answer(treat, node("sore_throat", ["pacu30min_throatPain"]))


def test_the_model_sees_a_short_text_columns_labels(make_llm, labelled_state) -> None:
    llm, fake = make_llm([equals_on_arm("High")])

    map_columns(labelled_state, llm, ask=None)

    assert (
        "- arm (object; 0 missing; 2 distinct; values: High, Low)"
        in fake.requests[0]["messages"][1]["content"]
    )


def test_labels_are_never_shown_for_the_users_own_table(make_llm, labelled_state) -> None:
    labelled_state.datasets[0].source = "user"
    llm, fake = make_llm([equals_on_arm("High")])

    map_columns(labelled_state, llm, ask=None)

    assert "values:" not in fake.requests[0]["messages"][1]["content"]


def test_runs_saved_before_t14_12_show_no_labels(make_llm, labelled_state) -> None:
    labelled_state.paper_design = False
    llm, fake = make_llm([equals_on_arm("High")])

    map_columns(labelled_state, llm, ask=None)

    assert "values:" not in fake.requests[0]["messages"][1]["content"]


@pytest.mark.parametrize(
    ("guess", "level"),
    [("high_CO2", "High"), ("high", "High"), ("LOW", "Low"), ("elevated", "elevated"),
     ("high low", "high low")],
)  # fmt: skip
def test_a_guessed_level_is_matched_to_the_one_label_it_names(
    make_llm, labelled_state, guess, level
) -> None:
    llm, _ = make_llm([equals_on_arm(guess)])

    treat = by_node(map_columns(labelled_state, llm, ask=None))["licorice_gargle"]

    assert treat.level == level  # no unique match: left as guessed, so equals finds no rows
