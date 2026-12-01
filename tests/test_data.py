import hashlib
import io
import json
import math
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import httpx
import pandas as pd
import pytest
from conftest import FIXTURES
from tavily import TavilyClient

from causal_genie.agent.state import DagEdge, DatasetCandidate, RepositoryFile, RunState
from causal_genie.agent.steps import data
from causal_genie.agent.steps.data import (
    TOP_N,
    candidate,
    find_data,
    index_candidate,
    keyword_hits,
    keyword_weights,
    keywords,
    read_index,
    resolve_link,
    rule_filter,
    shortlist,
    use_table,
)
from causal_genie.tools import download as dl
from causal_genie.tools.repositories import DryadAuth
from causal_genie.tools.search import Searcher

RD = "https://vincentarelbundock.github.io/Rdatasets"
LICORICE = f"{RD}/csv/medicaldata/licorice_gargle.csv"
LICORICE_COPY = f"{RD}/csv/medicaldata/licorice_copy.csv"
BIRTHS = f"{RD}/csv/fivethirtyeight/US_births_2000_2014.csv"
TRIAL_CSV = b"rownames,treat,pacu30min_throatPain,preOp_smoking\n1,0,3,1\n2,1,0,0\n"
ROW = (
    '"{pkg}","{item}","{title}",235,19,3,0,0,0,19,'
    '"{rd}/csv/{pkg}/{item}.csv","{rd}/doc/{pkg}/{item}.html"'
)
INDEX_HEADER = (
    '"Package","Item","Title","Rows","Cols","n_binary","n_character","n_factor",'
    '"n_logical","n_numeric","CSV","Doc"'
)


def index_csv(*rows: tuple[str, str, str]) -> bytes:
    """A small Rdatasets index with the given (package, item, title) rows."""
    lines = [ROW.format(pkg=p, item=i, title=t, rd=RD) for p, i, t in rows]
    return "\n".join([INDEX_HEADER, *lines]).encode()


INDEX = index_csv(
    ("medicaldata", "licorice_gargle", "Randomized Trial of Licorice Gargle before Intubation"),
    ("medicaldata", "licorice_copy", "Licorice gargle trial, second export"),
    ("fivethirtyeight", "US_births_2000_2014", "Some People Are Too Superstitious"),
    ("datasets", "mtcars", "Motor Trend Car Road Tests"),
)
GITHUB_LISTING = [
    {
        "name": "README.md",
        "type": "file",
        "size": 826,
        "download_url": "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/README.md",
    },
    {
        "name": "US_births_2000-2014_SSA.csv",
        "type": "file",
        "size": 96748,
        "download_url": "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/US_births_2000-2014_SSA.csv",
    },
]


@pytest.fixture(autouse=True)
def public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "resolve_ips", lambda host: ["185.199.108.153"])


@pytest.fixture
def served() -> dict[str, bytes | int]:
    """URL → body (or HTTP status) served by the fake web; tests add or change entries."""
    return {
        data.RDATASETS_INDEX: INDEX,
        LICORICE: TRIAL_CSV,
        LICORICE_COPY: TRIAL_CSV,
        BIRTHS: b"rownames,year,month,date_of_month,day_of_week,births\n1,2000,1,1,6,9083\n",
    }


@pytest.fixture
def http(served) -> tuple[httpx.Client, list[str]]:
    """Fake web serving `served`, plus the list of URLs requested."""
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append(url)
        if url.startswith("https://api.github.com/repos/fivethirtyeight/data/contents/births"):
            return httpx.Response(200, content=json.dumps(GITHUB_LISTING))
        body = served.get(url, 404)
        return httpx.Response(body) if isinstance(body, int) else httpx.Response(200, content=body)

    return httpx.Client(transport=httpx.MockTransport(handle)), seen


def coverage(*per_candidate: Mapping[str, str | None]) -> str:
    """Score-data model output: candidate i (1-based) covers the given node → column map."""
    return json.dumps(
        {
            "candidates": [
                {"candidate": i, "coverage": [{"node": n, "column": c} for n, c in cov.items()]}
                for i, cov in enumerate(per_candidate, 1)
            ]
        }
    )


FULL = {"licorice_gargle": "treat", "sore_throat": "pacu30min_throatPain"}


@pytest.fixture
def run_find(make_llm, fake_tavily, http, sample_state: RunState, tmp_path: Path):
    """Run `find_data` on the D1 sample state with fakes, given the model outputs in order."""

    def run(outcomes: list[str]):
        llm, fake = make_llm(outcomes)
        client, _ = http
        found = find_data(
            sample_state,
            llm,
            Searcher(cast(TavilyClient, fake_tavily)),
            dl.Fetcher(client),
            tmp_path,
        )
        return found, sample_state, fake

    return run


def test_keywords_come_from_exposure_and_outcome_names() -> None:
    assert keywords(["full_moon", "births"]) == ["full", "moon", "birth"]
    assert keywords(["licorice_gargle", "post_op_sore_throat"]) == [
        "licorice",
        "gargle",
        "sore",
        "throat",
    ]


def make(url: str, **changes) -> DatasetCandidate:
    """A search candidate titled 'licorice gargle data' unless changed."""
    c = candidate(url, "search", "licorice gargle data", "")
    for field, value in changes.items():
        setattr(c, field, value)
    return c


KW = ["licorice", "gargle"]


@pytest.mark.parametrize(
    ("c", "reason"),
    [
        (make("https://www.vivli.org/study/123"), "restricted"),
        (make("https://physionet.org/content/mimiciv/2.2/"), "restricted"),
        (make("https://wwwn.cdc.gov/nchs/nhanes/Default.aspx"), "not usable in the MVP"),
        (make("https://example.com/licorice.csv"), "allowlist"),
        (make("https://zenodo.org/records/123"), "format"),
        (make(f"{RD}/csv/x/big.csv", bytes=60 * 1024 * 1024), "size"),
        (make(LICORICE, license="All rights reserved"), "license"),
        (make(f"{RD}/csv/datasets/mtcars.csv", title="Motor Trend Car Road Tests"), "keyword"),
    ],
)
def test_rule_filter_rejects_with_reason(c: DatasetCandidate, reason: str) -> None:
    rule_filter(c, KW)

    assert c.rejected_reason is not None and reason in c.rejected_reason


def test_restricted_host_is_marked_restricted() -> None:
    c = make("https://yoda.yale.edu/trials/NCT1")

    rule_filter(c, KW)

    assert c.access == "restricted"


@pytest.mark.parametrize(
    "c",
    [
        make(LICORICE, license="MIT"),
        make(LICORICE, license=None),  # unknown license is kept; the report says so
        make(LICORICE, source="paper", title="data link from Ruetzler 2013"),  # no keyword needed
    ],
)
def test_rule_filter_passes_open_allowlisted_tables(c: DatasetCandidate) -> None:
    rule_filter(c, KW)

    assert c.rejected_reason is None
    assert c.access == "open"


def test_resolve_github_blob_to_raw_file(http) -> None:
    client, _ = http
    url = "https://github.com/fivethirtyeight/data/blob/master/births/US_births_2000-2014_SSA.csv"

    (c,) = resolve_link(
        url, "search", "", "", index=data.read_index(INDEX), fetcher=dl.Fetcher(client)
    )

    assert c.url == (
        "https://raw.githubusercontent.com/fivethirtyeight/data/master/births/"
        "US_births_2000-2014_SSA.csv"
    )
    assert c.license == "CC-BY-4.0"


def test_resolve_named_github_folder_lists_its_data_files(http) -> None:
    client, seen = http

    (c,) = resolve_link(
        "https://github.com/fivethirtyeight/data/tree/master/births",
        "search",
        "births",
        "",
        index=data.read_index(INDEX),
        fetcher=dl.Fetcher(client),
    )

    assert c.url.endswith("/births/US_births_2000-2014_SSA.csv")
    assert c.bytes == 96748
    assert seen == ["https://api.github.com/repos/fivethirtyeight/data/contents/births?ref=master"]


@pytest.mark.parametrize(
    "link",
    [
        "https://higgi13425.github.io/medicaldata/reference/licorice_gargle.html",  # pkgdown
        f"{RD}/doc/medicaldata/licorice_gargle.html",
    ],
)
def test_resolve_package_docs_to_rdatasets_csv(link: str, http) -> None:
    client, seen = http

    (c,) = resolve_link(
        link, "paper", "", "", index=data.read_index(INDEX), fetcher=dl.Fetcher(client)
    )

    assert (c.url, c.license, c.source) == (LICORICE, "MIT", "paper")
    assert "235 rows" in c.description
    assert seen == []


def test_other_links_are_kept_for_the_rule_filter(http) -> None:
    client, _ = http

    (c,) = resolve_link(
        "https://osf.io/xdpz5/",
        "search",
        "t",
        "",
        index=data.read_index(INDEX),
        fetcher=dl.Fetcher(client),
    )

    assert c.url == "https://osf.io/xdpz5/"


# --- Repository records → files (T14.1, T14.2) ---

REPOS = FIXTURES / "repositories"
ZENODO_API = "https://zenodo.org/api/records/7826073"
DATAVERSE_API = (
    "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/SAWC6M"
)
DATAVERSE_FILE = "https://dataverse.harvard.edu/api/access/datafile/4461133"


def test_zenodo_record_page_becomes_one_candidate_per_data_file(http, served) -> None:
    client, seen = http
    served[ZENODO_API] = (REPOS / "zenodo_record.json").read_bytes()

    cands = resolve_link(
        "https://zenodo.org/records/7826073",
        "search",
        "Cloud trail data",
        "snippet",
        index=data.read_index(INDEX),
        fetcher=dl.Fetcher(client),
    )

    assert [c.title for c in cands] == [
        "Cloud trail data: fig8_data.csv",
        "Cloud trail data: fig1_simplified_data.csv",
    ]  # the .nc file is not a table we read
    assert cands[0].url == "https://zenodo.org/records/7826073/files/fig8_data.csv?download=1"
    assert (cands[0].license, cands[0].doi, cands[0].bytes, cands[0].format) == (
        "cc-by-4.0",
        "10.5281/zenodo.7826073",
        626,
        ".csv",
    )
    assert seen == [ZENODO_API]


def test_dataverse_doi_from_a_paper_gives_a_tsv_candidate_that_passes_the_rules(
    http, served
) -> None:
    client, _ = http
    served[DATAVERSE_API] = (REPOS / "dataverse_dataset.json").read_bytes()

    (c,) = resolve_link(
        "https://doi.org/10.7910/DVN/SAWC6M",
        "paper",
        "data link from Smith 2019",
        "",
        index=data.read_index(INDEX),
        fetcher=dl.Fetcher(client),
    )
    rule_filter(c, ["parasitoid"])

    assert (c.url, c.format, c.study_id) == (DATAVERSE_FILE, ".tsv", None)
    assert "experiment1_parasitoids.tab" in c.title
    assert (c.rejected_reason, c.access, c.license) == (None, "open", "CC0 1.0")


def test_record_title_is_used_when_the_link_has_none(http, served) -> None:
    client, _ = http
    served[ZENODO_API] = (REPOS / "zenodo_record.json").read_bytes()

    cands = resolve_link(
        "https://doi.org/10.5281/zenodo.7826073",
        "paper",
        "",
        "",
        index=data.read_index(INDEX),
        fetcher=dl.Fetcher(client),
    )

    assert cands[0].title == ("Sensible heat fluxes control cloud trail strength: fig8_data.csv")


def test_failed_record_lookup_keeps_the_page_for_the_rule_filter(http) -> None:
    client, _ = http  # the API URL is not served: 404
    fetcher = dl.Fetcher(client)

    (c,) = resolve_link(
        "https://zenodo.org/records/7826073",
        "search",
        "t",
        "",
        index=data.read_index(INDEX),
        fetcher=fetcher,
    )

    assert c.url == "https://zenodo.org/records/7826073"
    assert fetcher.calls[0].error_type == "http"


def test_file_without_extension_in_its_url_passes_the_rule_filter_by_its_format() -> None:
    c = make("https://ndownloader.figshare.com/files/69927615", format=".csv")

    rule_filter(c, KW)

    assert c.rejected_reason is None


def test_pick_downloads_with_the_candidate_format_and_doi(
    http, served, sample_state: RunState, tmp_path: Path
) -> None:
    client, _ = http
    served[DATAVERSE_FILE] = b"treat\tpacu30min_throatPain\n1\t0\n0\t3\n"
    c = make(DATAVERSE_FILE, format=".tsv", doi="10.7910/DVN/SAWC6M", rank=1, score=1.0)
    sample_state.datasets = [c]

    assert data.pick(sample_state, dl.Fetcher(client), tmp_path, max_downloads=3) is c

    (d,) = sample_state.downloads
    assert (Path(d.path).suffix, d.doi) == (".tsv", "10.7910/DVN/SAWC6M")


def test_d1_data_found_scored_downloaded_and_profiled(run_find, fake_tavily) -> None:
    lacks_outcome = {"licorice_gargle": "treat", "sore_throat": None}
    found, state, fake = run_find([coverage(FULL, lacks_outcome)])

    assert found is not None and found.url == LICORICE
    assert (found.accepted, found.rank, found.score) == (True, 1, 1.0)
    assert found.columns == ["rownames", "treat", "pacu30min_throatPain", "preOp_smoking"]
    assert found.coverage == FULL
    assert (found.source, found.study_id) == ("paper", "s1")  # the trial's own data link
    (d,) = state.downloads
    assert (d.url, d.license) == (LICORICE, "MIT")
    assert state.profile is not None and state.profile.rows == 2
    copy = next(c for c in state.datasets if c.url == LICORICE_COPY)
    assert copy.rejected_reason == "lacks sore_throat" and copy.rank == 2
    # the PubMed hit from Tavily is kept as a rejected candidate
    assert any("allowlist" in (c.rejected_reason or "") for c in state.datasets)
    assert fake_tavily.requests[0]["include_domains_mode"] == "restrict"
    assert "licorice gargle sore throat" in fake_tavily.requests[0]["query"]
    # the model sees column names, never rows
    (request,) = fake.requests
    user = request["messages"][1]["content"]
    assert "pacu30min_throatPain" in user and "2,1,0,0" not in user
    assert "mtcars" not in user  # no keyword match → never scored


def test_failed_download_moves_to_the_next_rank(run_find, served, monkeypatch) -> None:
    calls: list[str] = []
    real = dl.download

    def flaky(url: str, *args, **kwargs):
        if url == data.RDATASETS_INDEX:
            return real(url, *args, **kwargs)
        calls.append(url)
        if url == LICORICE:
            raise dl.DownloadRejected("size exceeds cap")
        return real(url, *args, **kwargs)

    monkeypatch.setattr(dl, "download", flaky)

    found, state, _ = run_find([coverage(FULL, FULL)])

    assert found is not None and (found.url, found.rank) == (LICORICE_COPY, 2)
    first = next(c for c in state.datasets if c.url == LICORICE)
    assert first.rejected_reason == "download failed: size exceeds cap"
    assert calls == [LICORICE, LICORICE_COPY]


def test_multi_table_zip_is_not_usable_and_next_is_tried(run_find, monkeypatch, tmp_path) -> None:
    real = dl.download

    def zipped(url: str, *args, **kwargs):
        d = real(url, *args, **kwargs)
        if url == LICORICE:
            path = tmp_path / "two.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("a.csv", "x\n1\n")
                z.writestr("b.csv", "y\n1\n")
            d.path = str(path)
        return d

    monkeypatch.setattr(dl, "download", zipped)

    found, state, _ = run_find([coverage(FULL, FULL)])

    assert found is not None and found.url == LICORICE_COPY
    first = next(c for c in state.datasets if c.url == LICORICE)
    assert first.rejected_reason is not None and "2 tables" in first.rejected_reason


def test_at_most_three_downloads(run_find, served, monkeypatch) -> None:
    for i in range(4):
        served[f"{RD}/csv/medicaldata/licorice_{i}.csv"] = TRIAL_CSV
    served[data.RDATASETS_INDEX] = index_csv(
        *[("medicaldata", f"licorice_{i}", "Licorice gargle trial") for i in range(4)]
    )
    calls: list[str] = []
    real = dl.download

    def failing(url: str, *args, **kwargs):
        if url == data.RDATASETS_INDEX:
            return real(url, *args, **kwargs)
        calls.append(url)
        raise dl.DownloadRejected("nope")

    monkeypatch.setattr(dl, "download", failing)

    found, _, _ = run_find([coverage(*[FULL] * 4)])

    assert found is None
    assert len(calls) == 3


def test_missing_variable_triggers_one_re_search_naming_it(run_find, fake_tavily) -> None:
    lacks_outcome = {"licorice_gargle": "treat", "sore_throat": None}

    found, state, fake = run_find([coverage(lacks_outcome, lacks_outcome)])

    assert found is None
    assert len(fake_tavily.requests) == 2
    assert fake_tavily.requests[1]["query"] == "sore throat data"
    assert len(fake.requests) == 1  # the re-search found nothing new to score
    assert all(not c.accepted for c in state.datasets)


def test_only_the_top_ten_are_peeked_and_scored(run_find, served, http) -> None:
    rows = [("medicaldata", f"licorice_{i:02d}", "Licorice gargle trial") for i in range(12)]
    served[data.RDATASETS_INDEX] = index_csv(*rows)
    for _, item, _ in rows:
        served[f"{RD}/csv/medicaldata/{item}.csv"] = TRIAL_CSV
    _, seen = http

    found, state, _ = run_find([coverage(*[FULL] * 10)])

    assert found is not None
    peeked = [u for u in seen if "/csv/medicaldata/" in u]
    assert len(peeked) == 11  # 10 peeks + 1 download
    outside = [c for c in state.datasets if "outside the top 10" in (c.rejected_reason or "")]
    assert len(outside) == 2


def test_outcome_keyword_ranks_first_for_the_top_ten(run_find, served, http) -> None:
    rows = [("pkg", f"licorice_{i:02d}", "Licorice gargle survey") for i in range(11)]
    rows.append(("pkg", "zz_throat", "Sore throat after surgery"))
    served[data.RDATASETS_INDEX] = index_csv(*rows)
    for _, item, _ in rows:
        served[f"{RD}/csv/pkg/{item}.csv"] = TRIAL_CSV
    _, seen = http

    run_find([coverage(*[FULL] * 10)])

    assert f"{RD}/csv/pkg/zz_throat.csv" in seen


def test_keywords_match_at_word_starts_only() -> None:
    c = candidate(f"{RD}/csv/x/a.csv", "search", "Cutthroat trout; US_births", "")

    assert keyword_hits(c, ["throat", "birth"]) == 1


def test_user_table_is_profiled_as_the_accepted_candidate(sample_state: RunState) -> None:
    path = FIXTURES / "d3_onboarding_ab.csv"

    accepted = use_table(sample_state, path)

    assert accepted.accepted and accepted.source == "user" and accepted.rank == 1
    assert sample_state.datasets == [accepted]
    assert sample_state.profile is not None and sample_state.profile.rows == 6000
    (d,) = sample_state.downloads
    assert d.path == str(path) and d.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "new_flow" in accepted.columns


def sized_index(*rows: tuple[str, str, str, int]) -> pd.DataFrame:
    """A parsed Rdatasets index with (package, item, title, row count) rows."""
    lines = [
        ROW.format(pkg=p, item=i, title=t, rd=RD).replace(",235,", f",{n},", 1)
        for p, i, t, n in rows
    ]
    return read_index("\n".join([INDEX_HEADER, *lines]).encode())


# Live D0 (run 20261114-195218-618018): the outcome was named `birth_count`, so "count"
# (COUNT package, Country, County, Counts of ...) tied with "birth" and the US births tables
# fell outside the top 10 alphabetically.
D0_INDEX = sized_index(
    *[("COUNT", f"c{i}", f"Counts of things {i}", 100) for i in range(6)],
    ("admiral", "country_code_lookup", "Country Code Lookup", 250),
    ("AER", "OrangeCounty", "Orange County Employment", 52),
    ("openintro", "present", "Birth counts", 63),
    ("fivethirtyeight", "US_births_1994_2003", "Some People Are Too Superstitious", 3652),
    ("mosaicData", "Births", "US Births", 7305),
    *[("filler", f"f{i}", f"Unrelated table {i}", 10) for i in range(20)],
)


def as_candidates(index: pd.DataFrame) -> list[DatasetCandidate]:
    return [index_candidate(row, "repository") for _, row in index.iterrows()]


def test_rare_words_weigh_more_and_unknown_words_most() -> None:
    w = keyword_weights(D0_INDEX, ["birth", "count", "zzz"])

    assert w["zzz"] > w["birth"] > w["count"]
    assert w["zzz"] == pytest.approx(math.log(1 + len(D0_INDEX)))


def test_d0_shortlist_puts_birth_tables_before_count_and_country_tables() -> None:
    kws, lead = keywords(["full_moon", "birth_count"]), keywords(["birth_count"])

    top = shortlist(as_candidates(D0_INDEX), kws, lead, D0_INDEX)

    titles = [c.title.split(":")[0] for c in top[:3]]
    assert titles == ["openintro", "mosaicData", "fivethirtyeight"]  # birth AND count first


def test_shortlist_ties_go_to_the_larger_table() -> None:
    kws = lead = keywords(["births"])

    top = shortlist(as_candidates(D0_INDEX), kws, lead, D0_INDEX)

    assert [c.url.split("/")[-1] for c in top[:3]] == [
        "Births.csv",
        "US_births_1994_2003.csv",
        "present.csv",
    ]


# Live D0 run 20261114-211437-12b84e: the small model marked `full_moon` uncovered in every
# table, though six have a `date` column. Metadata only (titles, URLs, headers), no data rows.
D0_RUN4 = json.loads((FIXTURES / "d0_run4_coverage.json").read_text())


def d0_run4_scored(make_llm) -> list[DatasetCandidate]:
    """Score the run's candidates with the model's recorded coverage replayed."""
    state = RunState(
        run_id="t",
        question="Does the full moon cause more births?",
        query=D0_RUN4["query"],
        edges=D0_RUN4["edges"],
        exogenous=D0_RUN4["exogenous"],
    )
    cands = [DatasetCandidate.model_validate(c["candidate"]) for c in D0_RUN4["candidates"]]
    llm, _ = make_llm([coverage(*[c["model_coverage"] for c in D0_RUN4["candidates"]])])
    data.score(cands, state, llm)
    return cands


def test_d0_run4_daily_us_tables_cover_full_moon_from_their_date(make_llm) -> None:
    cands = d0_run4_scored(make_llm)

    daily, australian = cands[:6], cands[6]
    for c in daily:
        assert c.rejected_reason is None, c.title
        assert c.coverage["full_moon"] == "date"
        assert c.coverage["day_of_week"] in ("day_of_week", "wday")  # the model's column is kept
    assert australian.coverage["full_moon"] is None  # Month only: no calendar day
    assert australian.rejected_reason == "lacks full_moon"


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        (["date", "births"], "date"),
        (["Birth_Date", "births"], "Birth_Date"),
        (["Year", "Month", "Day", "births"], "Year, Month, Day"),
        (["year", "month", "date_of_month", "births"], "year, month, date_of_month"),
        (["year", "month", "day_of_month", "births"], "year, month, day_of_month"),
        (["year", "month", "mday", "births"], "year, month, mday"),
        (["date_of_month", "births"], None),  # a day number is not a date
        (["year", "month", "births"], None),
        ([], None),  # header unknown
    ],
)
def test_calendar_columns(columns: list[str], expected: str | None) -> None:
    assert data.calendar_columns(columns) == expected


def test_harness_covers_only_calendar_nodes_the_model_left_null(make_llm, sample_state) -> None:
    sample_state.query.exposure.name = "full_moon"  # type: ignore[union-attr]
    sample_state.query.outcome.name = "births"  # type: ignore[union-attr]
    sample_state.edges = [
        DagEdge(source=s, target="births", claim_ids=[])
        for s in ("full_moon", "holiday", "season", "weather")
    ]
    c = candidate(BIRTHS, "repository", "US births", "")
    c.columns = ["date", "births", "month"]
    llm, _ = make_llm([coverage({"births": "births", "season": "month"})])

    data.score([c], sample_state, llm)

    assert c.coverage == {
        "full_moon": "date",
        "births": "births",
        "holiday": "date",
        "season": "month",  # the model's column is kept
        "weather": None,  # not a calendar rule
    }
    assert c.score == 4 / 5 and c.rejected_reason is None


def test_dryad_page_without_keys_is_kept_with_the_reason(http) -> None:
    client, seen = http
    page = "https://datadryad.org/dataset/doi:10.5061/dryad.4b8gthtrz"

    (c,) = resolve_link(
        page,
        "search",
        "licorice gargle",
        "",
        index=data.read_index(INDEX),
        fetcher=dl.Fetcher(client),
    )
    rule_filter(c, KW)

    assert c.url == page
    assert "DRYAD_CLIENT_ID" in (c.rejected_reason or "")
    assert seen == []


def test_rule_filter_keeps_a_reason_given_earlier() -> None:
    c = make(LICORICE, rejected_reason="record lookup failed: 410 Gone")

    rule_filter(c, KW)

    assert (c.rejected_reason, c.access) == ("record lookup failed: 410 Gone", "open")


# --- One candidate per sheet or ZIP member (T14.8) ---

WORKBOOK_URL = "https://zenodo.org/records/9/files/licorice_trial.xlsx?download=1"


def xlsx_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as w:
        for name, frame in sheets.items():
            frame.to_excel(w, sheet_name=name, index=False)
    return buf.getvalue()


TRIAL_SHEETS = {
    "1. Patients": pd.DataFrame({"id": [1, 2], "age": [40, 50]}),
    "1. Metadata": pd.DataFrame({"Notes": ["id is the patient"]}),
    "2. Outcomes": pd.DataFrame({"treat": [1, 0], "pacu30min_throatPain": [0, 3]}),
}


@pytest.fixture
def screen_workbook(make_llm, http, served, sample_state: RunState, tmp_path: Path):
    """Screen one licorice workbook candidate, with the model's coverage outputs given."""

    def run(body: bytes, *outcomes: str):
        served[WORKBOOK_URL] = body
        llm, _ = make_llm(list(outcomes))
        client, seen = http
        fetcher = dl.Fetcher(client)
        c = make(WORKBOOK_URL, format=".xlsx", license="cc-by-4.0")
        found = data.screen(
            [c], sample_state, llm, fetcher, KW, ["throat"], read_index(INDEX), tmp_path
        )
        return found, fetcher, seen

    return run


def test_workbook_becomes_one_scored_candidate_per_data_sheet(screen_workbook) -> None:
    found, _, seen = screen_workbook(
        xlsx_bytes(TRIAL_SHEETS),
        coverage({"licorice_gargle": None, "sore_throat": None}, FULL),
    )

    assert [(c.part, c.columns) for c in found] == [
        ("1. Patients", ["id", "age"]),
        ("2. Outcomes", ["treat", "pacu30min_throatPain"]),
    ]
    assert found[1].title == "licorice gargle data [sheet 2. Outcomes]"
    assert (found[0].rejected_reason, found[1].rejected_reason) == (
        "lacks licorice_gargle, sore_throat",
        None,
    )
    assert {c.license for c in found} == {"cc-by-4.0"}
    assert seen.count(WORKBOOK_URL) == 1


def test_chosen_sheet_is_downloaded_once_profiled_and_kept_on_the_download(
    screen_workbook, sample_state: RunState, tmp_path: Path
) -> None:
    found, fetcher, seen = screen_workbook(
        xlsx_bytes(TRIAL_SHEETS),
        coverage({"licorice_gargle": None, "sore_throat": None}, FULL),
    )
    sample_state.datasets = found
    data.rank(found)

    chosen = data.pick(sample_state, fetcher, tmp_path, max_downloads=3)

    assert chosen is not None and chosen.part == "2. Outcomes"
    assert sample_state.downloads[-1].part == "2. Outcomes"
    assert sample_state.profile is not None
    assert [c.name for c in sample_state.profile.columns] == ["treat", "pacu30min_throatPain"]
    assert seen.count(WORKBOOK_URL) == 1  # the screening download is reused


def test_single_sheet_workbook_is_scored_on_its_header(screen_workbook) -> None:
    sheet = {"Sheet1": TRIAL_SHEETS["2. Outcomes"]}
    (c,) = screen_workbook(xlsx_bytes(sheet), coverage(FULL))[0]

    assert (c.part, c.columns, c.rejected_reason) == (
        None,
        ["treat", "pacu30min_throatPain"],
        None,
    )


def test_unreadable_workbook_is_rejected_with_the_reason(screen_workbook) -> None:
    (c,) = screen_workbook(b"not a workbook")[0]

    assert (c.rejected_reason or "").startswith("tables could not be read")


def test_workbook_screening_replays_offline(
    screen_workbook, sample_state, make_llm, tmp_path
) -> None:
    out = coverage({"licorice_gargle": None, "sore_throat": None}, FULL)
    live, fetcher, _ = screen_workbook(xlsx_bytes(TRIAL_SHEETS), out)
    llm, _ = make_llm([out])

    replayed = data.screen(
        [make(WORKBOOK_URL, format=".xlsx", license="cc-by-4.0")],
        sample_state,
        llm,
        dl.Fetcher.from_replay(fetcher.calls),
        KW,
        ["throat"],
        read_index(INDEX),
        tmp_path,
    )

    assert [c.model_dump() for c in replayed] == [c.model_dump() for c in live]


# --- Our World in Data (T23.1) ---


def test_owid_chart_page_from_search_becomes_its_csv_and_passes_the_rules(http, served) -> None:
    client, _ = http
    served["https://ourworldindata.org/grapher/co-emissions-per-capita.metadata.json"] = (
        REPOS / "owid_metadata.json"
    ).read_bytes()

    (c,) = resolve_link(
        "https://ourworldindata.org/grapher/co-emissions-per-capita?tab=chart",
        "search",
        "CO2 emissions per capita - Our World in Data",
        "",
        index=data.read_index(INDEX),
        fetcher=dl.Fetcher(client),
    )
    rule_filter(c, ["emission"])

    assert c.url.startswith("https://ourworldindata.org/grapher/co-emissions-per-capita.csv?")
    assert (c.rejected_reason, c.access, c.license, c.format) == (None, "open", "CC-BY-4.0", ".csv")


def test_owid_github_repo_files_are_named_repo_files_with_their_license(http) -> None:
    client, _ = http

    (c,) = resolve_link(
        "https://github.com/owid/co2-data/blob/master/owid-co2-data.csv",
        "search",
        "",
        "",
        index=data.read_index(INDEX),
        fetcher=dl.Fetcher(client),
    )
    rule_filter(c, ["co2"])

    assert c.url == "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
    assert (c.license, c.rejected_reason) == ("CC-BY-4.0", None)


# --- EPA AirData (T23.1): catalog files matched to the question's pollutant and years ---


SEARCHED = datetime(2026, 11, 26, tzinfo=UTC)


def lockdown_state(sample_state: RunState) -> RunState:
    assert sample_state.query is not None
    q = sample_state.query.model_copy(
        update={
            "exposure": sample_state.query.exposure.model_copy(update={"name": "covid_lockdown"}),
            "outcome": sample_state.query.outcome.model_copy(update={"name": "no2_concentration"}),
            "time_window": "2019 vs 2020",
        }
    )
    return sample_state.model_copy(update={"query": q})


def test_airdata_files_for_the_pollutant_and_years_pass_the_rules(sample_state: RunState) -> None:
    state = lockdown_state(sample_state)
    kws = keywords(["covid_lockdown", "no2_concentration"])

    cands = data.airdata_candidates(state, kws, SEARCHED)
    for c in cands:
        rule_filter(c, kws)

    urls = {c.url for c in cands}
    assert "https://aqs.epa.gov/aqsweb/airdata/daily_42602_2019.zip" in urls
    assert "https://aqs.epa.gov/aqsweb/airdata/daily_42602_2020.zip" in urls
    assert not any("44201" in u for u in urls)  # an ozone file matches neither word
    assert {(c.rejected_reason, c.access, c.license, c.source) for c in cands} == {
        (None, "open", "US-Public-Domain", "repository")
    }


def test_no_airdata_files_when_the_question_is_not_about_air(sample_state: RunState) -> None:
    kws = keywords(["licorice_gargle", "sore_throat"])

    assert data.airdata_candidates(sample_state, kws, SEARCHED) == []


def test_airdata_matches_only_pollutant_and_air_words_not_county(sample_state: RunState) -> None:
    births = keywords(["full_moon", "birth_count"])  # `count` starts "county"

    assert data.airdata_candidates(sample_state, births, SEARCHED) == []


def test_owid_license_is_only_for_the_named_owid_repos() -> None:
    c = candidate(
        "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/README.md",
        "search",
        "t",
        "",
    )

    assert c.license is None


@pytest.mark.parametrize("lic", ["cc-zero", "CC0 1.0", "https://spdx.org/licenses/CC0-1.0.html"])
def test_cc0_spellings_count_as_open(lic: str) -> None:
    c = make(LICORICE, license=lic)

    rule_filter(c, KW)

    assert c.rejected_reason is None


# --- Dryad search (T14.9) ---

DRYAD_TOKEN = "https://datadryad.org/oauth/token"
DRYAD_DATASET = "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.4b8gthtrz"
DRYAD_FILES = "https://datadryad.org/api/v2/versions/450332/files"
DRYAD_QUERY = "https://datadryad.org/api/v2/search?q=licorice+gargle+sore+throat&per_page=5"


def dryad_record(paper_doi: str | None) -> bytes:
    """The saved Dryad dataset response, citing `paper_doi` as its primary article."""
    body = json.loads((REPOS / "dryad_dataset.json").read_text())
    if paper_doi:
        link = {"relationship": "primary_article", "identifierType": "DOI"}
        body["relatedWorks"] = [link | {"identifier": f"https://doi.org/{paper_doi}"}]
    return json.dumps(body).encode()


@pytest.fixture
def dryad_served(served) -> dict[str, bytes | int]:
    """The fake web with Dryad's token endpoint, a search hit and that record's files."""
    hit = {"identifier": "doi:10.5061/dryad.4b8gthtrz", "title": "Herbivory"}
    served[DRYAD_TOKEN] = json.dumps({"access_token": "t", "expires_in": 36000}).encode()
    served[DRYAD_QUERY] = json.dumps({"_embedded": {"stash:datasets": [hit]}}).encode()
    served[DRYAD_DATASET] = dryad_record(None)
    served[DRYAD_FILES] = (REPOS / "dryad_files.json").read_bytes()
    return served


def dryad_fetcher(http) -> dl.Fetcher:
    client, _ = http
    return dl.Fetcher(client, dryad=DryadAuth("id", "s"))


def test_dryad_search_hits_become_file_candidates(dryad_served, http, sample_state) -> None:
    cands = data.dryad_candidates(sample_state, read_index(INDEX), dryad_fetcher(http))

    assert len(cands) == 6  # the record's 6 data files; its README is not a table
    c = next(c for c in cands if c.url.endswith("/files/4839169/download"))
    assert c.source == "repository"
    assert c.title == "Moʻorea plant herbivory damage type data: raw_location_data.csv"
    assert (c.doi, c.paper_doi, c.study_id) == ("10.5061/dryad.4b8gthtrz", None, None)
    assert DRYAD_QUERY in http[1]


def test_dryad_data_of_an_included_study_is_linked_to_it(dryad_served, http, sample_state) -> None:
    dryad_served[DRYAD_DATASET] = dryad_record("10.1213/ane.0B013E318299A650")  # s1, any case

    cands = data.dryad_candidates(sample_state, read_index(INDEX), dryad_fetcher(http))

    assert {(c.paper_doi, c.study_id) for c in cands} == {("10.1213/ane.0b013e318299a650", "s1")}


def test_dryad_data_of_a_paper_not_in_the_evidence_keeps_only_its_doi(
    dryad_served, http, sample_state
) -> None:
    dryad_served[DRYAD_DATASET] = dryad_record("10.1111/gcb.17048")

    cands = data.dryad_candidates(sample_state, read_index(INDEX), dryad_fetcher(http))

    assert {(c.paper_doi, c.study_id) for c in cands} == {("10.1111/gcb.17048", None)}


def test_find_data_searches_dryad(
    make_llm, fake_tavily, dryad_served, http, sample_state, tmp_path
) -> None:
    llm, _ = make_llm([coverage(*[FULL] * TOP_N)])

    find_data(
        sample_state, llm, Searcher(cast(TavilyClient, fake_tavily)), dryad_fetcher(http), tmp_path
    )

    assert DRYAD_QUERY in http[1]
    assert any(c.doi == "10.5061/dryad.4b8gthtrz" for c in sample_state.datasets)


def test_data_linked_to_an_included_study_is_shortlisted_first_and_needs_no_keyword() -> None:
    linked = make("https://datadryad.org/api/v2/files/1/download", format=".csv", study_id="s1")
    other = make(LICORICE)
    rule_filter(linked, ["unrelated"])

    assert linked.rejected_reason is None
    assert shortlist([other, linked], KW, KW, read_index(INDEX))[0] is linked


def test_pick_keeps_the_paper_doi_on_the_download(http, served, sample_state, tmp_path) -> None:
    client, _ = http
    sample_state.datasets = [make(LICORICE, rank=1, score=1.0, paper_doi="10.1111/gcb.17048")]

    data.pick(sample_state, dl.Fetcher(client), tmp_path, max_downloads=3)

    assert sample_state.downloads[0].paper_doi == "10.1111/gcb.17048"


# --- Record screen before choosing tables (T14.11) ---

ABALONE = "Red abalone growth under ocean acidification"
ABALONE_FILES = ["F1_Weights_Lengths_2019.csv", "ORA_Chemistry_2019.csv"]
SEAWATER = "Seawater carbonate chemistry at Bodega Marine Lab"


def record_file(record: str, name: str, abstract: str = "", doi: str | None = None):
    """A data file of a repository record, as a candidate (the screen reads the record)."""
    f = RepositoryFile(
        name=name,
        url=f"https://datadryad.org/api/v2/files/{abs(hash((record, name)))}/download",
        format=".csv",
        bytes=100,
        license="CC0",
        doi=doi or f"10.5061/dryad.{abs(hash(record))}",
        record_title=record,
        record_abstract=abstract,
    )
    return data.repository_candidate(f, "repository", "", "")


def judged(*records: dict) -> str:
    """Record-screen model output: one judgement per record, in input order."""
    base = {"exposure": "assigned", "files": [], "reason": ""}
    return json.dumps({"records": [base | {"record": i} | r for i, r in enumerate(records, 1)]})


def test_a_water_chemistry_record_is_dropped_with_the_models_reason(make_llm, sample_state) -> None:
    cands = [record_file(SEAWATER, "pH_2019.csv", "Hourly pH and pCO2 of seawater.")]
    reason = "measures seawater chemistry, not shell growth"
    llm, fake = make_llm([judged({"measures_outcome": False, "reason": reason})])

    data.screen_records(cands, sample_state, llm)

    assert cands[0].rejected_reason == f"record screen: does not measure sore_throat ({reason})"
    user = fake.requests[0]["messages"][1]["content"]
    assert SEAWATER in user and "Hourly pH and pCO2" in user and "pH_2019.csv" in user


def test_red_abalone_record_keeps_its_growth_file_and_drops_its_chemistry_file(
    make_llm, sample_state
) -> None:
    cands = [
        record_file(ABALONE, name, "Juvenile red abalone reared at pH 7.6")
        for name in ABALONE_FILES
    ]
    llm, _ = make_llm([judged({"measures_outcome": True, "files": [ABALONE_FILES[0]]})])

    data.screen_records(cands, sample_state, llm)

    growth, chemistry = cands
    assert growth.rejected_reason is None
    assert chemistry.rejected_reason == "record screen: not a file the outcome is measured in"


def test_records_are_screened_in_one_call_and_an_unjudged_record_is_rejected(
    make_llm, sample_state
) -> None:
    cands = [
        record_file(ABALONE, ABALONE_FILES[0]),
        record_file(ABALONE, ABALONE_FILES[1]),
        record_file(SEAWATER, "pH_2019.csv"),
    ]
    llm, fake = make_llm([judged({"measures_outcome": True, "files": ABALONE_FILES})])

    data.screen_records(cands, sample_state, llm)

    assert len(fake.requests) == 1
    assert [c.rejected_reason for c in cands] == [None, None, "record screen: not judged"]


def test_a_seven_file_record_takes_at_most_five_header_slots() -> None:
    big = [record_file("Big record", f"f{i}.csv") for i in range(7)]
    other = record_file("Other record", "g.csv")

    kept = data.cap_per_record([*big, other])

    assert kept == [*big[:5], other]
    assert {c.rejected_reason for c in big[5:]} == {"over 5 files of one record for header reads"}


def test_new_runs_read_twenty_headers_scored_in_batches_of_ten(
    run_find, served, http, sample_state
) -> None:
    rows = [("medicaldata", f"licorice_{i:02d}", "Licorice gargle trial") for i in range(22)]
    served[data.RDATASETS_INDEX] = index_csv(*rows)
    for _, item, _ in rows:
        served[f"{RD}/csv/medicaldata/{item}.csv"] = TRIAL_CSV
    sample_state.top_n, sample_state.screen_records = TOP_N, True

    found, state, fake = run_find([coverage(*[FULL] * 10), coverage(*[FULL] * 10)])

    assert found is not None
    assert [r["messages"][1]["content"].count("\n   URL:") for r in fake.requests] == [10, 10]
    outside = [c for c in state.datasets if "outside the top 20" in (c.rejected_reason or "")]
    assert len(outside) == 2  # the paper's own link plus 22 index tables, minus 20


def test_old_runs_keep_ten_headers_and_no_record_screen(
    make_llm, fake_tavily, dryad_served, http, sample_state, tmp_path
) -> None:
    assert (sample_state.top_n, sample_state.screen_records) == (10, False)  # a pre-T14.11 run
    llm, fake = make_llm([coverage(*[FULL] * 10)])

    find_data(
        sample_state, llm, Searcher(cast(TavilyClient, fake_tavily)), dryad_fetcher(http), tmp_path
    )

    assert len(fake.requests) == 1  # data coverage only
    assert "record screen" not in json.dumps([c.rejected_reason for c in sample_state.datasets])


def test_find_data_screens_the_dryad_record_before_reading_headers(
    make_llm, fake_tavily, dryad_served, http, sample_state, tmp_path
) -> None:
    dryad_served[DRYAD_DATASET] = dryad_record("10.1213/ane.0b013e318299a650")  # s1's data
    sample_state.top_n, sample_state.screen_records = TOP_N, True
    screen = judged({"measures_outcome": True, "files": ["raw_data_leaves.csv"]})
    llm, fake = make_llm([screen, coverage(*[FULL] * 10)])

    find_data(
        sample_state, llm, Searcher(cast(TavilyClient, fake_tavily)), dryad_fetcher(http), tmp_path
    )

    dryad = [c for c in sample_state.datasets if c.doi == "10.5061/dryad.4b8gthtrz"]
    kept = [c for c in dryad if "record screen" not in (c.rejected_reason or "")]
    assert [c.title.rsplit(": ", 1)[1] for c in kept] == ["raw_data_leaves.csv"]
    assert "raw_location_data.csv" in fake.requests[0]["messages"][1]["content"]
    assert "raw_location_data.csv" not in fake.requests[1]["messages"][1]["content"]


# --- Link any repository file to its paper's study (T14.12 e) ---


def test_a_file_found_by_web_search_is_linked_to_the_study_whose_data_it_is(
    sample_state,
) -> None:
    sample_state.paper_design = True
    found = make(
        "https://datadryad.org/api/v2/files/1/download", paper_doi="10.1213/ane.0b013e318299a650"
    )
    other = make(LICORICE, paper_doi="10.1111/gcb.17048")

    data.link_to_studies([found, other], sample_state)

    assert (found.study_id, other.study_id) == ("s1", None)


# --- Rank tables by fit, ties to a model reading the abstracts (T14.12 f) ---

CONFOUNDED = [
    DagEdge(source="licorice_gargle", target="sore_throat", claim_ids=["c1"]),
    DagEdge(source="smoking", target="licorice_gargle", claim_ids=["c1"]),
    DagEdge(source="smoking", target="sore_throat", claim_ids=["c1"]),
    DagEdge(source="licorice_gargle", target="mucosa", claim_ids=["c1"]),  # a mediator
    DagEdge(source="mucosa", target="sore_throat", claim_ids=["c1"]),
]


def fitted(name: str, covers: tuple[str, ...], direct: bool = True, **changes) -> DatasetCandidate:
    """A scored, usable candidate covering exposure, outcome and the given other nodes."""
    nodes = ("licorice_gargle", "sore_throat", "smoking", "mucosa")
    c = make(f"{RD}/csv/x/{name}.csv", title=f"{name} data", **changes)
    c.coverage = {
        n: (n if n in ("licorice_gargle", "sore_throat", *covers) else None) for n in nodes
    }
    c.score = sum(v is not None for v in c.coverage.values()) / len(nodes)
    c.outcome_direct = direct
    return c


@pytest.fixture
def fit_state(sample_state: RunState) -> RunState:
    sample_state.paper_design = True
    sample_state.edges = CONFOUNDED
    return sample_state


def ranked(state: RunState) -> list[str]:
    return [c.title.split()[0] for c in sorted(state.datasets, key=lambda c: c.rank or 99)]


def test_a_direct_outcome_beats_a_wider_table_with_a_proxy_outcome(make_llm, fit_state) -> None:
    fit_state.datasets = [
        fitted("proxy", ("smoking", "mucosa"), direct=False),
        fitted("direct", ("smoking",)),
    ]
    llm, fake = make_llm([])

    data.rank_by_fit(fit_state, llm)

    assert ranked(fit_state) == ["direct", "proxy"]
    assert fake.requests == []  # no tie, no model call


def test_an_experiment_or_the_data_of_a_paper_in_the_evidence_comes_first(
    make_llm, fit_state
) -> None:
    fit_state.datasets = [
        fitted("survey", ("smoking", "mucosa")),
        fitted("tanks", (), exposure_assigned=True),
        fitted("trial", (), study_id="s1"),
    ]
    llm, _ = make_llm([pick(2, "q")])  # tanks and trial tie on rules 1-4

    data.rank_by_fit(fit_state, llm)

    assert ranked(fit_state)[2] == "survey"


def test_a_table_with_the_confounder_beats_one_covering_only_a_mediator(
    make_llm, fit_state
) -> None:
    fit_state.datasets = [fitted("mediator", ("mucosa",)), fitted("confounder", ("smoking",))]
    llm, _ = make_llm([])

    data.rank_by_fit(fit_state, llm)

    assert ranked(fit_state) == ["confounder", "mediator"]


ABSTRACT_A = "Mussels were reared for 9 months at four set pCO2 levels; shell growth was measured."
ABSTRACT_B = "Shell thickness was surveyed across sites along a natural pH gradient."


def pick(candidate: int, quote: str) -> str:
    return json.dumps({"candidate": candidate, "reason": "set levels", "quote": quote})


def tied(fit_state: RunState) -> None:
    fit_state.datasets = [
        fitted("survey", ("smoking",), record_title="Survey", record_abstract=ABSTRACT_B),
        fitted("reared", ("smoking",), record_title="Reared", record_abstract=ABSTRACT_A),
    ]


def test_a_tie_goes_to_the_table_the_model_picks_from_the_abstracts(make_llm, fit_state) -> None:
    tied(fit_state)
    llm, fake = make_llm([pick(2, "reared for 9 months at four set pCO2 levels")])

    data.rank_by_fit(fit_state, llm)

    assert ranked(fit_state) == ["reared", "survey"]
    user = fake.requests[0]["messages"][1]["content"]
    assert ABSTRACT_A in user and ABSTRACT_B in user and "sore_throat" in user


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (pick(3, "reared for 9 months"), "not one of the tied tables"),
        (pick(2, "randomized double-blind trial"), "quote not found"),
        (pick(2, "Shell thickness was surveyed"), "quote not found"),  # the other table's text
    ],
)
def test_a_pick_the_harness_cannot_check_keeps_list_order(
    make_llm, fit_state, step_logs, answer, why
) -> None:
    tied(fit_state)
    llm, _ = make_llm([answer])

    data.rank_by_fit(fit_state, llm)

    assert ranked(fit_state) == ["survey", "reared"]
    assert why in step_logs.text


def test_the_record_screen_keeps_whether_the_exposure_was_set(make_llm, sample_state) -> None:
    cands = [record_file(ABALONE, ABALONE_FILES[0])]
    llm, _ = make_llm([judged({"measures_outcome": True, "files": [ABALONE_FILES[0]]})])

    data.screen_records(cands, sample_state, llm)

    assert cands[0].exposure_assigned is True


def test_coverage_scoring_keeps_whether_the_outcome_column_is_direct(
    make_llm, sample_state
) -> None:
    c = make(LICORICE)
    answer = json.loads(coverage(FULL))
    answer["candidates"][0]["outcome_direct"] = False
    llm, _ = make_llm([json.dumps(answer)])

    data.score([c], sample_state, llm)

    assert c.outcome_direct is False


# --- Two tied experiments are both analyzed (T14.12 g) ---


def two_records(fit_state: RunState) -> None:
    """Three tied tables: two sheets of the reared-mussel record, one field-survey table."""
    fit_state.datasets = [
        fitted("reared1", ("smoking",), record_title="Reared", record_abstract=ABSTRACT_A),
        fitted("survey", ("smoking",), record_title="Survey", record_abstract=ABSTRACT_B),
        fitted("reared2", ("smoking",), record_title="Reared", record_abstract=ABSTRACT_A),
    ]


def test_the_tables_tied_at_the_top_are_marked(make_llm, fit_state) -> None:
    two_records(fit_state)
    fit_state.datasets.append(fitted("proxy", ("smoking",), direct=False))
    llm, _ = make_llm([pick(1, "reared for 9 months")])

    data.rank_by_fit(fit_state, llm)

    assert [c.title.split()[0] for c in fit_state.datasets if c.top_tie] == [
        "reared1", "survey", "reared2",
    ]  # fmt: skip


def test_the_second_table_is_the_best_tied_one_from_another_record(make_llm, fit_state) -> None:
    two_records(fit_state)
    llm, fake = make_llm([pick(1, "reared for 9 months")])
    data.rank_by_fit(fit_state, llm)
    fit_state.datasets[0].accepted = True

    second = data.second_table(fit_state, llm)

    assert second is not None and second.title.startswith("survey")
    assert len(fake.requests) == 1  # its record has one tied table: no second pick


def test_no_second_table_when_the_only_other_tied_tables_share_the_winners_record(
    make_llm, fit_state
) -> None:
    two_records(fit_state)
    fit_state.datasets.pop(1)  # drop the survey
    llm, _ = make_llm([pick(1, "reared for 9 months")])
    data.rank_by_fit(fit_state, llm)
    fit_state.datasets[0].accepted = True

    assert data.second_table(fit_state, llm) is None


def test_the_model_picks_among_the_second_records_tied_sheets(make_llm, fit_state) -> None:
    two_records(fit_state)
    llm, fake = make_llm([pick(2, "surveyed across sites"), pick(2, "four set pCO2 levels")])
    data.rank_by_fit(fit_state, llm)  # the survey wins the first pick
    survey = next(c for c in fit_state.datasets if c.title.startswith("survey"))
    survey.accepted = True

    second = data.second_table(fit_state, llm)

    assert second is not None and second.title.startswith("reared2")
    assert len(fake.requests) == 2
