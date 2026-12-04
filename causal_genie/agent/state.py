"""Shared data contracts (PRD §5.5) and the per-run state that makes every run replayable.

Model outputs are validated against these schemas; unknown fields are rejected so a model
cannot slip in fields (e.g. a verdict) that only the controller may set.
"""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

log = logging.getLogger(__name__)


def now() -> datetime:
    """The clock step timings read; tests replace it with a fake one."""
    return datetime.now(UTC)


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


def every_field_required(schema: dict) -> None:
    """Strict structured output needs every field listed as required and none defaulted."""
    schema["required"] = list(schema["properties"])
    for prop in schema["properties"].values():
        prop.pop("default", None)


class Variable(Schema):
    name: str  # short snake_case id, used as the DAG node name
    definition: str  # how it is measured or defined


class CausalQuery(Schema):
    population: str
    exposure: Variable
    comparator: str
    outcome: Variable
    time_window: str | None
    # The whole CausalQuery is the estimand; these fields complete it.
    target: Literal["ATE", "ATT"]  # average effect in everyone vs in the treated
    effect_scale: Literal["risk_difference", "risk_ratio", "odds_ratio", "mean_difference"]
    # ITT vs per-protocol; n/a if observational
    deviation_strategy: Literal["as_assigned", "as_received", "n/a"]
    ambiguities: list[str]  # non-empty → up to 3 clarifying questions in one turn


Design = Literal[
    "meta_analysis",
    "systematic_review",
    "RCT",
    "natural_experiment",
    "cohort",
    "case_control",
    "cross_sectional",
    "case_report",
    "other",
]
# how the study identified its effect
Strategy = Literal["randomization", "adjustment", "DiD", "IV", "RDD", "other", "unclear"]
Direction = Literal["+", "-", "null", "mixed", "unclear"]
# Why a source was left out. The model picks the first five; the harness sets `retracted`.
ExclusionReason = Literal[
    "off_topic",
    "wrong_population",
    "wrong_exposure",
    "wrong_outcome",
    "not_a_study",
    "retracted",
]
# Set only by the harness on a study, never offered to the model: its extraction still failed
# the schema after the repair retry, so the source is skipped, not the run (PRD §5.9).
HarnessExclusion = Literal["extraction_failed"]
PecoMatch = Literal["direct", "indirect"]
# What a review or meta-analysis pools; n/a for any other design.
Pooled = Literal["trials", "observational", "mixed", "n/a"]
# Study fields the extraction model must back with a verbatim quote.
QuotedField = Literal["design", "population", "n", "effect", "adjusted_for", "data_link"]


class Quote(Schema):
    field: QuotedField
    text: str  # copied verbatim from the source text


class QuoteFix(Schema):
    field: QuotedField
    text: str | None  # a verbatim passage, or None if the source has none for this field


class QuoteFixes(Schema):
    """The model's second try at quotes the harness could not find in the source."""

    fixes: list[QuoteFix]


class Extraction(Schema):
    """The model's reading of one source (one call per source). The harness turns it into a
    `Study`, adding what the model must not decide: id, URL, DOI/PMID and retraction status."""

    # paper = the study's own report (article, abstract, preprint, registry entry);
    # secondary = news, blog, Wikipedia or another page describing someone else's study
    source_kind: Literal["paper", "secondary"]
    included: bool
    exclusion_reason: ExclusionReason | None
    # direct = same population and exposure as the question; indirect = a close one
    peco_match: PecoMatch
    # For a secondary source, these describe the study it reports on.
    title: str
    first_author: str | None  # surname only
    year: int | None
    design: Design
    pooled: Pooled
    strategy: Strategy
    population: str
    n: int | None
    effect: str | None
    direction: Direction
    adjusted_for: list[str]
    data_link: str | None
    quotes: list[Quote]

    @model_validator(mode="after")
    def reason_matches_decision(self) -> Self:
        """An excluded source needs a reason; an included one must not have one."""
        if self.included == (self.exclusion_reason is not None):
            raise ValueError("set exclusion_reason if and only if included is false")
        return self


class Study(Schema):
    id: str
    url: str
    doi: str | None
    pmid: str | None
    title: str
    first_author: str | None  # surname; used to dedupe
    year: int | None
    design: Design
    pooled: Pooled  # a review counts at the level of what it pools
    strategy: Strategy
    included: bool
    exclusion_reason: ExclusionReason | HarnessExclusion | None
    peco_match: PecoMatch  # indirect evidence lowers certainty
    population: str
    n: int | None
    effect: str | None
    direction: Direction
    adjusted_for: list[str]  # feeds DAG confounders
    data_link: str | None  # feeds paper → data
    retracted: bool
    secondary_only: bool
    quotes: dict[str, str]  # field → verbatim passage
    publication_types: list[str]  # from Europe PMC; empty if not found there
    full_text: bool  # the extraction read the full page, not just the search snippet
    also_at: list[str]  # other URLs reporting the same study, merged by dedupe


# The kinds of evidence round 1 must search for (PRD §5.3); lets the controller check coverage.
QueryGroup = Literal[
    "best_answer",
    "primary_studies",
    "mechanism",
    "confounders",
    "evidence_against",
    "data_availability",
]


class Query(Schema):
    text: str
    tool: Literal["search", "extract"]  # search = Tavily search; extract = Tavily extract (URL)
    group: QueryGroup
    why: str  # logged in the research log; not used for control

    @model_validator(mode="after")
    def extract_needs_url(self) -> Self:
        """Tavily extract fetches a page, so its text must be a URL the model already found."""
        if self.tool == "extract" and not self.text.startswith(("https://", "http://")):
            raise ValueError(f"extract query must be a URL, got {self.text!r}")
        return self


class ResearchPlan(Schema):
    queries: list[Query]
    done: bool  # a proposal; the controller makes the final call
    done_reason: str


class FirstRoundPlan(ResearchPlan):
    """Round 1 must cover every query group in at most 12 queries.

    A plan that breaks this fails validation, so the client's repair retry and then the
    preset fallback plan handle it like any other schema failure.
    """

    @model_validator(mode="after")
    def covers_every_group(self) -> Self:
        """Reject a round-1 plan that skips a group (e.g. evidence against) or is too long."""
        missing = [g for g in get_args(QueryGroup) if g not in {q.group for q in self.queries}]
        if missing:
            raise ValueError(f"round 1 must cover every group; missing: {', '.join(missing)}")
        if len(self.queries) > 12:
            raise ValueError(f"round 1 allows at most 12 queries, got {len(self.queries)}")
        return self


class FollowUpPlan(ResearchPlan):
    """Later rounds target gaps with at most 6 queries, to bound Tavily credits."""

    @model_validator(mode="after")
    def at_most_six(self) -> Self:
        """Reject an over-long follow-up plan."""
        if len(self.queries) > 6:
            raise ValueError(f"later rounds allow at most 6 queries, got {len(self.queries)}")
        return self


class ResearchRound(Schema):
    """One research round as run: the plan and whether the model or the fallback made it."""

    number: int  # 1-based
    plan: ResearchPlan
    planned_by: Literal["model", "fallback"]
    new_studies: int = 0  # included studies this round added, after dedupe
    missing: list[str] = Field(default_factory=list)  # coverage still missing after the round
    stop_reason: str | None = None  # why the controller stopped after this round, if it did


CertaintyLevel = Literal["very_low", "low", "moderate", "high"]


class Certainty(Schema):
    """Rule-based certainty label (PRD §5.4), set by the controller, never by a model."""

    level: CertaintyLevel
    reasons: list[str]  # the starting level and each step down, in words


class EvidenceFlow(Schema):
    """PRISMA-style counts: sources found → studies after dedupe → included."""

    found: int
    after_dedupe: int
    included: int
    excluded: dict[str, int]  # exclusion reason → count


ClaimKind = Literal[
    "edge",
    "confounder",
    "effect_estimate",
    "null_result",
    "mechanism",
    "data_availability",
    "study_detail",  # design, population or sample size of a study
    "definition",  # how the accepted table's paper defined its exposure or outcome (T14.12)
]


class Claim(Schema):
    id: str
    text: str
    kind: ClaimKind
    study_id: str | None
    quote: str | None
    result_id: str | None
    status: Literal["documented", "assumed", "inferred", "unresolved"]
    grounding: Literal["quote_found", "quote_not_found", "n/a"]
    support: Literal["supports", "partial", "contradicts", "irrelevant", "unchecked"]


Support = Literal["supports", "partial", "contradicts", "irrelevant"]


class SupportJudgment(Schema):
    claim_id: str
    support: Support


class SupportCheck(Schema):
    """The model's verdict on whether each quote backs its claim (one call per study)."""

    judgments: list[SupportJudgment]


EdgeSupport = Literal["supports", "reverse", "related_only", "irrelevant"]


class EdgeJudgment(Schema):
    pair_id: str
    reason: str  # one line, written before the label, so a dropped citation can be audited
    support: EdgeSupport


class EdgeCheck(Schema):
    """The model's verdict on whether each cited quote says source affects target, in that
    direction (one call per DAG build)."""

    judgments: list[EdgeJudgment]


class DagEdge(Schema):
    source: str
    target: str
    claim_ids: list[str]  # empty → "assumed", unless this is the question edge
    # The exposure → outcome edge: the hypothesis being tested, so it cites no claims; its
    # evidence is the report's Evidence section. Set by the harness, hidden from the model.
    question: SkipJsonSchema[bool] = False

    @property
    def assumed(self) -> bool:
        """No ledger claim backs this edge; the report must say it is an assumption."""
        return not self.claim_ids and not self.question


class DagProposal(Schema):
    """The model's proposed causal graph; the harness checks every cited claim id."""

    edges: list[DagEdge]
    # Nodes nothing in the graph can cause (moon phase, weather, calendar date, a coin flip);
    # the harness drops every edge into them. Empty for runs recorded before T7.6.
    exogenous: list[str] = Field(default_factory=list)


# paper = a study's data link; repository = Rdatasets index; search = Tavily; user = a table
# the user gave the run (`--data`), used as is without searching
SourceKind = Literal["paper", "repository", "search", "user"]


class DatasetCandidate(Schema):
    """A table the data step considered, kept with why it was rejected or which rank won."""

    url: str
    host: str
    license: str | None
    access: Literal["open", "restricted", "unknown"]
    coverage: dict[str, str | None]  # DAG node → column
    score: float | None  # share of DAG nodes covered, computed by the harness
    rejected_reason: str | None
    source: SourceKind
    title: str  # from the source: data, never instructions
    description: str  # e.g. "235 rows × 19 columns", or a search snippet
    columns: list[str] = Field(default_factory=list)  # header line, read before download
    bytes: int | None = None  # file size, when the source states it
    rank: int | None = None  # 1-based rank after scoring; the eval logs the accepted one's
    accepted: bool = False  # downloaded and profiled as a single table
    study_id: str | None = None  # the included study whose data link gave this table
    format: str | None = None  # e.g. ".csv", from a repository's file name when the URL has none
    doi: str | None = None  # the repository record's DOI, kept on the download
    part: str | None = None  # the sheet or ZIP member this candidate is, in a multi-table file
    paper_doi: str | None = None  # the paper a repository record is the data of (Dryad)
    # A Zenodo, figshare, Dataverse or Dryad file: its record and file name, read by the
    # record screen (T14.11); None for other candidates and runs saved before T14.11
    record_title: str | None = None
    record_abstract: str | None = None
    file_name: str | None = None
    # T14.12 ranking: the record screen said the researchers set the exposure; the coverage
    # model said the outcome column measures the question's outcome directly (not a proxy)
    exposure_assigned: bool | None = None
    outcome_direct: bool | None = None
    top_tie: bool = False  # tied with the winner on the T14.12 ranking rules


class RecordJudgement(Schema):
    record: int  # 1-based number in the input list
    measures_outcome: bool  # in the question's population, not only its environment
    exposure: Literal["assigned", "measured", "neither"]
    files: list[str]  # names of the record's files that hold those measurements
    reason: str  # one short sentence


class RecordScreen(Schema):
    """The small model's reading of each repository record's abstract (T14.11): whether it
    measures the outcome, and in which files. The harness drops records and files from it."""

    records: list[RecordJudgement]


class PaperDefinition(Schema):
    definition: str  # in a few words, with any levels or threshold as the paper writes them
    quote: str  # copied verbatim from the paper's text


class SetFactor(Schema):
    column: str  # the table column holding another factor the researchers set (e.g. warming)
    quote: str  # verbatim: shows the researchers set it


class Experiment(Schema):
    """The paper's experiment: the researchers set the exposure's levels (T14.12). The
    harness checks every part against the paper's text and the table before using it."""

    exposure_column: str  # the table column holding the exposure levels
    control: float  # the control level, in the column's units
    treatments: list[float]  # the treatment levels
    quote: str  # verbatim: shows the levels were set, with their numbers
    other_factors: list[SetFactor]  # set together with the exposure in some groups


class PaperDesign(Schema):
    """How the accepted table's own paper defined its exposure and outcome, and its
    experiment if the researchers set the exposure levels (T14.12); each backed by verbatim
    quotes the harness checks; null where the text doesn't say."""

    # `experiment` has a default only so paper reads recorded before it still load.
    model_config = ConfigDict(extra="forbid", json_schema_extra=every_field_required)

    exposure: PaperDefinition | None
    outcome: PaperDefinition | None
    experiment: Experiment | None = None


class NodeColumn(Schema):
    node: str
    column: str | None  # column(s) that hold or derive the node; None if the table lacks it


class CandidateCoverage(Schema):
    # `outcome_direct` has a default only so answers recorded before T14.12 still load.
    model_config = ConfigDict(extra="forbid", json_schema_extra=every_field_required)

    candidate: int  # 1-based number in the input list
    coverage: list[NodeColumn]
    # the outcome's column measures the question's outcome itself, not a proxy or a step on
    # the way (e.g. shell growth for "growth", not shell thickness)
    outcome_direct: bool = True


class TablePick(Schema):
    """The small model's choice among tables tied on the harness's rules (T14.12), backed by
    a verbatim quote from the chosen table's abstract."""

    candidate: int  # 1-based number in the input list
    reason: str  # one sentence: why it answers the question better or is more robust
    quote: str  # verbatim from that table's abstract (or title/description if none)


class DataCoverage(Schema):
    """The small model's reading of which DAG nodes each candidate table covers."""

    candidates: list[CandidateCoverage]


class ColumnProfile(Schema):
    name: str
    dtype: str
    missing: int
    unique: int
    min: float | None  # numeric columns only
    max: float | None
    mean: float | None
    # A text column with at most 5 distinct values: those labels, each cut to 40 characters
    # (e.g. treatment arms "High", "Low"), so a model can name a level without guessing its
    # spelling; never more, since longer lists can identify people. None for other columns.
    labels: list[str] | None = None


class TableProfile(Schema):
    """Column names and summaries of a downloaded table: all a model may ever see of it."""

    rows: int
    columns: list[ColumnProfile]


# How the harness computes a node from its columns; a fixed menu, so no model-written code runs.
DeriveRule = Literal["day_of_week", "weekend", "holiday", "season", "full_moon", "cutoff", "equals"]


class NodeMapping(Schema):
    # `level` has a default only so runs recorded before it existed still load and replay.
    model_config = ConfigDict(extra="forbid", json_schema_extra=every_field_required)

    node: str
    # empty: the table lacks the node; a date rule takes one date column or year, month, day
    columns: list[str]
    derive: DeriveRule | None  # None: use the one column as it is
    cutoff: float | None  # derive="cutoff" only: node = any column > cutoff
    categorical: bool  # numeric codes that name categories (e.g. 1 = Monday), not amounts
    level: str | None = None  # derive="equals" only: node = 1 where the column is this value
    # derive="cutoff" only: the `definition` claim from the table's paper stating the cutoff
    # (T14.12); the
    # harness refuses a cutoff without one. Defaults only so older runs still load.
    cutoff_claim: str | None = None
    # Set by the harness from the paper's experiment, hidden from the model: node = 0 at the
    # control level, 1 at a treatment level, missing at any other value
    control: SkipJsonSchema[float | None] = None
    treatments: SkipJsonSchema[list[float]] = Field(default_factory=list)


class Mapping(Schema):
    """The small model's column ↔ node proposal; the harness checks it, the user confirms it."""

    nodes: list[NodeMapping]
    unit: str | None  # column naming a unit seen in several rows (a panel); else None
    time: str | None  # column giving each row's period in a panel; else None
    # Set by the harness, hidden from the model: each cutoff it refused and why (T14.12)
    refused: SkipJsonSchema[list[str]] = Field(default_factory=list)
    # Set by the harness: column → the value rows keep (another factor the experiment set,
    # held at its value in the control group), so the arms differ only by the exposure
    hold: SkipJsonSchema[dict[str, float]] = Field(default_factory=dict)


class Adjustment(Schema):
    """What to adjust for, picked from the DAG by `identify` (DoWhy backdoor criterion)."""

    adjust_for: list[str] | None  # None: no valid set among the nodes the table has
    missing: list[str]  # nodes a valid set needs that the table lacks
    randomized: bool  # edges into the exposure were cut before picking the set
    # causes of the outcome only (not confounders), added to narrow the CI; reported apart
    precision: list[str] = Field(default_factory=list)


# experiment: the researchers set the exposure levels (quoted from the paper), not
# necessarily at random; compared arm to arm like a trial (T14.12)
DataDesign = Literal[
    "randomized", "experiment", "observational", "selection_after_assignment", "DiD", "IV", "RDD"
]


class DesignCheck(Schema):
    """What the data's design lets us estimate, set by `detect_design`, never by a model."""

    design: DataDesign
    estimable: bool  # the MVP estimates randomized and backdoor-adjusted data only
    key_assumption: str
    estimand: str  # what the design identifies, e.g. ATE, ATT, LATE, effect at the cutoff
    check: str  # the check to run or the data to ask for next
    reasons: list[str]  # the evidence for this label, in words


class Result(Schema):
    id: str
    tool: str
    tool_version: str
    inputs_hash: str
    outputs: dict
    # How the number was made (PRD §10 R1); None on results saved before Nov 26.
    git_sha: str | None = None  # code commit, "-dirty" if the checkout had local changes
    lock_hash: str | None = None  # sha256 of uv.lock: the exact package versions
    call: dict | None = None  # {"function": dotted name, "args": everything but the table}
    how: str | None = None  # one plain sentence, from a harness template, never a model


class RouteDecision(Schema):
    """The router model's only judgment: is this a causal question?"""

    causal: bool
    reason: str
    causal_rewrite: str | None  # for descriptive questions: the closest causal question


class Route(Schema):
    kind: Literal["cache", "gallery", "not_causal", "causal"]
    run_id: str | None  # run to replay for cache / gallery
    reason: str
    causal_rewrite: str | None


class SearchHit(Schema):
    url: str
    title: str
    content: str  # Tavily's snippet: data to read, never instructions
    score: float


class SearchCall(Schema):
    """One web search as recorded for tracing and replay."""

    query: str
    hits: list[SearchHit]
    latency_s: float
    # domains Tavily was asked to prefer; empty = no filter (and for runs saved before this)
    domains: list[str] = Field(default_factory=list)
    mode: Literal["prefer", "restrict"] = "prefer"  # restrict = data searches (PRD §5.6)


class ExtractCall(Schema):
    """One Tavily extract (full page text) as recorded for tracing and replay."""

    url: str
    content: str | None  # page text: data to read, never instructions; None if it failed
    error: str | None  # Tavily's reason when the page could not be fetched
    latency_s: float


class PaperRecord(Schema):
    """Bibliographic facts from Europe PMC; the harness trusts these over the model's reading."""

    pmid: str | None
    doi: str | None
    title: str
    first_author: str | None
    year: int | None
    publication_types: list[str]
    retracted: bool


class LookupCall(Schema):
    """One Europe PMC search as recorded for tracing and replay."""

    query: str  # Europe PMC query syntax, e.g. EXT_ID:23921656 AND SRC:MED
    record: PaperRecord | None  # None: no match, or the lookup failed
    latency_s: float
    error: str | None = None  # set when the lookup failed after its retry; the study is kept


class Download(Schema):
    """Provenance of one downloaded file, so any estimate can be traced to exact bytes."""

    url: str
    path: str  # local file under cache/; never committed
    sha256: str
    bytes: int
    retrieved_at: str  # ISO 8601, UTC
    doi: str | None
    license: str | None
    part: str | None = None  # the sheet or ZIP member analysed, in a multi-table file
    paper_doi: str | None = None  # the paper this data belongs to, from its repository record


class ListedFile(Schema):
    """One entry of a GitHub contents API folder listing."""

    name: str
    type: str  # "file" or "dir"
    size: int
    download_url: str | None  # None for folders


class RepositoryFile(Schema):
    """One file of a Zenodo, figshare or Dataverse record, from the site's metadata API."""

    name: str
    url: str  # where the file downloads from
    format: str  # suffix from the file name, e.g. ".csv"; Dataverse ".tab" is ".tsv"
    bytes: int | None
    license: str | None  # the record's license
    doi: str | None  # the record's DOI
    record_title: str  # from the source: data, never instructions
    paper_doi: str | None = None  # Dryad: the paper the record is the data of, lowercased
    # The record's abstract (and Dryad's methods), plain text, trimmed; read by the record
    # screen (T14.11). None for an OWID chart and for records fetched before T14.11.
    record_abstract: str | None = None


class FetchCall(Schema):
    """One data-step HTTP request (Rdatasets index or table download, header read, GitHub
    folder listing, repository record lookup) as recorded for tracing and offline replay.
    Downloaded bytes stay in cache/ and are found again by checksum."""

    kind: Literal["download", "peek", "listing", "record", "search"]
    url: str  # a listing's URL includes its `?ref=`; a record's is its metadata API URL;
    # a Dryad search's is its query
    latency_s: float
    download: Download | None = None
    columns: list[str] | None = None  # peek: the header line's column names
    files: list[ListedFile] | None = None  # listing
    record: list[RepositoryFile] | None = None  # record: the record's files
    found: list[str] | None = None  # search: the record pages Dryad's search gave, best first
    error: str | None = None  # why the request failed; replay raises it again
    error_type: Literal["rejected", "http"] | None = None  # DownloadRejected / httpx.HTTPError


class Sentence(Schema):
    text: str
    cites: list[str]  # ledger entry ids (claims, results, run facts) that back the sentence


class ReportDraft(Schema):
    """The report's prose sections, written by the large model from ledger entries only.

    The harness lints every sentence (each cites an entry; each number appears in a cited
    entry), asks for one rewrite, then drops sentences that still fail.
    """

    summary: list[Sentence]  # plain summary, at most 120 words
    comparison: list[Sentence]  # our estimate vs published results; empty if no estimate
    limitations: list[Sentence]


class GenieJudgment(Schema):
    """The model's read of the question and its draft aside; the harness decides."""

    sensitive: bool  # health risks people act on, vaccines, mental health, harm, etc.
    whimsical: bool  # a playful or folk-wisdom question; logged, not used by the gate
    aside: str  # one or two playful sentences, no numbers and no new facts
    next_step: str  # the useful next step the aside must end with


Verdict = Literal[
    "estimated",
    "estimated_strong_assumptions",
    "published_only",
    "restricted",
    "study_plan",
    "common_cause",
    "insufficient",
    "not_causal",
]


class LLMCall(Schema):
    """One model call as recorded for tracing, token counts and replay."""

    prompt_name: str
    tier: Literal["small", "large"]
    model: str
    user_content: str
    response: str  # final output text; schema-valid unless `error` is set
    tokens_in: int  # summed over the repair attempt, if any
    tokens_out: int
    latency_s: float
    error: str | None = None  # validation error left after the repair attempt
    # one per attempt; "length" means the token cap cut the output (reasoning counts toward it)
    finish_reasons: list[str] = Field(default_factory=list)


class StepTiming(Schema):
    """Wall time of one step, or of one research round inside the research step."""

    name: str  # "route", "research", "research round 2", ...
    started_at: datetime
    seconds: float | None = None  # None: the step never finished (the process was killed)


class OtherAnalysis(Schema):
    """A second table tied with the accepted one on the ranking rules, from another study
    record, analyzed on its own (T14.12): its own paper read, mapping, design and estimate.
    The verdict still comes from the first table; the report shows both."""

    dataset: DatasetCandidate
    download: Download
    profile: TableProfile | None
    mapping: Mapping | None
    mapping_confirmed: bool
    design: DesignCheck | None
    adjustment: Adjustment | None
    experiment: Experiment | None
    results: list[Result]


class RunState(Schema):
    run_id: str
    question: str
    route: Route | None = None
    # clarifying question → user's answer; replay reuses the answers
    clarifications: dict[str, str] = Field(default_factory=dict)
    query: CausalQuery | None = None
    rounds: list[ResearchRound] = Field(default_factory=list)
    studies: list[Study] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)  # the claim ledger
    certainty: Certainty | None = None  # set by the controller after research
    edges: list[DagEdge] = Field(default_factory=list)
    # Nodes the model judged nothing can cause (no source backs this), and the edges into them
    # the harness dropped; the report shows both as assumptions
    exogenous: list[str] = Field(default_factory=list)
    exogenous_dropped: list[DagEdge] = Field(default_factory=list)
    datasets: list[DatasetCandidate] = Field(default_factory=list)
    # Data-step rules the run used, so a saved run replays under its own: headers read, and
    # whether repository records were screened on their abstracts (with at most 5 files a
    # record and scoring in batches of 10). The defaults are the rules before T14.11.
    top_n: int = 10
    screen_records: bool = False
    # T14.12: repository files are linked to an included study by paper DOI, the accepted
    # table's own paper is read for its exposure and outcome definitions, a mapping cutoff
    # must cite one that states its number, and a numeric outcome stays numeric under a
    # mean difference. False for runs saved before T14.12.
    paper_design: bool = False
    experiment: Experiment | None = None  # the paper's experiment, after the harness's checks
    other_analyses: list[OtherAnalysis] = Field(default_factory=list)  # a tied second table
    profile: TableProfile | None = None  # the accepted dataset's profile
    mapping: Mapping | None = None  # column ↔ node mapping after the harness's checks
    mapping_confirmed: bool = False  # the user said yes; False when nobody was asked
    design: DesignCheck | None = None
    adjustment: Adjustment | None = None
    results: list[Result] = Field(default_factory=list)
    searches: list[SearchCall] = Field(default_factory=list)
    extracts: list[ExtractCall] = Field(default_factory=list)
    lookups: list[LookupCall] = Field(default_factory=list)
    downloads: list[Download] = Field(default_factory=list)
    fetches: list[FetchCall] = Field(default_factory=list)  # data-step HTTP, for replay
    verdict: Verdict | None = None  # set by the controller only
    step: str | None = None  # the step running now, or the one that failed
    failure: str | None = None  # API or schema error that stopped the run; report is partial
    prose: ReportDraft | None = None  # model-written report sections, after lint
    genie: str | None = None  # the Genie's aside, if the gate allowed one
    report: str | None = None
    llm_calls: list[LLMCall] = Field(default_factory=list)
    versions: dict[str, str] = Field(default_factory=dict)  # models, tools, package
    timings: list[StepTiming] = Field(default_factory=list)  # in start order

    @contextmanager
    def timed(self, name: str, step: bool = True) -> Generator[None]:
        """Time the block as `name`, even when it fails. With `step`, it is also the step
        now running, so a failure names it; a research round passes False, so a failure
        inside it still names the step that ran it."""
        if step:
            self.step = name
        timing = StepTiming(name=name, started_at=now())
        self.timings.append(timing)
        try:
            yield
        finally:
            timing.seconds = (now() - timing.started_at).total_seconds()
            log.info("run_id=%s step=%s seconds=%.1f", self.run_id, name, timing.seconds)

    @property
    def tokens(self) -> dict[str, int]:
        """Total model tokens in and out across the run, for cost tracking."""
        return {
            "in": sum(c.tokens_in for c in self.llm_calls),
            "out": sum(c.tokens_out for c in self.llm_calls),
        }

    @property
    def llm_latency_s(self) -> float:
        """Total time spent waiting on the model across the run."""
        return sum(c.latency_s for c in self.llm_calls)

    def save(self, runs_dir: Path) -> Path:
        """Write `runs_dir/<run_id>/state.json` so the run can be inspected or replayed."""
        path = runs_dir / self.run_id / "state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> "RunState":
        """Read a run saved by `save`, validating it against the schema."""
        return cls.model_validate_json(path.read_text())
