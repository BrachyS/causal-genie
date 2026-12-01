import logging
from typing import cast

import pandas as pd
import pytest

from causal_genie.agent.state import DeriveRule, Mapping, NodeMapping
from causal_genie.tools.derive import (
    day_of_week,
    full_moon,
    node_table,
    node_values,
    season,
    to_dates,
    us_holiday,
    weekend,
)

# Total lunar eclipses happen at full moon; dates (UTC) from NASA's eclipse catalogue.
ECLIPSE_FULL_MOONS = [
    "2000-01-21", "2000-07-16", "2001-01-09", "2003-05-16", "2003-11-09", "2004-10-28",
    "2007-03-03", "2007-08-28", "2008-02-21", "2010-12-21", "2011-06-15", "2014-04-15",
    "2014-10-08",
]  # fmt: skip


def dates(*days: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(days)))


def test_full_moon_matches_published_eclipse_dates() -> None:
    flags = full_moon(dates(*ECLIPSE_FULL_MOONS))

    assert flags.tolist() == [1] * len(ECLIPSE_FULL_MOONS)


def test_full_moon_is_one_day_per_lunar_month() -> None:
    year = pd.Series(pd.date_range("2012-01-01", "2012-12-31"))

    flags = full_moon(year)

    assert flags.sum() == 13  # 2012 had a blue moon (Aug 2 and Aug 31)
    assert flags[year == pd.Timestamp("2012-08-31")].item() == 1
    assert flags[year == pd.Timestamp("2012-08-30")].item() == 0


def test_dates_from_year_month_day_columns_or_one_date_column() -> None:
    df = pd.DataFrame({"year": [2000], "month": [1], "date_of_month": [21], "d": ["2000-01-21"]})

    assert to_dates(df, ["year", "month", "date_of_month"]).tolist() == [pd.Timestamp("2000-01-21")]
    assert to_dates(df, ["d"]).tolist() == [pd.Timestamp("2000-01-21")]
    with pytest.raises(ValueError, match="date"):
        to_dates(df, ["year", "month"])


def test_calendar_rules() -> None:
    d = dates("2000-07-04", "2000-07-05", "2000-11-23", "2000-12-25", "2000-07-08")

    assert day_of_week(d).tolist() == ["Tue", "Wed", "Thu", "Mon", "Sat"]
    assert weekend(d).tolist() == [0, 0, 0, 0, 1]
    assert us_holiday(d).tolist() == [1, 0, 1, 1, 0]  # July 4, Thanksgiving, Christmas
    assert season(dates("2000-01-15", "2000-04-15", "2000-07-15", "2000-10-15")).tolist() == [
        "winter", "spring", "summer", "autumn",
    ]  # fmt: skip


def node(name: str, columns: list[str], derive=None, cutoff=None, categorical=False):
    return NodeMapping(
        node=name, columns=columns, derive=derive, cutoff=cutoff, categorical=categorical
    )


def test_node_table_builds_one_column_per_mapped_node() -> None:
    raw = pd.DataFrame(
        {
            "year": [2000, 2000],
            "month": [1, 1],
            "date_of_month": [21, 22],
            "day_of_week": [5, 6],
            "births": [11000, 9000],
            "pain": [0, 3],
        }
    )
    mapping = Mapping(
        nodes=[
            node("full_moon", ["year", "month", "date_of_month"], derive="full_moon"),
            node("birth", ["births"]),
            node("weekday", ["day_of_week"], categorical=True),
            node("sore_throat", ["pain"], derive="cutoff", cutoff=0),
            node("parity", []),  # not in the table
        ],
        unit=None,
        time=None,
    )

    table = node_table(raw, mapping)

    assert list(table.columns) == ["full_moon", "birth", "weekday", "sore_throat"]
    assert table["full_moon"].tolist() == [1, 0]
    assert table["weekday"].tolist() == ["5", "6"]
    assert table["sore_throat"].tolist() == [0, 1]


def test_node_table_keeps_panel_unit_and_time_columns() -> None:
    raw = pd.DataFrame({"city": ["a", "a"], "month": [1, 2], "launched": [0, 1]})
    mapping = Mapping(nodes=[node("launch", ["launched"])], unit="city", time="month")

    assert list(node_table(raw, mapping).columns) == ["launch", "city", "month"]


def test_cutoff_keeps_missing_values_missing() -> None:
    raw = pd.DataFrame({"pain": [0, 3, None]})
    mapping = Mapping(nodes=[node("sore", ["pain"], "cutoff", 0)], unit=None, time=None)

    assert node_table(raw, mapping)["sore"].tolist()[:2] == [0, 1]
    assert pd.isna(node_table(raw, mapping)["sore"].iloc[2])


def test_cutoff_over_several_columns_is_yes_if_any_is_above() -> None:
    """E.g. any sore throat in 24 h from pain scores at 4 time points."""
    raw = pd.DataFrame(
        {
            "pain_30m": [0, 0, 2, None, 0, None],
            "pain_4h": [0, 1, None, 0, None, None],
        }
    )
    mapping = Mapping(
        nodes=[node("sore", ["pain_30m", "pain_4h"], "cutoff", 0)], unit=None, time=None
    )

    sore = node_table(raw, mapping)["sore"]

    # yes if any score is above; no only if every score is there and none is above
    assert sore.iloc[:3].tolist() == [0, 1, 1]
    assert sore.iloc[3:].isna().all()


def test_impossible_dates_become_missing_and_are_logged(caplog) -> None:
    # Live D0 (run 20261114-203202-cae574): mosaicData::Birthdays has 309 rows dated Feb 29
    # in non-leap years (e.g. 1969-02-29); building dates from them crashed the run.
    df = pd.DataFrame({"y": [1969, 1969, 1972], "m": [2, 3, 2], "d": [29, 1, 29]})

    with caplog.at_level(logging.WARNING):
        dates = to_dates(df, ["y", "m", "d"])

    assert dates.isna().tolist() == [True, False, False]  # 1972 was a leap year
    assert "1 rows have an invalid date" in caplog.text


@pytest.mark.parametrize("rule", ["day_of_week", "weekend", "holiday", "season", "full_moon"])
def test_every_date_rule_keeps_an_invalid_date_missing(rule: str) -> None:
    df = pd.DataFrame({"date": ["1969-02-29", "1969-03-01"]})
    m = NodeMapping(
        node="n", columns=["date"], derive=cast(DeriveRule, rule), cutoff=None, categorical=False
    )

    values = node_values(df, m)

    assert values.isna().tolist() == [True, False]


def test_timezone_dates_are_plain_calendar_days_so_the_full_moon_is_found() -> None:
    # Live D0 (run 20261114-203202-cae574): mosaicData::Birthdays dates look like
    # "1969-01-01T00:00:00Z"; compared with tz-naive moon days, no row was ever a full moon,
    # and the estimate came out as exactly 0 with no error.
    df = pd.DataFrame({"date": ["2000-01-21T00:00:00Z", "2000-01-22T00:00:00Z"]})

    dates = to_dates(df, ["date"])

    assert dates.dt.tz is None
    assert full_moon(dates).tolist() == [1, 0]  # full moon 2000-01-21 (a lunar eclipse)


def equals(level: str | None) -> NodeMapping:
    return NodeMapping(
        node="black_name", columns=["race"], derive="equals", cutoff=None, categorical=False,
        level=level,
    )  # fmt: skip


def test_equals_codes_one_value_of_a_two_value_text_column_as_1() -> None:
    # Live run 20261126-184205-442733: openintro::resume holds race as "white"/"black",
    # which no rule could turn into the 0/1 exposure the estimators need.
    df = pd.DataFrame({"race": ["white", "Black", None, "black "]})  # case and spaces ignored

    values = node_values(df, equals("black"))

    assert values.tolist()[:2] == [0, 1] and values.tolist()[3] == 1
    assert values.isna().tolist() == [False, False, True, False]


@pytest.mark.parametrize(
    ("race", "level"),
    [
        (["white", "black", "asian"], "black"),  # three values: "not black" mixes two groups
        (["afam", "cauc"], "black"),  # the level is not a value of the column
    ],
)
def test_equals_leaves_the_node_missing_unless_the_column_has_two_values_and_the_level(
    race, level, caplog
) -> None:
    with caplog.at_level(logging.WARNING):
        values = node_values(pd.DataFrame({"race": race}), equals(level))

    assert values.isna().all()
    assert "black_name" in caplog.text


def test_an_experiments_exposure_is_its_control_level_against_its_treatment_levels() -> None:
    df = pd.DataFrame({"co2": [380, 550, 1000, 900]})
    m = NodeMapping(
        node="oa", columns=["co2"], derive=None, cutoff=None, categorical=False,
        control=380, treatments=[550, 1000],
    )  # fmt: skip

    assert node_values(df, m).tolist()[:3] == [0, 1, 1]
    assert pd.isna(node_values(df, m).iloc[3])  # not a level of the experiment


def test_node_table_keeps_only_rows_where_set_factors_are_at_their_control_value() -> None:
    df = pd.DataFrame({"co2": [380, 1000, 1000], "temp": [14, 14, 16], "y": [1.0, 2.0, 3.0]})
    nodes = [
        NodeMapping(node=n, columns=[c], derive=None, cutoff=None, categorical=False)
        for n, c in (("oa", "co2"), ("y", "y"))
    ]
    mapping = Mapping(nodes=nodes, unit=None, time=None, hold={"temp": 14})

    assert node_table(df, mapping)["y"].tolist() == [1.0, 2.0]
