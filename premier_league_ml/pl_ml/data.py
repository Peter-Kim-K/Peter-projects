"""Download and cache Premier League data.

Sources
-------
* football-data.co.uk  - match results, shots, shots on target, bookmaker odds (one CSV per season)
* vaastav/Fantasy-Premier-League (GitHub) - per-player, per-gameweek FPL stats, including
  expected goals / assists from 2022-23 onwards. Summing player xG per fixture gives team xG.

Everything is cached under ``data/raw`` so repeated runs are offline and fast.
Pass ``refresh=True`` (or delete the file) to re-download the current season.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

# football-data.co.uk season codes ("2526" = 2025-26)
FD_SEASONS = ["1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
FD_URL = "https://www.football-data.co.uk/mmz4281/{season}/E0.csv"
FD_FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"

# FPL seasons with team + position in merged_gw.csv
FPL_SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
FPL_BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/"

CURRENT_FD, CURRENT_FPL = FD_SEASONS[-1], FPL_SEASONS[-1]

# FPL team name -> football-data.co.uk team name (only the ones that differ)
FPL_TO_FD = {
    "Man Utd": "Man United",
    "Spurs": "Tottenham",
    "Sheffield Utd": "Sheffield United",
    "Coventry City": "Coventry",
    "Hull City": "Hull",
    "Ipswich Town": "Ipswich",
    "Luton Town": "Luton",
    "Leicester City": "Leicester",
    "Norwich City": "Norwich",
}

# Columns kept from football-data (later seasons have ~130 columns, mostly odds)
FD_COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST",
           "HC", "AC", "HY", "AY", "HR", "AR", "B365H", "B365D", "B365A",
           "PSCH", "PSCD", "PSCA", "AvgH", "AvgD", "AvgA"]


def _cached_csv(url: str, path: Path, refresh: bool = False, **read_kw) -> pd.DataFrame:
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(url, **read_kw).to_csv(path, index=False)
    return pd.read_csv(path, low_memory=False)


def load_matches(refresh_current: bool = False) -> pd.DataFrame:
    """All PL matches since 2016-17 with a ``Season`` column and parsed dates."""
    frames = []
    for s in FD_SEASONS:
        df = _cached_csv(FD_URL.format(season=s), RAW / "matches" / f"E0_{s}.csv",
                         refresh=refresh_current and s == CURRENT_FD, encoding="latin-1")
        # Select columns first, then add Season -> avoids the fragmentation warning
        df = df[[c for c in FD_COLS if c in df.columns]].dropna(subset=["HomeTeam"]).assign(Season=s)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    return df.sort_values("Date", kind="stable").reset_index(drop=True)


def load_fd_fixtures() -> pd.DataFrame:
    """Upcoming PL fixtures published by football-data.co.uk (always re-downloaded)."""
    f = pd.read_csv(FD_FIXTURES_URL, encoding="latin-1")
    f = f[f.iloc[:, 0].astype(str).str.contains("E0")]
    f = f[["Date", "HomeTeam", "AwayTeam"]].copy()
    f["Date"] = pd.to_datetime(f["Date"], dayfirst=True, format="mixed")
    return f


def load_fpl_gws(refresh_current: bool = False) -> pd.DataFrame:
    """Per-player per-fixture FPL rows for all seasons in FPL_SEASONS."""
    frames = []
    for s in FPL_SEASONS:
        df = _cached_csv(FPL_BASE.format(season=s) + "gws/merged_gw.csv", RAW / "fpl" / s / "merged_gw.csv",
                         refresh=refresh_current and s == CURRENT_FPL, on_bad_lines="skip")
        frames.append(df.assign(season=s))
    df = pd.concat(frames, ignore_index=True)
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"], utc=True)
    df["was_home"] = df["was_home"].astype(str).str.lower().eq("true")
    df["position"] = df["position"].replace({"GKP": "GK"})
    return df


def load_fpl_current_meta(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """fixtures / teams / players_raw for the current FPL season."""
    base = FPL_BASE.format(season=CURRENT_FPL)
    return {name: _cached_csv(base + f"{name}.csv", RAW / "fpl" / CURRENT_FPL / f"{name}.csv", refresh=refresh)
            for name in ("fixtures", "teams", "players_raw")}


FPL_API = "https://fantasy.premierleague.com/api/"
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def _api(path: str) -> dict | list:
    import requests
    r = requests.get(FPL_API + path, timeout=30, headers={"User-Agent": "pl-ml/0.1"})
    r.raise_for_status()
    return r.json()


def load_fpl_api_state() -> dict:
    """Live state from the official FPL API: players, teams, fixtures and the next gameweek."""
    boot, fixtures = _api("bootstrap-static/"), pd.DataFrame(_api("fixtures/"))
    teams = pd.DataFrame(boot["teams"])[["id", "name"]]
    players = pd.DataFrame(boot["elements"])
    players["position"] = players["element_type"].map(POSITIONS)
    players["full_name"] = players["first_name"] + " " + players["second_name"]
    fixtures["kickoff_time"] = pd.to_datetime(fixtures["kickoff_time"], utc=True)
    next_gw = next(e["id"] for e in boot["events"] if e["is_next"])
    return {"players": players, "teams": teams, "fixtures": fixtures, "next_gw": next_gw}


def fpl_api_gw_rows(state: dict, gws: list[int], names: dict[int, str]) -> pd.DataFrame:
    """Build merged_gw-style rows for gameweeks the GitHub dataset hasn't published yet.

    ``names`` maps element id -> player name used in the historical data, so rows join up.
    Double-gameweek stats come combined from the API, so they're attached to the first fixture.
    """
    team_name = state["teams"].set_index("id")["name"]
    p = state["players"].set_index("id")
    fx = state["fixtures"].set_index("id")
    rows = []
    for gw in gws:
        for el in _api(f"event/{gw}/live/")["elements"]:
            if not el["explain"] or el["id"] not in p.index:
                continue
            f = fx.loc[el["explain"][0]["fixture"]]
            if not f["finished_provisional"]:  # skip fixtures still in progress / not played
                continue
            team = p.at[el["id"], "team"]
            home = f["team_h"] == team
            rows.append({**el["stats"], "element": el["id"], "GW": gw, "fixture": f.name,
                         "name": names.get(el["id"], p.at[el["id"], "full_name"]),
                         "position": p.at[el["id"], "position"], "team": team_name[team],
                         "was_home": home, "opponent_team": f["team_a"] if home else f["team_h"],
                         "kickoff_time": f["kickoff_time"], "value": p.at[el["id"], "now_cost"],
                         "team_h_score": f["team_h_score"], "team_a_score": f["team_a_score"]})
    df = pd.DataFrame(rows)
    num = ["influence", "creativity", "threat", "ict_index", "expected_goals", "expected_assists",
           "expected_goal_involvements", "expected_goals_conceded"]
    df[num] = df[num].astype(float)
    return df.assign(season=CURRENT_FPL)


def team_xg_from_fpl(gws: pd.DataFrame) -> pd.DataFrame:
    """Team-level xG per fixture, built by summing player expected_goals.

    Returns one row per fixture: Date, HomeTeam, AwayTeam (football-data names), HxG, AxG.
    Only seasons where FPL publishes expected_goals (2022-23+) produce rows.
    """
    g = gws.dropna(subset=["expected_goals"]).copy()
    g["team_fd"] = g["team"].replace(FPL_TO_FD)
    per_team = (g.groupby(["season", "fixture", "was_home"])
                 .agg(team=("team_fd", "first"), xg=("expected_goals", "sum"),
                      kickoff=("kickoff_time", "first"))
                 .reset_index())
    home = per_team[per_team.was_home].rename(columns={"team": "HomeTeam", "xg": "HxG"})
    away = per_team[~per_team.was_home].rename(columns={"team": "AwayTeam", "xg": "AxG"})
    fx = home.merge(away[["season", "fixture", "AwayTeam", "AxG"]], on=["season", "fixture"])
    # Kickoffs are UTC; convert to UK date to line up with football-data's Date column
    fx["Date"] = fx["kickoff"].dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    return fx[["Date", "HomeTeam", "AwayTeam", "HxG", "AxG"]]
