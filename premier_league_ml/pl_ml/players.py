"""Player performance prediction: FPL points, goals and assists for the next gameweek.

Each training row is one player in one fixture. Features use only what was known before kickoff:
  * the player's rolling 3- and 8-match averages: minutes, starts, points, goals, assists, xG, xA,
    bonus, BPS, ICT components, clean sheets, saves, xG conceded
  * position, price, home/away
  * team and opponent strength: Elo (from the match model) and rolling team xG for / against

Three gradient-boosted models: points (squared error), goals and assists (Poisson).
Evaluated time-ordered (validate 2024-25, test 2025-26) against "average of last N games" baselines,
then refit on everything and applied to the next gameweek, scaled by FPL's chance-of-playing flag.

Run:  python -m pl_ml.players
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from . import data, match

PLAYER_STATS = ["minutes", "starts", "total_points", "goals_scored", "assists", "expected_goals",
                "expected_assists", "bonus", "bps", "influence", "creativity", "threat",
                "clean_sheets", "saves", "expected_goals_conceded"]
WINDOWS = (3, 8)
TEAM_WINDOW = 6
TARGETS = {"total_points": "squared_error", "goals_scored": "poisson", "assists": "poisson"}
VALID, TEST = "2024-25", "2025-26"
POS_CODE = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}


# --------------------------------------------------------------------------- data assembly

def load_rows() -> tuple[pd.DataFrame, dict]:
    """Historical rows (GitHub + any newer finished GWs from the API) plus next-GW rows to predict."""
    gws = data.load_fpl_gws(refresh_current=True)
    state = data.load_fpl_api_state()
    cur = gws[gws.season == data.CURRENT_FPL]
    names = cur.drop_duplicates("element", keep="last").set_index("element")["name"].to_dict()

    fx = state["fixtures"]
    started = fx.groupby("event")["finished_provisional"].any()
    missing = [gw for gw in range(int(cur.GW.max()) + 1, state["next_gw"]) if started.get(gw, False)]
    if missing:
        print(f"GitHub data ends at GW{int(cur.GW.max())}; fetching GW{missing} from the FPL API")
        gws = pd.concat([gws, data.fpl_api_gw_rows(state, missing, names)], ignore_index=True)

    future = next_gw_rows(state, names)
    return pd.concat([gws, future], ignore_index=True), state


def next_gw_rows(state: dict, names: dict[int, str]) -> pd.DataFrame:
    team_name = state["teams"].set_index("id")["name"]
    fx = state["fixtures"][state["fixtures"].event == state["next_gw"]]
    p = state["players"]
    status_ok = p.status.isin(["a", "d"])
    chance = p.chance_of_playing_next_round.fillna(100).where(status_ok, 0) / 100
    rows = []
    for _, f in fx.iterrows():
        for side, opp, home in (("team_h", "team_a", True), ("team_a", "team_h", False)):
            squad = p[p.team == f[side]]
            rows.append(pd.DataFrame({
                "element": squad.id, "name": squad.id.map(names).fillna(squad.full_name),
                "web_name": squad.web_name, "position": squad.position,
                "team": team_name[f[side]], "was_home": home, "fixture": f.id, "kickoff_time": f.kickoff_time,
                "value": squad.now_cost, "GW": state["next_gw"], "season": data.CURRENT_FPL,
                "availability": chance[squad.index], "is_future": True,
            }))
    return pd.concat(rows, ignore_index=True)


def add_opponents(df: pd.DataFrame) -> pd.DataFrame:
    """Opponent name and the fixture's home/away teams, derived from who else played that fixture."""
    sides = df.groupby(["season", "fixture", "was_home"])["team"].first().unstack()
    sides.columns = ["away_team", "home_team"]  # was_home False, True
    df = df.merge(sides.reset_index(), on=["season", "fixture"], how="left")
    df["opponent"] = np.where(df.was_home, df.away_team, df.home_team)
    return df


def team_form(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling team xG / goals for and against per (season, fixture, team), pre-match."""
    t = (df.groupby(["season", "fixture", "team"])
           .agg(kickoff=("kickoff_time", "first"), was_home=("was_home", "first"),
                xgf=("expected_goals", "sum"), opponent=("opponent", "first"),
                hs=("team_h_score", "first"), as_=("team_a_score", "first"))
           .reset_index())
    t["gf"] = np.where(t.was_home, t.hs, t.as_)
    t["ga"] = np.where(t.was_home, t.as_, t.hs)
    opp = t[["season", "fixture", "team", "xgf"]].rename(columns={"team": "opponent", "xgf": "xga"})
    t = t.merge(opp, on=["season", "fixture", "opponent"], how="left")
    t.loc[t.gf.isna(), ["xgf", "xga"]] = np.nan          # future fixtures: nothing played yet
    t.loc[t.xgf == 0, ["xgf", "xga"]] = np.nan           # seasons without xG
    t = t.sort_values(["team", "kickoff"])
    rolled = (t.groupby("team")[["xgf", "xga", "gf", "ga"]]
               .transform(lambda s: s.shift(1).rolling(TEAM_WINDOW, min_periods=2).mean()))
    return pd.concat([t[["season", "fixture", "team"]], rolled.add_prefix("team_").add_suffix(f"_{TEAM_WINDOW}")], axis=1)


def elo_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-match Elo per fixture from the match model, keyed by football-data season + team names."""
    fut = df[df.get("is_future", False) == True].drop_duplicates("fixture")  # noqa: E712
    extra = pd.DataFrame({
        "Date": fut.kickoff_time.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize(),
        "HomeTeam": fut.home_team.replace(data.FPL_TO_FD), "AwayTeam": fut.away_team.replace(data.FPL_TO_FD)})
    m = match.add_elo(match.build_match_table(extra))
    m["season"] = "20" + m.Season.str[:2] + "-" + m.Season.str[2:]
    return m[["season", "HomeTeam", "AwayTeam", "elo_home", "elo_away"]].drop_duplicates(
        ["season", "HomeTeam", "AwayTeam"], keep="last")


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = add_opponents(df)
    df["is_future"] = df["is_future"].eq(True)
    df = df.sort_values(["name", "kickoff_time"], kind="stable").reset_index(drop=True)

    shifted = df.groupby("name")[PLAYER_STATS].shift(1)
    feats = {}
    for w in WINDOWS:
        rolled = shifted.groupby(df["name"]).rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
        feats.update({f"{c}_{w}": rolled[c] for c in PLAYER_STATS})
    feats["minutes_last"] = shifted["minutes"]
    feats["games_seen"] = df.groupby("name").cumcount()
    df = pd.concat([df, pd.DataFrame(feats, index=df.index)], axis=1)

    tf = team_form(df)
    df = df.merge(tf, on=["season", "fixture", "team"], how="left")
    df = df.merge(tf.rename(columns={"team": "opponent"}).rename(columns=lambda c: c.replace("team_", "opp_")),
                  on=["season", "fixture", "opponent"], how="left")

    elo = elo_lookup(df)
    df["HomeTeam"], df["AwayTeam"] = df.home_team.replace(data.FPL_TO_FD), df.away_team.replace(data.FPL_TO_FD)
    df = df.merge(elo, on=["season", "HomeTeam", "AwayTeam"], how="left")
    df["team_elo"] = np.where(df.was_home, df.elo_home, df.elo_away)
    df["opp_elo"] = np.where(df.was_home, df.elo_away, df.elo_home)
    df["elo_edge"] = df.team_elo - df.opp_elo + np.where(df.was_home, 60, -60)

    df["pos_code"] = df.position.map(POS_CODE)
    df["home"] = df.was_home.astype(int)
    df["price"] = df.value / 10
    feature_cols = (["pos_code", "home", "price", "minutes_last", "games_seen", "team_elo", "opp_elo", "elo_edge"]
                    + list(feats.keys() - {"minutes_last", "games_seen"})
                    + [c for c in df.columns if c.startswith(("team_xg", "team_g", "opp_xg", "opp_g"))])
    return df, sorted(set(feature_cols), key=feature_cols.index)


# --------------------------------------------------------------------------- models & metrics

def make_model(loss: str) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss=loss, learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
                                         min_samples_leaf=100, l2_regularization=1.0,
                                         categorical_features=[0], random_state=0)


def top_k_points(frame: pd.DataFrame, pred: np.ndarray, k: int = 10) -> float:
    """Average actual points of the k players ranked highest each gameweek - 'would my picks have scored?'"""
    f = frame.assign(pred=pred)
    return float(f.sort_values("pred", ascending=False).groupby(["season", "GW"]).head(k).total_points.mean())


def evaluate(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    hist = df[~df.is_future & df.total_points.notna()]
    rows = []
    for season in (VALID, TEST):
        train, split = hist[hist.season < season], hist[hist.season == season]
        for target, loss in TARGETS.items():
            y = split[target]
            preds = {"model": make_model(loss).fit(train[feats], train[target]).predict(split[feats]),
                     f"avg_last_{WINDOWS[0]}": split[f"{target}_{WINDOWS[0]}"].fillna(0).to_numpy(),
                     f"avg_last_{WINDOWS[1]}": split[f"{target}_{WINDOWS[1]}"].fillna(0).to_numpy()}
            if target != "total_points":
                xcol = {"goals_scored": "expected_goals", "assists": "expected_assists"}[target]
                preds[f"xG/xA_last_{WINDOWS[1]}"] = split[f"{xcol}_{WINDOWS[1]}"].fillna(0).to_numpy()
            for name, p in preds.items():
                row = {"season": season, "target": target, "method": name,
                       "mae": mean_absolute_error(y, p), "rmse": mean_squared_error(y, p) ** 0.5,
                       "corr": float(np.corrcoef(y, p)[0, 1])}
                if target == "total_points":
                    row["top10_actual_pts"] = top_k_points(split, p)
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    raw, state = load_rows()
    df, feats = build_features(raw)
    hist = df[~df.is_future & df.total_points.notna()]
    print(f"{len(hist):,} historical player-fixture rows, {len(feats)} features; predicting GW{state['next_gw']}")

    res = evaluate(df, feats)
    match.OUT_REPORTS.mkdir(exist_ok=True)
    res.to_csv(match.OUT_REPORTS / "player_metrics.csv", index=False)
    print("\nTime-ordered evaluation (corr = correlation with actual; top10 = avg real points of top-10 picks/GW):")
    print(res.round(3).to_string(index=False))

    fut = df[df.is_future].copy()
    models = {}
    for target, loss in TARGETS.items():
        models[target] = make_model(loss).fit(hist[feats], hist[target])
        fut[f"pred_{target}"] = models[target].predict(fut[feats]) * fut.availability
    match.OUT_MODELS.mkdir(exist_ok=True)
    joblib.dump({"models": models, "features": feats}, match.OUT_MODELS / "player_models.joblib")

    fut["p_score"] = 1 - np.exp(-fut.pred_goals_scored)  # Poisson: P(at least one goal)
    agg = (fut.groupby(["element", "web_name", "position", "team", "price", "availability"])
              .agg(fixtures=("opponent", lambda s: ", ".join(s)),
                   exp_points=("pred_total_points", "sum"), exp_goals=("pred_goals_scored", "sum"),
                   exp_assists=("pred_assists", "sum"), p_score=("p_score", "max"))
              .reset_index().sort_values("exp_points", ascending=False))
    agg["points_per_m"] = agg.exp_points / agg.price
    match.OUT_PRED.mkdir(exist_ok=True)
    path = match.OUT_PRED / f"fpl_gw{state['next_gw']}_predictions.csv"
    agg.to_csv(path, index=False)

    cols = ["web_name", "team", "fixtures", "price", "availability", "exp_points", "exp_goals", "exp_assists", "p_score"]
    print(f"\nGW{state['next_gw']} top 15 overall:")
    print(agg[cols].head(15).round(2).to_string(index=False))
    for pos in ("GK", "DEF", "MID", "FWD"):
        print(f"\nTop 5 {pos}:")
        print(agg[agg.position == pos][cols].head(5).round(2).to_string(index=False))
    print(f"\nFull list: {path.relative_to(data.ROOT)}")


if __name__ == "__main__":
    main()
