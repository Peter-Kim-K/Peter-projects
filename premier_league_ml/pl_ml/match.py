"""Match outcome prediction: home win / draw / away win.

Features (all computed from matches strictly *before* kickoff):
  * Elo rating of each team (margin-aware, home advantage, regressed between seasons)
  * Rolling 5- and 10-match form: points, goals, shots, shots on target, xG (for and against)
  * Days of rest since each team's previous match

Evaluation is time-ordered: train on <= 2023-24, choose the model on 2024-25, report on 2025-26,
and compare against the bookmakers' closing-ish odds (the benchmark that really matters).
Then the chosen model is refit on everything and used to price upcoming fixtures.

Run:  python -m pl_ml.match                      # evaluate + predict published fixtures
      python -m pl_ml.match --fixture "Arsenal v Chelsea" --fixture "Leeds v Wolves"
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data

CLASSES = ["A", "D", "H"]  # sklearn sorts labels alphabetically; keep the same order everywhere
STATS = ["pts", "gf", "ga", "sf", "sa", "sotf", "sota", "xgf", "xga"]
WINDOWS = (5, 10)
TRAIN_UNTIL, VALID, TEST = "2324", "2425", "2526"

OUT_REPORTS = data.ROOT / "reports"
OUT_PRED = data.ROOT / "predictions"
OUT_MODELS = data.ROOT / "models"


# --------------------------------------------------------------------------- data assembly

def build_match_table(extra_fixtures: pd.DataFrame | None = None) -> pd.DataFrame:
    matches = data.load_matches(refresh_current=True)
    xg = data.team_xg_from_fpl(data.load_fpl_gws(refresh_current=True))
    matches = matches.merge(xg, on=["Date", "HomeTeam", "AwayTeam"], how="left")

    if extra_fixtures is not None and len(extra_fixtures):
        played = set(zip(matches.HomeTeam, matches.AwayTeam, matches.Season))
        fx = extra_fixtures.assign(Season=data.CURRENT_FD)
        fx = fx[[(h, a, s) not in played for h, a, s in zip(fx.HomeTeam, fx.AwayTeam, fx.Season)]]
        matches = pd.concat([matches, fx], ignore_index=True).sort_values("Date", kind="stable")
    return matches.reset_index(drop=True)


def add_elo(m: pd.DataFrame, k: float = 20.0, home_adv: float = 60.0, carry: float = 0.75) -> pd.DataFrame:
    """Pre-match Elo for each side. Unplayed matches get ratings but don't update them."""
    ratings: dict[str, float] = {}
    season = None
    elo_h, elo_a = np.empty(len(m)), np.empty(len(m))
    for i, r in enumerate(m.itertuples(index=False)):
        if r.Season != season:  # regress towards the mean at each new season
            season = r.Season
            ratings = {t: 1500 + carry * (v - 1500) for t, v in ratings.items()}
        # promoted teams start below average
        rh = ratings.setdefault(r.HomeTeam, 1420.0)
        ra = ratings.setdefault(r.AwayTeam, 1420.0)
        elo_h[i], elo_a[i] = rh, ra
        if pd.isna(r.FTR):
            continue
        exp_h = 1 / (1 + 10 ** ((ra - rh - home_adv) / 400))
        score_h = {"H": 1.0, "D": 0.5, "A": 0.0}[r.FTR]
        margin = np.log1p(abs(r.FTHG - r.FTAG)) + 1  # bigger wins move ratings more
        delta = k * margin * (score_h - exp_h)
        ratings[r.HomeTeam] = rh + delta
        ratings[r.AwayTeam] = ra - delta
    return m.assign(elo_home=elo_h, elo_away=elo_a, elo_diff=elo_h + home_adv - elo_a)


def team_long(m: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match, so form can be rolled per team across venues."""
    def side(prefix_us: str, prefix_them: str, home: bool) -> pd.DataFrame:
        u, t = prefix_us, prefix_them
        res = m["FTR"].map({"H": 3, "D": 1, "A": 0} if home else {"A": 3, "D": 1, "H": 0})
        return pd.DataFrame({
            "match_id": m.index, "Date": m.Date, "team": m[f"{u}Team" if u == "Home" else "AwayTeam"],
            "is_home": home, "pts": res,
            "gf": m[f"FT{u[0]}G"], "ga": m[f"FT{t[0]}G"],
            "sf": m[f"{u[0]}S"], "sa": m[f"{t[0]}S"],
            "sotf": m[f"{u[0]}ST"], "sota": m[f"{t[0]}ST"],
            "xgf": m[f"{u[0]}xG"], "xga": m[f"{t[0]}xG"],
        })
    long = pd.concat([side("Home", "Away", True), side("Away", "Home", False)])
    long = long.sort_values(["team", "Date", "match_id"]).reset_index(drop=True)

    g = long.groupby("team", sort=False)
    feats = {}
    for w in WINDOWS:
        # shift(1): only matches before this one; NaNs (unplayed / no xG) are skipped by rolling
        rolled = g[STATS].transform(lambda s: s.shift(1).rolling(w, min_periods=2).mean())
        feats.update({f"{c}_{w}": rolled[c] for c in STATS})
    feats["rest_days"] = g["Date"].diff().dt.days.clip(upper=21)
    return pd.concat([long[["match_id", "is_home"]], pd.DataFrame(feats)], axis=1)


def build_features(m: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    m = add_elo(m)
    long = team_long(m)
    form_cols = [c for c in long.columns if c not in ("match_id", "is_home")]
    home = long[long.is_home].set_index("match_id")[form_cols].add_prefix("h_")
    away = long[~long.is_home].set_index("match_id")[form_cols].add_prefix("a_")
    X = m.join(home).join(away)
    for c in form_cols:
        X[f"d_{c}"] = X[f"h_{c}"] - X[f"a_{c}"]
    feature_cols = ["elo_home", "elo_away", "elo_diff"] + list(home.columns) + list(away.columns) + \
                   [f"d_{c}" for c in form_cols]
    return X, feature_cols


# --------------------------------------------------------------------------- models & metrics

def make_models(feats: list[str]) -> dict:
    """name -> (feature columns, estimator)."""
    diffs = ["elo_diff"] + [c for c in feats if c.startswith("d_")]
    impute = lambda: SimpleImputer(strategy="median", add_indicator=True)  # noqa: E731
    return {
        "elo_logistic": (["elo_diff"], make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        "logistic_diffs": (diffs, make_pipeline(impute(), StandardScaler(), LogisticRegression(C=0.02, max_iter=2000))),
        "logistic_all": (feats, make_pipeline(impute(), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))),
        "gradient_boosting": (feats, HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=250, max_leaf_nodes=8, min_samples_leaf=60,
            l2_regularization=1.0, random_state=0)),
    }


def rps(y_true: pd.Series, proba: np.ndarray) -> float:
    """Ranked probability score (lower is better) - respects the ordering A < D < H."""
    onehot = pd.get_dummies(pd.Categorical(y_true, categories=CLASSES)).to_numpy(float)
    cum_p, cum_y = np.cumsum(proba, axis=1)[:, :-1], np.cumsum(onehot, axis=1)[:, :-1]
    return float(np.mean(np.sum((cum_p - cum_y) ** 2, axis=1) / 2))


def score(name: str, y: pd.Series, proba: np.ndarray) -> dict:
    return {"model": name, "n": len(y), "log_loss": log_loss(y, proba, labels=CLASSES),
            "rps": rps(y, proba), "accuracy": accuracy_score(y, np.array(CLASSES)[proba.argmax(1)])}


def bookmaker_proba(df: pd.DataFrame) -> np.ndarray | None:
    for h, d, a in (("PSCH", "PSCD", "PSCA"), ("AvgH", "AvgD", "AvgA"), ("B365H", "B365D", "B365A")):
        if {h, d, a} <= set(df.columns) and df[[h, d, a]].notna().all().all():
            inv = 1 / df[[a, d, h]].to_numpy(float)  # A, D, H order
            return inv / inv.sum(1, keepdims=True)    # strip the bookmaker margin
    return None


def evaluate(X: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, str]:
    """Validate on VALID (trained on <= TRAIN_UNTIL), then test on TEST (trained on everything before it)."""
    played = X[X.FTR.notna()]
    rows = []
    for split_name, season in (("valid " + VALID, VALID), ("test " + TEST, TEST)):
        train, split = played[played.Season < season], played[played.Season == season]
        for name, (cols, model) in make_models(feats).items():
            model.fit(train[cols], train.FTR)
            rows.append({"split": split_name, **score(name, split.FTR, model.predict_proba(split[cols]))})
        bp = bookmaker_proba(split)
        if bp is not None:
            rows.append({"split": split_name, **score("bookmaker_odds", split.FTR, bp)})
        base = train.FTR.value_counts(normalize=True).reindex(CLASSES).to_numpy()
        rows.append({"split": split_name, **score("base_rates", split.FTR, np.tile(base, (len(split), 1)))})
    res = pd.DataFrame(rows)
    valid = res[res.split.str.startswith("valid") & ~res.model.isin(["bookmaker_odds", "base_rates"])]
    return res, valid.sort_values("log_loss").iloc[0]["model"]


# --------------------------------------------------------------------------- CLI

def parse_fixtures(args_fixtures: list[str]) -> pd.DataFrame | None:
    if args_fixtures:
        rows = [dict(zip(("HomeTeam", "AwayTeam"), [t.strip() for t in f.split(" v ")])) for f in args_fixtures]
        return pd.DataFrame(rows).assign(Date=pd.Timestamp.today().normalize())
    try:
        fx = data.load_fd_fixtures()
        return fx[fx.Date >= pd.Timestamp.today().normalize() - pd.Timedelta(days=3)]
    except Exception as e:  # network down / file format change - still evaluate
        print(f"Could not load fixtures ({e}); pass --fixture 'Home v Away' instead.")
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixture", action="append", default=[], help='e.g. "Arsenal v Chelsea" (football-data names)')
    args = ap.parse_args()

    m = build_match_table(parse_fixtures(args.fixture))
    X, feats = build_features(m)
    xg_cov = X[X.Season >= "2223"].HxG.notna().mean()
    print(f"{X.FTR.notna().sum()} played matches, {X.FTR.isna().sum()} to predict; "
          f"xG matched for {xg_cov:.0%} of matches since 2022-23")

    res, best = evaluate(X, feats)
    OUT_REPORTS.mkdir(exist_ok=True)
    res.to_csv(OUT_REPORTS / "match_metrics.csv", index=False)
    print("\nTime-ordered evaluation (lower log_loss / rps is better):")
    print(res.round(4).to_string(index=False))
    print(f"\nBest on validation: {best}")

    cols, model = make_models(feats)[best]
    played = X[X.FTR.notna()]
    model.fit(played[cols], played.FTR)
    OUT_MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": cols}, OUT_MODELS / "match_model.joblib")

    upcoming = X[X.FTR.isna()]
    if len(upcoming):
        p = model.predict_proba(upcoming[cols])
        out = upcoming[["Date", "HomeTeam", "AwayTeam"]].assign(
            p_home=p[:, 2], p_draw=p[:, 1], p_away=p[:, 0],
            fair_odds_home=1 / p[:, 2], fair_odds_draw=1 / p[:, 1], fair_odds_away=1 / p[:, 0])
        out["pick"] = np.array(["Away", "Draw", "Home"])[p.argmax(1)]
        OUT_PRED.mkdir(exist_ok=True)
        out.to_csv(OUT_PRED / "upcoming_matches.csv", index=False)
        print("\nUpcoming fixtures:")
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
