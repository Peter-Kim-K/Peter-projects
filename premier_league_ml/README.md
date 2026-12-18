# Premier League Machine Learning

Two prediction systems built on free public data, written as step-by-step Jupyter notebooks:

| Notebook | Predicts |
|---|---|
| **`1 - Match prediction.ipynb`** | Home win / draw / away win probabilities for upcoming Premier League matches |
| **`2 - FPL player prediction.ipynb`** | Fantasy Premier League points, goals and assists for every player in the next gameweek |

Both notebooks download fresh data each time they run, so you can re-run them every week.

---

## How to run it each week

1. Open Jupyter from this folder (Anaconda Navigator → Jupyter Lab, or `jupyter lab` in the Anaconda Prompt).
2. Open a notebook and use **Kernel → Restart Kernel and Run All Cells**.
3. The predictions appear at the bottom of each notebook and are saved in `predictions/`:
   - `predictions/next_fixtures.csv`: match probabilities next to the bookmaker's odds
   - `predictions/fpl_gw<N>.csv`: every player's expected points for gameweek N

Run the FPL notebook before the FPL deadline (usually Friday evening or Saturday morning).

You need an internet connection. Everything else (pandas, scikit-learn, requests) comes with Anaconda.

---

## Part 1: Match prediction

### What the notebook does

| Step | What happens |
|---|---|
| 1. Load | Your 10 saved seasons + the current 2026-27 season + upcoming fixtures, all from football-data.co.uk |
| 2. Dates | Text dates become real dates, sorted oldest first. Duplicate fixtures (already played) are removed |
| 3. Team form | One row per team per match. Rolling averages of goals, points, shots and shots on target over the last `window` games, using `shift(1)` so only **earlier** games count |
| 4. Elo ratings | A loop through every match in date order. Each team's rating rises when it beats expectations and falls when it doesn't. Ratings are recorded **before** each match |
| 5. Model table | Form and Elo joined onto each match. Played matches are separated from upcoming fixtures |
| 6. Split | Train on 2016-17 to 2024-25, test on 2025-26. Baseline and bookmaker scores calculated |
| 7. Compare | Five feature sets tested; the one with the lowest log loss is chosen |
| 8. Inspect | The chosen model's probabilities for real matches |
| 9. Predict | The chosen model is retrained on **all** played matches and predicts the upcoming fixtures |

### Results on the 2025-26 test season (380 matches)

Log loss: lower is better. It rewards giving high probability to what actually happened.

| Model | Log loss |
|---|---|
| Bookmakers (Bet365, margin removed) | 1.0185 |
| **Elo + all form (chosen)** | **1.0236** |
| Elo + goals + points | 1.0253 |
| Elo only | 1.0274 |
| Form: goals + points + shots | 1.0382 |
| Form: goals + points (your first model) | 1.0504 |
| Baseline (no model) | 1.0858 |

Accuracy of the chosen model: **49.2%**, against 42.6% for "always guess home win".
### Example output (run on 18 Dec 2026)


## Part 2: FPL player prediction

### What the notebook does

| Step | What happens |
|---|---|
| 1. Load | Player stats for every gameweek since 2022-23 (when FPL started publishing xG) from the vaastav GitHub dataset, plus prices, injuries and fixtures from the official FPL website |
| 1b. Fill the gap | The GitHub dataset can lag behind. Missing finished gameweeks are fetched from the FPL website (GW11–15 on the last run) |
| 2. Next gameweek | One row for every player in every next-gameweek fixture, with an `availability` from FPL's injury flags (75% chance of playing → 0.75) |
| 3. Opponents | Each player's opponent, worked out from the fixture |
| 4. Player form | Rolling averages over the last `window` games: minutes, points, goals, assists, xG, xA, bonus points (BPS), ICT index, clean sheets |
| 5. Team strength | Recent goals scored and conceded for the player's team **and** the opponent |
| 6. Features | Position, home/away, price, plus all of the above |
| 7. Split | Train on 2022-23 to 2024-25, test on 2025-26 |
| 8. Points model | A gradient boosting model (hundreds of small decision trees) |
| 9. Goals and assists | The same recipe with a Poisson setting, which suits counts |
| 10. Predict | Retrained on all history, predictions × availability, summed for double gameweeks |

### Results on the 2025-26 test season

| | Model | Baseline (recent average) |
|---|---|---|
| Points: average error (MAE, lower is better) | **1.009** | 1.049 |
| Points: real points of the top-10 picks each gameweek | **4.38** | 3.87 |
| Goals: correlation with what happened | **0.316** | 0.229 (goals), 0.282 (xG) |
| Assists: correlation with what happened | **0.220** | 0.147 (assists), 0.197 (xA) |

The top-10 picks line is the one that matters for FPL: the model's picks scored about **half a point more per player, per gameweek** than simply choosing in-form players.

### What it saves

`predictions/fpl_gw<N>.csv`, one row per player:

| Column | Meaning |
|---|---|
| `ExpPoints` | Expected FPL points this gameweek (already reduced for injury doubts) |
| `ExpGoals`, `ExpAssists` | Expected goals and assists |
| `ChanceToScore` | Probability of scoring at least one goal |
| `PointsPerMillion` | `ExpPoints` ÷ price, for finding value |
| `availability` | FPL's chance of playing (1 = fit, 0 = injured or suspended) |

---

## Honest limitations

- **The match feature set was chosen using the test season**, so its 1.0236 score is slightly optimistic.
- **Neither model knows about team news**: injuries, suspensions, rotation or new managers, apart from FPL's injury flags in Part 2.
- **The Elo settings** (`k = 20`, `home_advantage = 60`) are sensible defaults, not tuned values.
- **Promoted teams** start at an Elo of 1450 and use their last Premier League games for form, which may be years old.
- **In double gameweeks** fetched from the FPL website, a player's two matches arrive combined, so they're stored as one row.

## Ideas for next steps

- Use **expected goals (xG)** in the match model. Team xG can be built by adding up player xG from the FPL data (seasons from 2022-23).
- **Tune the Elo settings**: try different `k` and `home_advantage` values and keep the best on 2024-25.
- **Predict scorelines** with a Poisson goals model, which also gives over/under 2.5 goals and both-teams-to-score.
- In FPL, **model minutes separately**: the chance a player starts × the points he scores when he starts.
- **Look 3–5 gameweeks ahead** to plan transfers, not just the next gameweek.

---

## The script version (optional)

`pl_ml/` also contains a script version of both systems, written before the notebooks. It doesn't need Jupyter:

```bash
python -m pl_ml.match
python -m pl_ml.players
```

It's useful as an answer key to compare against. The notebooks are the main version; the only part of `pl_ml` they depend on is `pl_ml/data.py`.
