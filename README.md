# InjuryIQ – muscle-injury risk for Bundesliga players

InjuryIQ estimates, every Monday, how likely each Bundesliga player is to suffer a **muscle injury in the next
14 days**, explains why (SHAP), and suggests an action for the coaching and medical staff (e.g. rotate, cap minutes).
Course project, *Introduction to Machine Learning and Deep Learning*, University of St. Gallen, HS 2026.
Team: Moritz Berlemann, Linus Bucher.

- **Live demo:** `<add Streamlit link here>`
- **Website:** `<add website link here>`

## Results in one table

Unseen test season 2025/26: 13,045 player-weeks, 350 muscle injuries (base rate 2.7%). 95% bootstrap intervals.

| Model | AUC (95% interval) | PR-AUC | Injury rate in top 10% flagged |
|---|---|---|---|
| Baseline: logistic regression, 3 features | 0.662 (0.634–0.688) | 0.069 | 6.1% (2.3× average) |
| Logistic regression, 32 features | 0.704 (0.679–0.730) | 0.066 | 6.8% (2.5×) |
| Neural network (MLP), 32 features | 0.703 (0.676–0.729) | 0.054 | 6.7% (2.5×) |
| LightGBM mid-term, 14 features | 0.694 (0.672–0.717) | 0.058 | 6.1% (2.3×) |
| **LightGBM final, 32 features** | **0.730 (0.708–0.754)** | **0.071** | 6.4% (2.4×) |

Paired bootstrap on the test season: final vs baseline +0.069 AUC (95% CI +0.047 to +0.093), final vs mid-term
+0.036 (+0.019 to +0.053). Traffic light on the test season (thresholds fixed on training data): red = 6.9% injured,
yellow 5.0%, green 1.5%.

## How to run

Python 3.13. Create a fresh environment so that the saved model files load with the same library versions:

```bash
python3 -m venv .venv && source .venv/bin/activate      # or: conda create -n injuryiq python=3.13
pip install -r requirements.txt
```

**Only the demo (no raw data needed):** `app_data/` is included.

```bash
python3 -m streamlit run app.py                          # opens http://localhost:8501
```

**Full pipeline (raw data needed, see below):**

```bash
python3 update_live.py           # 0a) fixtures of the running season -> app_data/live_fixtures.csv
python3 update_data.py           # 0b) newest public data     -> daten/ (optional refresh)
API_FOOTBALL_KEY=... python3 update_injuries.py   # 0c) current injuries of all clubs (optional, free key)
python3 build_player_weeks.py    # 1) player-week table      -> daten/player_weeks.csv      (~1 min)
python3 train_evaluate.py        # 2) train/validation/test  -> ergebnisse/ (metrics, figures) (~3 min)
python3 prepare_dashboard.py     # 3) final model + scores   -> app_data/                   (~3 min)
python3 -m streamlit run app.py  # 4) dashboard
```

Optional: `export ANTHROPIC_API_KEY=...` lets an LLM phrase the weekly report from the model's facts; without a key,
a template is used. Every request in the app is appended to `logs/requests.csv`.

### Raw data (not in the repository, too large)

`python3 update_data.py` downloads everything. Or put the files into `daten/` yourself (`.csv` or `.csv.gz`):

```
daten/transfermarkt_dcaribou/  appearances, games, club_games, game_events, transfers,
                               players, player_valuations, clubs
daten/verletzungen/            player_injuries_20260929.csv
```

- `transfermarkt_dcaribou/`: the public Transfermarkt dataset by David Cariboo ("player-scores", Kaggle / GitHub
  `dcaribou/transfermarkt-datasets`).
- `verletzungen/player_injuries*.csv`: Transfermarkt injury histories from `salimt/football-datasets` on GitHub
  (snapshot of 29 Sep 2026; the newest file in the folder is used).

We do not scrape anything ourselves; both sources are published datasets.

## Put it online (Streamlit Community Cloud, free)

1. Create a GitHub repository and upload this folder (without `daten/`; `.gitignore` already excludes it).
2. On share.streamlit.io: "Create app" → pick the repository, branch `main`, file `app.py`; under
   "Advanced settings" choose Python 3.13. Optional secret: `ANTHROPIC_API_KEY`.
3. Copy the app's address into `website/index.html` (`DEMO_URL`) and into the README.

## What the code does

| File | Role |
|---|---|
| `features.py` | Feature lists, model settings, validation and test seasons: one place for every choice |
| `build_player_weeks.py` | One row per player and Monday (2014/15–2025/26). Label: a muscle injury starts in the next 14 days. All features use only information from before that Monday. Players who are currently injured are removed. |
| `train_evaluate.py` | Compares 5 models on validation seasons and on the test season, bootstrap intervals, calibration, traffic light, SHAP, figures |
| `prepare_dashboard.py` | Scores every season 2018/19–2025/26 with a model trained on earlier seasons only; builds the reliability table |
| `app.py` | Streamlit app for the **coming matchday**: pick a club; fixtures, results and international windows of the running season come in automatically; the staff enter this week's minutes and availability; the squad is scored (traffic light, risk, track record); per player: drivers (SHAP), recommended action, what-if for planned minutes; weekly report; model card with results and limits. The past seasons are only used to train and test the model. |

**Features (32).** Match load (minutes 7/28 days, load spike 7d vs 28d, EWMA load trend, games in 7/14 days,
short-rest games, minutes this and last season, full-90 streak, European games), injury history (muscle injuries in
the last year and career, days since return, severity of the last muscle injury, days missed), schedule and club
(club fixtures in the last and the next 14 days, away games, days since a coach change, injured teammates), player (age, height, position, foot, market value) and time
(month, season phase).

## Train, validation, test

- **Training:** all seasons before the season being scored.
- **Validation:** 2020/21 to 2024/25, rolling: each season is scored by a model trained only on earlier seasons.
  All choices were made here: which features to add (by feature group), and the LightGBM settings
  (24 combinations; chosen: 7 leaves, at least 400 player-weeks per leaf, 600 trees, learning rate 0.015).
- **Test:** 2025/26. Used once, after all choices were frozen.

Why a time split? A club always predicts the future from the past. A random split would let the model learn from
weeks that lie after the week it predicts. A player-grouped check (no player in training and test at the same time)
was part of the mid-term analysis (LightGBM AUC 0.66 for completely new players).

**How we chose the model.** On the validation seasons, LightGBM final and logistic regression with the same 31
features are close (AUC 0.683 vs 0.686; PR-AUC 0.059 vs 0.056). We kept LightGBM because it
has the higher PR-AUC (precision on the rare injury weeks), captures non-linear effects such as
the risk window right after a return, and gives fast exact SHAP explanations. The small neural network was weaker
(validation AUC 0.657). Main lesson: **the gain came from better information, not from a fancier algorithm.**

**Which extra data we tested (validation seasons, mean AUC / PR-AUC; the first three rows with the untuned mid-term settings, the rest with the final settings):**

| Feature set | AUC | PR-AUC |
|---|---|---|
| Mid-term features (14) | 0.637 | 0.041 |
| + injury history | 0.654 | 0.046 |
| + load pattern | 0.647 | 0.047 |
| + club context, market value (= 30 features) | 0.668 | 0.053 |
| + club fixtures in the next 14 days (31) | 0.679 | 0.057 |
| + injured teammates (= final, 32) | 0.683 | 0.059 |
| 31 + match events (substituted off for injury, early or rest substitutions, yellow cards) | 0.680 | 0.058 |
| 31 + days since a transfer | 0.680 | 0.057 |
| 31 + team form (points per game, league position) | 0.680 | 0.056 |
| 31 + minutes at national-team tournaments (World Cup, Africa Cup) | 0.679 | 0.057 |
| 32 + week after an international break (FIFA window) | 0.683 | 0.058 |

Rule: a source is kept only if it raises both AUC and PR-AUC on the validation seasons and AUC in at least 4 of the 5
seasons. Only the coming fixtures and the injured teammates passed. The others are still computed in
`build_player_weeks.py` but not used. Per-match national-team appearances (friendlies, qualifiers) are not in any public
dataset we could use; only tournaments are, and they affect too few player-weeks. The international-break calendar
is known (weeks after a FIFA window have more injuries: 3.0% vs 2.3%), but it adds nothing once the fixtures of the
next 14 days are in the model. European cup games were in the model from the start: match load counts minutes in all
competitions, and the club's fixtures in the last and next 14 days include Champions League, Europa League,
Conference League and DFB-Pokal.

**Transparency note.** The test season was evaluated after each round of new data: 30 features AUC 0.712,
31 features 0.732, 32 features 0.730. Every decision was taken on the validation seasons; the test numbers were not
used to choose. Differences of ±0.01 are within the uncertainty.

## Current matchday (running season) and automatic updates

- **Fixtures and results of the running season** come from OpenLigaDB (free, open community API):
  `python3 update_live.py` writes `app_data/live_fixtures.csv` with all games of the Bundesliga clubs in the
  Bundesliga, DFB-Pokal, Champions League, Europa League and Conference League, and `app_data/live_national.csv` with
  national-team games (Nations League, Germany internationals). As of 7 Dec 2026: 2026/27, 12 matchdays played.
  The app shows the coming matchday, the club's last results and next fixtures in all competitions and the last and
  next international window; the club's games in the last and next 14 days are filled in automatically and cannot be
  changed. Summer transfers (up to 1 Jul 2026) move players to their current club.
- **Player minutes and injuries of the running season** are not in any open dataset: the public Transfermarkt
  datasets stop at 28 Jun 2026 (matches) and 29 Sep 2026 (injuries), and Transfermarkt itself forbids automated and
  AI access (robots.txt, licence). In the app the staff therefore enter this week's minutes and who is unavailable
  (or paste them from Excel; the fields start from each player's average of last season); the model, trained on all
  completed seasons, scores the squad at once.
- **Who is injured or suspended right now, for all 18 clubs:** `update_injuries.py` asks the API-Football
  `/injuries` endpoint (api-sports.io) every morning which players each club will miss in its next Bundesliga match
  ("Missing Fixture" = out, "Questionable" = doubtful, with the reason, e.g. hamstring injury or yellow cards) and
  writes `app_data/unavailable_api.csv`. It needs a free API key (100 requests per day; the script uses 10) stored
  as the GitHub repository secret `API_FOOTBALL_KEY`; if the API fails, the last list is kept. Players who are out get no risk score and count as injured
  teammates for the others; doubtful players are scored and marked.
  That is also how a club would use the product: it has these numbers from its own match sheets every week.
- **Automatic updates for every matchday:** the GitHub Action `.github/workflows/weekly_update.yml` runs every
  morning: `update_live.py` → `update_injuries.py` → `update_data.py` → `build_player_weeks.py` → `prepare_dashboard.py`, then commits
  `app_data/`. Streamlit Cloud redeploys the app. As soon as the public datasets contain 2026/27, the pipeline detects
  the running season by itself, builds weeks up to the newest match, and marks weeks whose 14-day outcome is not yet
  known (`label_known = 0`; excluded from training).
