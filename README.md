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
| LightGBM, 32 features, trained on the Bundesliga (final until 7 Dec) | 0.730 (0.708–0.754) | 0.071 | 6.4% (2.4×) |
| **XGBoost final, 32 features, trained on the five top leagues** | **0.738 (0.717–0.761)** | **0.072** | **8.3% (3.1×)** |

All models are tested on Bundesliga weeks only. Paired bootstrap on the test season: final vs baseline +0.077 AUC
(95% CI +0.057 to +0.100), vs mid-term +0.045 (+0.027 to +0.062), vs LightGBM on the Bundesliga alone +0.008
(−0.002 to +0.018; better in 94% of resamples). Traffic light on the test season (thresholds fixed on training data):
red = 7.2% injured, yellow 3.8%, green 1.2%; the red group (14% of player-weeks) holds 36% of the injuries.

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
python3 build_player_weeks.py    # 1) player-week table, Bundesliga  -> daten/player_weeks.csv  (~2 min)
INJURYIQ_LEAGUES=L1,GB1,ES1,IT1,FR1 python3 build_player_weeks.py   # 1b) five top leagues -> daten/player_weeks_top5.csv (~8 min)
python3 compare_models.py        # 2a) model and training-data comparison on the validation seasons (~30 min)
python3 train_evaluate.py        # 2b) train/validation/test  -> ergebnisse/ (metrics, figures) (~12 min)
INJURYIQ_RETRAIN=1 python3 prepare_dashboard.py   # 3) final model + scores -> app_data/ (~40 min; the daily
                                 #    update runs it without INJURYIQ_RETRAIN: frozen model, this season only)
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
| `build_player_weeks.py` | One row per player and Monday (2014/15 up to this Monday; the running season from API-Football via `api_bridge.py`). Label: a muscle injury starts in the next 14 days. All features use only information from before that Monday. Players who are currently injured are removed. |
| `compare_models.py` | LightGBM, CatBoost, XGBoost, logistic regression and averages, trained on the Bundesliga or on five top leagues; validation seasons only |
| `train_evaluate.py` | Compares 6 models on validation seasons and on the test season, bootstrap intervals, calibration, traffic light, SHAP, figures |
| `prepare_dashboard.py` | Scores every Bundesliga season from 2018/19 with a model trained on earlier seasons of the five top leagues only; builds the reliability table; saves the frozen live model (the daily update only re-scores the running season) |
| `update_live.py` | Fixtures and results of the running season (OpenLigaDB) |
| `update_injuries.py`, `api_football.py` | API-Football: who is out for the next match, minutes per player and match, squads, coaches, injury periods, match statistics 2017–2025 (`app_data/api/`) |
| `api_bridge.py` | Matches API-Football clubs and players to the Transfermarkt data and appends the running season (minutes, fixtures, coach changes, injuries after Sep 2026) |
| `test_new_features.py` | Adoption-rule test for new candidate features (validation seasons only) |
| `app.py` | Streamlit app for the **coming matchday**: pick a club; fixtures, results, international windows, this week's minutes and who is out come in automatically every morning; the squad is scored (traffic light, risk, track record); per player: drivers (SHAP), recommended action, what-if for planned minutes; weekly report; model card with results and limits. The past seasons are only used to train and test the model. |

**Features (32).** Match load (minutes 7/28 days, load spike 7d vs 28d, EWMA load trend, games in 7/14 days,
short-rest games, minutes this and last season, full-90 streak, European games), injury history (muscle injuries in
the last year and career, days since return, severity of the last muscle injury, days missed), schedule and club
(club fixtures in the last and the next 14 days, away games, days since a coach change, injured teammates), player (age, height, position, foot, market value) and time
(month, season phase).

## Train, validation, test

- **Training:** all seasons before the season being scored; for the final model the same seasons of all five top
  leagues (Bundesliga, Premier League, La Liga, Serie A, Ligue 1: 890,000 player-weeks instead of 155,000, about
  19,000 muscle injuries instead of 3,700). Validation and test always on Bundesliga weeks only.
- **Validation:** 2020/21 to 2024/25, rolling: each season is scored by a model trained only on earlier seasons.
  All choices were made here: which features to add (by feature group), the LightGBM settings
  (24 combinations; chosen: 7 leaves, at least 400 player-weeks per leaf, 600 trees, learning rate 0.015), and in the
  second round the model and training data (XGBoost: depth 3, 700 trees, learning rate 0.02, see `features.py`).
- **Test:** 2025/26. Used once, after all choices were frozen.

Why a time split? A club always predicts the future from the past. A random split would let the model learn from
weeks that lie after the week it predicts. A player-grouped check (no player in training and test at the same time)
was part of the mid-term analysis (LightGBM AUC 0.66 for completely new players).

**How we chose the model.** First round: on the validation seasons, LightGBM and logistic regression with the same
features were close (AUC 0.683 vs 0.686; PR-AUC 0.059 vs 0.056); we kept LightGBM for the higher PR-AUC, non-linear
effects such as the risk window right after a return, and exact SHAP explanations. The small neural network was
weaker (validation AUC 0.657). Second round (`compare_models.py`, pooled over the validation seasons, Bundesliga
weeks only):

| Training data | Model | AUC | PR-AUC | Seasons better than LightGBM-Bundesliga |
|---|---|---|---|---|
| Bundesliga | LightGBM (previous final) | 0.682 | 0.054 | – |
| Bundesliga | CatBoost / XGBoost / logistic regression | 0.680 / 0.683 / 0.686 | 0.053 / 0.053 / 0.053 | 1 / 3 / 2 of 5 |
| Bundesliga | average of LightGBM + logistic regression | 0.688 | 0.055 | 5 of 5 |
| Five top leagues | LightGBM / CatBoost | 0.687 / 0.686 | 0.058 / 0.058 | 3 / 3 of 5 |
| **Five top leagues** | **XGBoost** | **0.688** | **0.058** | **4 of 5** |
| Five top leagues | average of LightGBM + CatBoost + logistic regression | 0.689 | 0.057 | 4 of 5 |

XGBoost on the five leagues passes the same rule as every data source (both AUC and PR-AUC up, AUC up in at least
4 of 5 seasons) with the highest PR-AUC among the models that pass, and it is one tree model, so SHAP explanations
and the what-if stay exact; the averages are about as good but harder to explain. The bigger step is the data:
five times more injuries to learn from. Main lesson, still: **the gain came from more and better information, not
from a fancier algorithm** (all tree models are within 0.002 AUC of each other on the same data).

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
| 32 + API-Football match statistics, 28 days: duels / dribbles / fouls drawn / tackles / rating (each alone or all physical actions together) | 0.678–0.680 | 0.053–0.055 |

The last row was tested on a re-built table that includes the running season (validation pooled AUC of the 32 features
0.679 / PR-AUC 0.054 on that table). None of the statistics passed: fouls drawn and tackles improved AUC in 4 of 5 seasons but
lowered PR-AUC, the rating raised both a little but only in 3 of 5 seasons. Physical actions in matches add nothing
beyond minutes, schedule and injury history; tracking data (sprints, high-speed running) would be the next thing to try.

Rule: a source is kept only if it raises both AUC and PR-AUC on the validation seasons and AUC in at least 4 of the 5
seasons. Only the coming fixtures and the injured teammates passed. The others are still computed in
`build_player_weeks.py` but not used. Per-match national-team appearances (friendlies, qualifiers) are not in any public
dataset we could use; only tournaments are, and they affect too few player-weeks. The international-break calendar
is known (weeks after a FIFA window have more injuries: 3.0% vs 2.3%), but it adds nothing once the fixtures of the
next 14 days are in the model. European cup games were in the model from the start: match load counts minutes in all
competitions, and the club's fixtures in the last and next 14 days include Champions League, Europa League,
Conference League and DFB-Pokal.

**Transparency note.** The test season was evaluated after each round of new data: 30 features AUC 0.712,
31 features 0.732, 32 features 0.730, and after the second model round XGBoost on five leagues 0.738. Every decision
was taken on the validation seasons; the test numbers were not used to choose. Differences of ±0.01 are within the
uncertainty.

## Comparing the two injury sources (why Transfermarkt stays the source of the labels)

We wanted one source for everything and built an "API-first" version (`INJURYIQ_SOURCE=api python3
build_player_weeks.py`: API-Football ids, minutes and injury periods, Transfermarkt only for birth date, position,
foot, height, market value and coaches). Before training it we compared both sources for the same 495 players:

| Season | Muscle injuries in Transfermarkt | in API-Football ("sidelined") | Transfermarkt injuries also in the API (±7 days) |
|---|---|---|---|
| 2019/20 | 68 | 42 | 22 |
| 2021/22 | 142 | 64 | 46 |
| 2023/24 | 190 | 196 | 110 |
| 2025/26 | 270 | 49 | 26 |

Minutes agree (93% of the API's Bundesliga appearances have the same minutes ±3 in Transfermarkt; every Transfermarkt
appearance 2018–2025 is in the API), but the API lists far fewer injuries, and different ones. Labels from the API
would teach the model that most injured weeks were healthy. So the labels stay Transfermarkt's (up to 29 Sep 2026);
the API supplies minutes, fixtures, squads and the current absentees. Weeks after the end of the Transfermarkt
injury data are scored but not used for training. The injury history of the running season (Oct–Dec 2026) comes
from the API and is therefore probably incomplete.

## Current matchday (running season) and automatic updates

- **Fixtures and results of the running season** come from OpenLigaDB (free, open community API):
  `python3 update_live.py` writes `app_data/live_fixtures.csv` with all games of the Bundesliga clubs in the
  Bundesliga, DFB-Pokal, Champions League, Europa League and Conference League, and `app_data/live_national.csv` with
  national-team games (Nations League, Germany internationals). As of 7 Dec 2026: 2026/27, 12 matchdays played.
  The app shows the coming matchday, the club's last results and next fixtures in all competitions and the last and
  next international window; the club's games in the last and next 14 days are filled in automatically and cannot be
  changed. Summer transfers (up to 1 Jul 2026) move players to their current club.
- **Player minutes and injuries of the running season** come from API-Football (api-sports.io, Pro plan), because
  the public Transfermarkt datasets stop at 28 Jun 2026 (matches) and 29 Sep 2026 (injuries) and Transfermarkt itself
  forbids automated and AI access (robots.txt, licence). `api_football.py` fetches, every morning, the minutes of every
  player in every match of the Bundesliga clubs (Bundesliga, DFB-Pokal, Champions League, Europa League, Conference
  League), the current squads, the coaches, and injury periods with start and end ("sidelined"); finished matches
  are cached, so a daily run needs at most about 1,500 requests (the plan allows 7,500). `api_bridge.py` matches clubs by
  their common match dates and players by club, date, surname and minutes (1,647 API players matched to
  Transfermarkt; current players without a match, mostly at the promoted clubs Elversberg and Paderborn, whose
  2. Bundesliga past is not in the data, get an id of their own and no injury history before this season). The
  running season is then built with exactly the same feature code as the past seasons, up to this Monday: in the app
  every number of this week is real; the staff only change a number to test a what-if. Weeks of 2026/27 up to the
  end of the Transfermarkt injury data (Sep 2026) are added to the training data of the live model.
- **Who is injured or suspended right now, for all 18 clubs:** `update_injuries.py` asks the API-Football
  `/injuries` endpoint (api-sports.io) every morning which players each club will miss in its next Bundesliga match
  ("Missing Fixture" = out, "Questionable" = doubtful, with the reason, e.g. hamstring injury or yellow cards) and
  writes `app_data/unavailable_api.csv`. These reports appear a few days before a match; until then the list shows
  who missed the club's last match. The key is stored as the GitHub repository secret `API_FOOTBALL_KEY` (the free
  plan only covers seasons 2022–2024, so the running season needs a paid plan); if the API fails, the last list is kept. Players who are out get no risk score and count as injured
  teammates for the others; doubtful players are scored and marked.
- **Automatic updates for every matchday:** the GitHub Action `.github/workflows/weekly_update.yml` runs every
  morning: `update_live.py` → `update_injuries.py` → `update_data.py` → `build_player_weeks.py` → `prepare_dashboard.py`, then commits
  `app_data/`. Streamlit Cloud redeploys the app. Weeks whose 14-day outcome is not yet known are marked
  (`label_known = 0`) and excluded from training. If a source fails, the update keeps the last data and still runs.
- **Limits of the live data:** two sources joined by name and date (a few players may be matched wrongly or not at
  all); coach changes in the running season come from API-Football's coach list, which is incomplete; injury
  periods after Sep 2026 come from API-Football, which records fewer injuries (see the comparison above): they feed
  the injury history of the current week, not the labels; market values stay at their last public value (Jun 2026).
