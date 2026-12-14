# InjuryIQ: muscle-injury risk for Bundesliga players

Every Monday, InjuryIQ estimates for each Bundesliga player how likely a **muscle injury in the next 14 days** is,
shows why, and suggests what the staff could do about it (rotate, cap minutes, talk to the medical team).

Course project for *Introduction to Machine Learning and Deep Learning*, University of St. Gallen, HS 2026.
Moritz Berlemann and Linus Bucher.

- Live demo: https://injury-iq.streamlit.app
- Website: https://pythonwizardo.github.io/Injury-IQ/

## Results

Test season 2025/26, never used for any decision: 13,045 Bundesliga player-weeks, 350 muscle injuries (2.7%).
Intervals are 95% bootstrap intervals.

| Model | AUC (95% interval) | PR-AUC | Injured among the top 10% |
|---|---|---|---|
| Baseline: logistic regression, 3 features | 0.662 (0.634–0.688) | 0.069 | 6.1% (2.3× average) |
| Logistic regression, 32 features | 0.704 (0.679–0.730) | 0.066 | 6.8% (2.5×) |
| Small neural network (MLP), 32 features | 0.703 (0.676–0.729) | 0.054 | 6.7% (2.5×) |
| LightGBM, mid-term version, 14 features | 0.694 (0.672–0.717) | 0.058 | 6.1% (2.3×) |
| LightGBM, 32 features, Bundesliga only | 0.730 (0.708–0.754) | 0.071 | 6.4% (2.4×) |
| **XGBoost, 32 features, five top leagues (final)** | **0.738 (0.717–0.761)** | **0.072** | **8.3% (3.1×)** |

Compared on the same resamples, the final model is 0.077 AUC above the baseline (95% CI +0.057 to +0.100) and 0.045
above our mid-term model (+0.027 to +0.062). Against LightGBM on the Bundesliga alone the gain is +0.008 (−0.002 to
+0.018), so small and not certain. For the staff the traffic light matters most: red players were injured in 7.2% of
cases, yellow 3.8%, green 1.2%. The red group is 14% of all player-weeks and contains 36% of the injuries.

At the mid-term our model only tied the best simple rule, "at least two muscle injuries in the last 365 days".
Flagging the same 11% of player-weeks on the test season, the rule finds 6.3% injured, the mid-term model 6.3% and
the final model 7.9% (difference to the rule +1.5 points, 95% CI +0.0 to +3.2; `compare_rule.py`). A small edge, at
the limit of what this season can show.

**Where it struggles** (`edge_cases.py`). Players with no muscle injury on file are 34% of the test weeks and 12% of
the injuries; the model still ranks them well (AUC 0.78) but never flags them red, so green is no all-clear. Among
players who all have an injury history the AUC is 0.68. Planning zero minutes lowers the score in 99.5% of 6,425
test weeks with at least 60 minutes and never raises it (at the mid-term it rose in 12%). Validation seasons range
from 0.66 to 0.71.

## How it works

**Question.** One row per player and Monday. Label: does a muscle injury (hamstring, thigh, calf, groin, adductor,
muscle strain or tear) start in the next 14 days? That is the case in about 2% of rows. Players who are injured on
that Monday are left out.

**Data for training and testing.** Twelve seasons, 2014/15 to 2025/26, from the public Transfermarkt data: minutes
in all competitions, fixtures, coaches and market values (David Cariboo's dataset) and the injury histories (salimt's
dataset). The model learns from the Bundesliga, Premier League, La Liga, Serie A and Ligue 1 together (about 890,000
player-weeks and 19,000 muscle injuries); validation and test only use the 155,186 Bundesliga player-weeks.

**Features (32).** Every feature only uses what was known before the Monday.
- Match load: minutes in the last 7 and 28 days, load spike (7 vs 28 days), EWMA load trend, games in the last 7
  and 14 days, games with short rest, minutes this and last season, full-90 streak, European games.
- Injury history: muscle injuries in the last year and in the career, days since the last return, severity of the
  last muscle injury, days missed in the last year.
- Club and schedule: club games in the last and the next 14 days, away games, days since a coach change, number of
  injured teammates.
- Player and time: age, height, position, strong foot, market value, month, phase of the season.

**Model.** XGBoost (gradient-boosted trees), calibrated with isotonic regression so that a score of 5% means about
5 in 100. SHAP values explain each score, and a short rule list turns the strongest drivers into a suggestion.

**The running season.** The public Transfermarkt data stop in summer 2026, and Transfermarkt does not allow
automated access. So the season 2026/27 comes from two APIs, refreshed every morning by a GitHub Action:
- OpenLigaDB (free): fixtures and results of the Bundesliga clubs in all competitions, and the international windows.
- API-Football (paid Pro plan): minutes of every player in every game, squads, coaches, injury periods, and the
  players reported missing for the next match (until those reports come out, a few days before the match, we show
  who missed the last one).

`api_bridge.py` joins the API data to the Transfermarkt data: clubs by their common match dates, players by club,
date, surname and minutes. 1,647 API players are matched. Players we cannot match, mostly at the promoted clubs
Elversberg and Paderborn whose 2. Bundesliga past is not in the Transfermarkt data, get an id of their own. The
running season then goes through exactly the same feature code as the past seasons, so every number the app shows
for this week is real.

## How we tested and chose

**Train, validation, test.** We always train on seasons before the one we predict, as a club would. Validation:
2020/21 to 2024/25, each season predicted by a model that only knew the seasons before it; every choice was made
here. Test: 2025/26. A random split would let the model learn from weeks after the week it predicts. In the
mid-term we also checked players the model had never seen (AUC 0.66).

**Which data helped.** A data source was kept only if it raised both AUC and PR-AUC on the validation seasons and
AUC in at least 4 of the 5 seasons. Mean over the validation seasons (the first rows with the untuned mid-term
settings, the rest with the final LightGBM settings):

| Feature set | AUC | PR-AUC |
|---|---|---|
| Mid-term features (14) | 0.637 | 0.041 |
| + injury history | 0.654 | 0.046 |
| + load pattern | 0.647 | 0.047 |
| + club context and market value (30 features) | 0.668 | 0.053 |
| + club games in the next 14 days (31) | 0.679 | 0.057 |
| + injured teammates (final, 32) | 0.683 | 0.059 |
| 31 + substitutions (for injury, early, rest) and yellow cards | 0.680 | 0.058 |
| 31 + days since a transfer | 0.680 | 0.057 |
| 31 + team form (points per game, league position) | 0.680 | 0.056 |
| 31 + minutes at national-team tournaments | 0.679 | 0.057 |
| 32 + week after an international break | 0.683 | 0.058 |
| 32 + match statistics from API-Football (duels, dribbles, fouls drawn, tackles, rating) | 0.678–0.680 | 0.053–0.055 |

Only the coming fixtures and the injured teammates passed. The week after an international break does have more
injuries (3.0% vs 2.3%), but the fixtures of the next 14 days already cover it. European games were in the model
from the start, through the minutes in all competitions and the club's fixtures. The match statistics were tested
on a rebuilt table that includes the running season (`test_new_features.py`); fouls drawn and tackles raised AUC in
4 of 5 seasons but lowered PR-AUC. Sprints and high-speed running would be the next thing to try, but those data
stay inside the clubs.

**Which model.** In the first round LightGBM and logistic regression were close on the validation seasons (AUC
0.683 vs 0.686, PR-AUC 0.059 vs 0.056); we kept LightGBM for the higher PR-AUC, the non-linear effects (such as the
risky weeks right after a return) and exact SHAP values. The neural network was weaker (0.657). In the second round
(`compare_models.py`, pooled over the validation seasons, Bundesliga weeks only) we also tried other models and more
training data:

| Training data | Model | AUC | PR-AUC | Seasons better than LightGBM on the Bundesliga |
|---|---|---|---|---|
| Bundesliga | LightGBM | 0.682 | 0.054 | – |
| Bundesliga | CatBoost / XGBoost / logistic regression | 0.680 / 0.683 / 0.686 | 0.053 / 0.053 / 0.053 | 1 / 3 / 2 of 5 |
| Bundesliga | average of LightGBM and logistic regression | 0.688 | 0.055 | 5 of 5 |
| Five top leagues | LightGBM / CatBoost | 0.687 / 0.686 | 0.058 / 0.058 | 3 / 3 of 5 |
| **Five top leagues** | **XGBoost** | **0.688** | **0.058** | **4 of 5** |
| Five top leagues | average of LightGBM, CatBoost and logistic regression | 0.689 | 0.057 | 4 of 5 |

XGBoost on the five leagues passes the same rule as the data sources, has the best PR-AUC among the models that
pass, and is a single tree model, so SHAP and the what-if stay exact. On the same data the tree models are within
0.002 AUC of each other; what helped was having five times more injuries to learn from. That is our main lesson:
**better information beat a fancier algorithm.**

**Third round: more out of the data we have.** Shortly before the final presentation we tried a last set of ideas
(`test_ideas.py`, same rule as above, pooled over the validation seasons, XGBoost on the five leagues). Because the
differences were so small, a candidate also had to keep its gain when the model was trained with two other random
seeds.

| Candidate | AUC | PR-AUC | Seasons better |
|---|---|---|---|
| Current model | 0.6876 | 0.0575 | – |
| Minutes played since the return from the last muscle injury | 0.6867 | 0.0571 | 1 of 5 |
| Muscle injuries per 1000 minutes played (career, last 365 days) | 0.6882 | 0.0577 | 4 of 5, but not with other seeds |
| More weight on recent seasons (0.85 / 0.7 per year) | 0.6864 / 0.6847 | 0.0568 / 0.0556 | 1 / 0 of 5 |
| Average of XGBoost and LightGBM | 0.6876 | 0.0573 | 2 of 5 |
| Monotone constraints (more past injuries never lower the risk) | 0.6878 | 0.0566 | 3 of 5 |
| Training without weeks followed by an "unknown injury" | 0.6869 | 0.0572 | 1 of 5 |
| Rest in hours from the kick-off times (API-Football) | 0.6872 | 0.0574 | 1 of 5 |

Nothing passed, so the model stays as it is. The one candidate that passed at first, injuries per 1000 minutes, did
not hold up with other seeds (AUC +0.0004 and 0.0000, PR-AUC lower both times): a gain of that size is noise. Still
open: national-team minutes outside tournaments (qualifiers, Nations League, friendlies). API-Football has them with
player minutes from 2018 (friendlies from 2022). The daily update downloads them within the API limit; by 14
December 3,165 of 6,753 matches were in, too few to test fairly, so this test is not run yet. Once complete it runs
with `python3 test_ideas.py api`.

**Two injury sources.** We also tried to take everything from API-Football, injuries included, to have a single
source. Before training we compared the injuries for the 495 players that are in both sources
(`compare_injury_sources.py`):

| Season | Muscle injuries in Transfermarkt | in API-Football | Transfermarkt injuries also in the API (±7 days) |
|---|---|---|---|
| 2017/18 | 77 | 15 | 7 |
| 2018/19 | 68 | 47 | 24 |
| 2019/20 | 68 | 42 | 22 |
| 2020/21 | 118 | 71 | 40 |
| 2021/22 | 142 | 64 | 46 |
| 2022/23 | 166 | 78 | 55 |
| 2023/24 | 190 | 196 | 110 |
| 2024/25 | 233 | 255 | 156 |
| 2025/26 | 270 | 49 | 26 |

The minutes agree (93% of the API's Bundesliga appearances have the same minutes ±3 in Transfermarkt), but the
injuries do not: in most seasons the API lists far fewer, and often different ones. Labels from the API would teach
the model that many injured weeks were healthy. So the labels stay Transfermarkt's (until 29 Sep 2026), and weeks
after that are scored but not used for training.

**A note on the test season.** We looked at the test season after each round of new data: 30 features 0.712, 31
features 0.732, 32 features 0.730, and after the second model round 0.738. After that the model stayed fixed; the comparison
with the simple rule above was computed on it afterwards. The decisions themselves were always taken on the validation
seasons. Differences of about ±0.01 are within the uncertainty.

## Run it

Python 3.13. Use a fresh environment so the saved model loads with the same library versions:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m streamlit run app.py          # the app; app_data/ is in the repository
```

The full pipeline needs the raw data (about 250 MB, not in the repository; `update_data.py` downloads it).
`compare_models.py` also needs CatBoost, which the app does not: `pip install catboost==1.2.10`.

```bash
python3 update_data.py                    # 0) public Transfermarkt data -> daten/
python3 build_player_weeks.py             # 1) Bundesliga player-weeks -> daten/player_weeks.csv (2 min)
INJURYIQ_LEAGUES=L1,GB1,ES1,IT1,FR1 python3 build_player_weeks.py    #    five leagues -> daten/player_weeks_top5.csv (8 min)
python3 compare_models.py                 # 2) second model round, validation only (30 min)
python3 test_new_features.py              #    match statistics as features, validation only (4 min)
python3 test_ideas.py                     #    third round, validation only (about 1 hour)
python3 train_evaluate.py                 # 3) validation + test, tables and figures -> ergebnisse/ (12 min)
INJURYIQ_RETRAIN=1 python3 prepare_dashboard.py   # 4) final model and scores -> app_data/ (20 min)
```

The running season needs the API data. With a key from api-sports.io (`API_FOOTBALL_KEY`):

```bash
python3 update_live.py                    # fixtures and results (OpenLigaDB, no key)
python3 update_injuries.py                # absences + all API-Football data -> app_data/api/
python3 compare_injury_sources.py         # the comparison of the two injury sources
python3 compare_rule.py                   # final model vs. the best simple rule on the test season
python3 edge_cases.py                     # where the model struggles
```

Every morning the GitHub Action (`.github/workflows/weekly_update.yml`, secret `API_FOOTBALL_KEY`) runs
`update_live.py`, `update_injuries.py`, `update_data.py`, `build_player_weeks.py` and `prepare_dashboard.py` and commits
`app_data/`. The daily run does not retrain: it scores the running season with the saved model, which takes a few
seconds. If a source fails, the last data stay. Streamlit Community Cloud redeploys the app after each commit.
Optional: with `ANTHROPIC_API_KEY` set, an LLM rewrites the weekly report from the model's facts. Every request in
the app goes to `logs/requests.csv`.

## Files

| File | What it does |
|---|---|
| `features.py` | Feature lists, model settings, validation and test seasons |
| `update_data.py` | Downloads the public Transfermarkt data |
| `update_live.py` | Fixtures and results of the running season (OpenLigaDB) |
| `update_injuries.py` | Players out for the next match, then calls `api_football.py` |
| `api_football.py` | Minutes per player and game, squads, coaches, injury periods, match statistics, kick-off times and national-team minutes (`app_data/api/`) |
| `api_bridge.py` | Matches API clubs and players to Transfermarkt and adds the running season |
| `build_player_weeks.py` | The player-week table with label and features |
| `compare_models.py`, `test_new_features.py`, `test_ideas.py` (with `extra_features.py`), `compare_injury_sources.py`, `compare_rule.py`, `edge_cases.py` | The experiments behind the decisions above |
| `train_evaluate.py` | Validation and test of six models, bootstrap, calibration, traffic light, SHAP, figures |
| `prepare_dashboard.py` | Out-of-sample scores, traffic-light thresholds, track record, saved model |
| `app.py` | The Streamlit app |
| `docs/` | The project website (GitHub Pages) |

## Limits

- **Moderate signal.** Most red weeks end without an injury, and some injuries start in green weeks. InjuryIQ helps
  the staff look in the right place; the decision stays with them, and it is not a diagnosis.
- **Noisy labels.** Transfermarkt misses minor injuries, and about 30,000 entries just say "unknown injury".
- **Live data.** Two sources joined by name and date, so a few players may be matched wrongly or not at all.
  Injuries after September 2026 come from API-Football and are probably incomplete; coach changes in 2026/27 come
  from its coach list, which has gaps; market values stay at their last public value (June 2026).
- **What we cannot see.** GPS data, training load, sleep and medical tests stay inside the clubs.
- **Associations, not causes.** The what-if shows how the score moves, not what will happen.
- **Drift.** Injuries were more frequent in 2025/26 and the model slightly underestimated the level (2.5% predicted
  vs 2.7% observed). It has to be retrained every season.
- **Privacy.** Injury history is health data (GDPR): consent, access for the medical staff only, never used for
  contracts or transfers.

## Use of AI tools

We used AI assistants (Claude) for help with code, debugging and wording. The idea, the modelling decisions and the
interpretation of the results are our own, and we checked every number in this README against the scripts above.
