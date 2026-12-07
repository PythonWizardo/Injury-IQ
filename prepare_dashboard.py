"""Step 3 – trains the final model and exports everything the dashboard needs to app_data/.

Full run (INJURYIQ_RETRAIN=1 python3 prepare_dashboard.py, about 40 minutes): every Bundesliga season from 2018/19 on
is scored by a model trained only on EARLIER seasons of the five top leagues (expanding window), so every score in
the app is out-of-sample; from these scores come the traffic-light thresholds and the reliability table. The live
model is then trained on all weeks with a known outcome and saved as frozen.

Daily run (python3 prepare_dashboard.py, used by the GitHub Action): the frozen model scores the running season
again with the newest data; history, thresholds and reliability table stay as they are.
"""
import glob
import os
import pickle
import warnings

warnings.filterwarnings("ignore")
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold

import xgboost as xgb

from features import CATEGORICAL, FINAL, TEST_SEASON, TOP5_FILE, XGB_PARAMS

os.makedirs("app_data", exist_ok=True)


if os.path.exists("daten/.incomplete") or not os.path.exists("daten/player_weeks.csv"):
    print("no rebuilt player-weeks (raw data not available): keeping the current app_data")
    raise SystemExit(0)


def src(rel):
    for p in ("daten/" + rel + ".csv", "daten/" + rel + ".csv.gz"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("daten/" + rel + ".csv(.gz)")
df = pd.read_csv("daten/player_weeks.csv", parse_dates=["week"])
import gzip  # noqa: E402

OLD = pickle.load(gzip.open("app_data/model.pkl.gz", "rb")) if os.path.exists("app_data/model.pkl.gz") else {}
DAILY = os.environ.get("INJURYIQ_RETRAIN") != "1" and OLD.get("frozen", False)
LAST = int(df.season.max())  # in a running season this is the current one
FIRST_SCORED = 2018


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


if DAILY:  # score the running season with the frozen model
    CATS, cal, gbm, thr, rel, lt = (OLD[k] for k in ("cats", "cal", "gbm", "thr", "reliability", "light_stats"))
    for c, cats in CATS.items():
        df[c] = pd.Categorical(df[c], categories=cats)
    scored = df[df.season == LAST].copy()
    scored["risk"] = cal.predict_proba(scored[FINAL])[:, 1]
    scored["band"] = 0
    print(f"daily run: season {LAST} scored with the frozen model ({len(scored)} player-weeks)")
else:
    top5 = pd.read_csv(TOP5_FILE, parse_dates=["week"])  # training data: five top leagues
    CATS = {c: sorted(set(df[c].dropna().unique()) | set(top5[c].dropna().unique())) for c in CATEGORICAL}
    for c, cats in CATS.items():
        df[c] = pd.Categorical(df[c], categories=cats)
        top5[c] = pd.Categorical(top5[c], categories=cats)

    def fit(tr, explain=False):
        tr = tr[tr.label_known == 1]  # train only on weeks whose outcome is known
        y = tr.label
        g = xgb.XGBClassifier(**XGB_PARAMS).fit(tr[FINAL], y) if explain else None  # for SHAP explanations
        c = CalibratedClassifierCV(xgb.XGBClassifier(**XGB_PARAMS), method="isotonic",
                                   cv=list(GroupKFold(4).split(tr, y, tr.player_id))).fit(tr[FINAL], y)
        return g, c

    parts = []
    for s in range(FIRST_SCORED, LAST + 1):  # Bundesliga weeks, each scored by a model of earlier seasons only
        _, c = fit(top5[top5.season < s])
        part = df[df.season == s].copy()
        part["risk"] = c.predict_proba(part[FINAL])[:, 1]
        parts.append(part)
        print("season", s, "scored", flush=True)
    scored = pd.concat(parts)
    # live model (scores this week, SHAP, what-if): all five leagues and all weeks with a known outcome
    gbm, cal = fit(pd.concat([top5[top5.season < LAST], df[df.season == LAST]]), explain=True)

    # traffic-light thresholds: top 30 % / top 10 % of all out-of-sample scores
    thr = dict(yellow=float(np.quantile(scored.risk, 0.70)), red=float(np.quantile(scored.risk, 0.90)))
    # reliability: observed injury rate per score band (20 bands) and per traffic light, out-of-sample
    edges = np.unique(np.quantile(scored.risk, np.linspace(0, 1, 21)))
    scored["band"] = np.clip(np.searchsorted(edges, scored.risk, side="right") - 1, 0, len(edges) - 2)
    known = scored[scored.label_known == 1]
    rel = known.groupby("band").label.agg(["size", "sum"]).reset_index()
    rel["lo_edge"], rel["hi_edge"] = edges[rel.band], edges[rel.band + 1]
    rel["rate"] = rel["sum"] / rel["size"]
    rel[["ci_lo", "ci_hi"]] = [wilson(k, n) for k, n in zip(rel["sum"], rel["size"])]
    light = np.where(known.risk >= thr["red"], "red", np.where(known.risk >= thr["yellow"], "yellow", "green"))
    lt = pd.DataFrame(dict(light=light, y=known.label)).groupby("light").y.agg(["size", "sum"])
    lt["rate"] = lt["sum"] / lt["size"]
    lt[["ci_lo", "ci_hi"]] = [wilson(k, n) for k, n in zip(lt["sum"], lt["size"])]
    print(lt.round(4))

# names and club (most frequent club per player-season, from Bundesliga appearances)
app = pd.read_csv(src("transfermarkt_dcaribou/appearances"), usecols=["player_id", "player_club_id", "date", "competition_id"],
                  parse_dates=["date"])
clubs = pd.read_csv(src("transfermarkt_dcaribou/clubs"), usecols=["club_id", "name"])
names = pd.read_csv(src("transfermarkt_dcaribou/players"), usecols=["player_id", "name"])
EXT = pd.read_pickle("daten/api_extension.pkl") if os.path.exists("daten/api_extension.pkl") else None
if EXT is not None:  # running season from API-Football: appearances, new players and clubs
    app = pd.concat([app, EXT["app_new"][["player_id", "player_club_id", "date", "competition_id"]]], ignore_index=True)
    clubs = pd.concat([clubs, EXT["clubs_new"]], ignore_index=True)
    names = pd.concat([names, EXT["names_new"]], ignore_index=True)
clubs = clubs.drop_duplicates("club_id").rename(columns={"club_id": "player_club_id", "name": "club"})
names = names.drop_duplicates("player_id")
app = app[app.competition_id == "L1"].sort_values("date")
app["season"] = np.where(app.date.dt.month >= 7, app.date.dt.year, app.date.dt.year - 1)
# club of a player-season: the most frequent one; in the running season the current (latest) one
club = app.groupby(["player_id", "season"]).player_club_id.agg(lambda s: s.mode().iloc[0]).reset_index()
latest = app[app.season == app.season.max()].groupby("player_id").player_club_id.last()
cur = club.season == app.season.max()
club.loc[cur, "player_club_id"] = club.loc[cur, "player_id"].map(latest)
scored = scored.merge(club, on=["player_id", "season"], how="left").merge(clubs, on="player_club_id", how="left").merge(
    names, on="player_id", how="left")
scored["club"] = scored.club.fillna("?").str.replace(r" (e\.V\.|e\. V\.)$", "", regex=True)
scored = scored.drop(columns=["band"])

keep = ["player_id", "season", "week", "name", "club", "player_club_id", "risk", "label", "label_known", "next_group",
        "days_missed_next"] + FINAL
if DAILY:  # keep the history, replace the running season
    old = pd.read_pickle("app_data/weeks_scored.pkl.gz")
    scored = pd.concat([old[old.season < LAST], scored[keep]], ignore_index=True)
scored[keep].to_pickle("app_data/weeks_scored.pkl.gz")
inj = pd.read_csv(sorted(glob.glob("daten/verletzungen/player_injuries*.csv"), key=os.path.getmtime)[-1], parse_dates=["from_date", "end_date"])
if EXT is not None:
    inj = pd.concat([inj, EXT["inj_new"]], ignore_index=True)
inj[inj.player_id.isin(scored.player_id.unique())].reindex(
    columns=["player_id", "from_date", "end_date", "injury_reason", "days_missed", "games_missed"]).to_pickle(
    "app_data/injuries.pkl.gz")
# national-team status (snapshot of today, shown in the live tab only, not a model feature)
pl = pd.read_csv(src("transfermarkt_dcaribou/players"), usecols=["player_id", "country_of_citizenship", "international_caps"])
pl[pl.player_id.isin(scored.player_id.unique())].to_csv("app_data/players_nt.csv", index=False)
# transfers since the last season (to place players at their current club in the live view)
tr = pd.read_csv(src("transfermarkt_dcaribou/transfers"), usecols=["player_id", "transfer_date", "to_club_id"],
                 parse_dates=["transfer_date"])
tr[tr.player_id.isin(scored.player_id.unique()) & (tr.transfer_date >= f"{TEST_SEASON}-07-01")].to_csv(
    "app_data/transfers_recent.csv", index=False)
metrics = pd.read_csv("ergebnisse/metrics_test.csv", index_col=0) if os.path.exists("ergebnisse/metrics_test.csv") else None
with gzip.open("app_data/model.pkl.gz", "wb") as f:  # compressed: GitHub's file-size limits
    pickle.dump(dict(cal=cal, gbm=gbm, features=FINAL, cats=CATS, thr=thr, reliability=rel, light_stats=lt,
                     test_metrics=metrics, frozen=True, model="XGBoost, five top leagues"), f)
print("player-weeks scored:", len(scored), "| clubs:", scored.club.nunique(), "| thresholds:", thr)
