"""Step 3: final model and everything the app needs (app_data/).

Full run, about 20 minutes:   INJURYIQ_RETRAIN=1 python3 prepare_dashboard.py
    Every Bundesliga season from 2018/19 on is scored by a model trained only on earlier seasons of the five top
    leagues, so all scores in the app are out-of-sample. The traffic-light thresholds and the "track record" table
    come from these scores. Then the live model is trained on all weeks with a known outcome and saved.

Daily run, a few seconds:     python3 prepare_dashboard.py   (this is what the GitHub Action calls)
    The saved model scores the running season again with the newest data. History, thresholds and the track
    record stay the same, so the model only changes when we retrain it on purpose.
"""
import gzip
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold

from features import CATEGORICAL, FINAL, TOP5_FILE, XGB_PARAMS

warnings.filterwarnings("ignore")
FIRST_SCORED = 2018
MODEL = "app_data/model.pkl.gz"

if os.path.exists("daten/.incomplete") or not os.path.exists("daten/player_weeks.csv"):
    print("no new player-weeks (raw data missing): app_data stays as it is")
    raise SystemExit(0)


def src(rel):
    for p in ("daten/" + rel + ".csv", "daten/" + rel + ".csv.gz"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("daten/" + rel + ".csv(.gz)")


def wilson(k, n, z=1.96):
    """95% interval for a share k/n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


os.makedirs("app_data", exist_ok=True)
df = pd.read_csv("daten/player_weeks.csv", parse_dates=["week"])
LAST = int(df.season.max())  # the running season
saved = pickle.load(gzip.open(MODEL, "rb")) if os.path.exists(MODEL) else {}
daily = os.environ.get("INJURYIQ_RETRAIN") != "1" and saved.get("frozen", False)

if daily:
    CATS, cal, gbm, thr, rel, lt = (saved[k] for k in ("cats", "cal", "gbm", "thr", "reliability", "light_stats"))
    for c, cats in CATS.items():
        df[c] = pd.Categorical(df[c], categories=cats)
    scored = df[df.season == LAST].copy()
    scored["risk"] = cal.predict_proba(scored[FINAL])[:, 1]
    print(f"daily run: season {LAST} scored with the saved model ({len(scored)} player-weeks)")
else:
    top5 = pd.read_csv(TOP5_FILE, parse_dates=["week"])
    CATS = {c: sorted(set(df[c].dropna().unique()) | set(top5[c].dropna().unique())) for c in CATEGORICAL}
    for c, cats in CATS.items():
        df[c] = pd.Categorical(df[c], categories=cats)
        top5[c] = pd.Categorical(top5[c], categories=cats)

    def fit(tr, explain=False):
        tr = tr[tr.label_known == 1]
        g = xgb.XGBClassifier(**XGB_PARAMS).fit(tr[FINAL], tr.label) if explain else None  # for SHAP
        c = CalibratedClassifierCV(xgb.XGBClassifier(**XGB_PARAMS), method="isotonic",
                                   cv=list(GroupKFold(4).split(tr, tr.label, tr.player_id))).fit(tr[FINAL], tr.label)
        return g, c

    parts = []
    for s in range(FIRST_SCORED, LAST + 1):
        _, c = fit(top5[top5.season < s])
        part = df[df.season == s].copy()
        part["risk"] = c.predict_proba(part[FINAL])[:, 1]
        parts.append(part)
        print("season", s, "scored", flush=True)
    scored = pd.concat(parts)
    gbm, cal = fit(pd.concat([top5[top5.season < LAST], df[df.season == LAST]]), explain=True)

    # traffic light: top 30% / top 10% of all out-of-sample scores
    thr = dict(yellow=float(np.quantile(scored.risk, 0.70)), red=float(np.quantile(scored.risk, 0.90)))
    # track record: observed injury rate in 20 score bands and per traffic-light colour
    edges = np.unique(np.quantile(scored.risk, np.linspace(0, 1, 21)))
    known = scored[scored.label_known == 1].copy()
    known["band"] = np.clip(np.searchsorted(edges, known.risk, side="right") - 1, 0, len(edges) - 2)
    rel = known.groupby("band").label.agg(["size", "sum"]).reset_index()
    rel["lo_edge"], rel["hi_edge"] = edges[rel.band], edges[rel.band + 1]
    rel["rate"] = rel["sum"] / rel["size"]
    rel[["ci_lo", "ci_hi"]] = [wilson(k, n) for k, n in zip(rel["sum"], rel["size"])]
    colour = np.where(known.risk >= thr["red"], "red", np.where(known.risk >= thr["yellow"], "yellow", "green"))
    lt = pd.DataFrame(dict(light=colour, y=known.label)).groupby("light").y.agg(["size", "sum"])
    lt["rate"] = lt["sum"] / lt["size"]
    lt[["ci_lo", "ci_hi"]] = [wilson(k, n) for k, n in zip(lt["sum"], lt["size"])]
    print(lt.round(4))

# player names and clubs; in the running season the club of the latest appearance
app = pd.read_csv(src("transfermarkt_dcaribou/appearances"), usecols=["player_id", "player_club_id", "date", "competition_id"],
                  parse_dates=["date"])
clubs = pd.read_csv(src("transfermarkt_dcaribou/clubs"), usecols=["club_id", "name"])
names = pd.read_csv(src("transfermarkt_dcaribou/players"), usecols=["player_id", "name"])
if os.path.exists("daten/api_extension.pkl"):  # running season from API-Football (see api_bridge.py)
    ext = pd.read_pickle("daten/api_extension.pkl")
    app = pd.concat([app, ext["app_new"][["player_id", "player_club_id", "date", "competition_id"]]], ignore_index=True)
    clubs = pd.concat([clubs, ext["clubs_new"]], ignore_index=True)
    names = pd.concat([names, ext["names_new"]], ignore_index=True)
clubs = clubs.drop_duplicates("club_id").rename(columns={"club_id": "player_club_id", "name": "club"})
names = names.drop_duplicates("player_id")
app = app[app.competition_id == "L1"].sort_values("date")
app["season"] = np.where(app.date.dt.month >= 7, app.date.dt.year, app.date.dt.year - 1)
club = app.groupby(["player_id", "season"]).player_club_id.agg(lambda s: s.mode().iloc[0]).reset_index()
latest = app[app.season == app.season.max()].groupby("player_id").player_club_id.last()
now = club.season == app.season.max()
club.loc[now, "player_club_id"] = club.loc[now, "player_id"].map(latest)
scored = scored.merge(club, on=["player_id", "season"], how="left").merge(clubs, on="player_club_id", how="left") \
    .merge(names, on="player_id", how="left")
scored["club"] = scored.club.fillna("?").str.replace(r" (e\.V\.|e\. V\.)$", "", regex=True)

keep = ["player_id", "season", "week", "name", "club", "player_club_id", "risk", "label", "label_known", "next_group",
        "days_missed_next"] + FINAL
if daily:
    old = pd.read_pickle("app_data/weeks_scored.pkl.gz")
    scored = pd.concat([old[old.season < LAST], scored[keep]], ignore_index=True)
scored[keep].to_pickle("app_data/weeks_scored.pkl.gz")
metrics = pd.read_csv("ergebnisse/metrics_test.csv", index_col=0) if os.path.exists("ergebnisse/metrics_test.csv") else None
with gzip.open(MODEL, "wb") as f:  # compressed because of GitHub's file-size limit
    pickle.dump(dict(cal=cal, gbm=gbm, features=FINAL, cats=CATS, thr=thr, reliability=rel, light_stats=lt,
                     test_metrics=metrics, frozen=True, model="XGBoost, five top leagues"), f)
print("player-weeks:", len(scored), "| clubs:", scored.club.nunique(), "| thresholds:", thr)
