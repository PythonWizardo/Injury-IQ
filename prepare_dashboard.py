"""Step 3 – trains the final model and exports everything the dashboard needs to app_data/.

Every season from 2018/19 to 2025/26 is scored by a model that has only seen EARLIER seasons (expanding window),
so every score shown in the app is out-of-sample. From these scores we also compute the reliability table
("of all player-weeks with a similar score, how many were actually followed by a muscle injury?").

Usage:  python3 prepare_dashboard.py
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

from features import CATEGORICAL, FINAL, PARAMS, TEST_SEASON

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
CATS = {c: sorted(df[c].dropna().unique()) for c in CATEGORICAL}
for c, cats in CATS.items():
    df[c] = pd.Categorical(df[c], categories=cats)

FIRST_SCORED = 2018


def fit(tr):
    tr = tr[tr.label_known == 1]  # train only on weeks whose outcome is known
    y = tr.label
    g = lgb.LGBMClassifier(**PARAMS).fit(tr[FINAL], y)  # for SHAP explanations
    c = CalibratedClassifierCV(lgb.LGBMClassifier(**PARAMS), method="isotonic",
                               cv=list(GroupKFold(4).split(tr, y, tr.player_id))).fit(tr[FINAL], y)
    return g, c


parts = []
LAST = int(df.season.max())  # in a running season this is the current one
for s in range(FIRST_SCORED, LAST + 1):
    _, c = fit(df[df.season < s])
    part = df[df.season == s].copy()
    part["risk"] = c.predict_proba(part[FINAL])[:, 1]
    parts.append(part)
    print("season", s, "scored")
scored = pd.concat(parts)
gbm, cal = fit(df[df.season < TEST_SEASON])  # model for what-if, SHAP and live scoring (trained up to 2024/25)

# traffic-light thresholds: top 30 % / top 10 % of all out-of-sample scores
thr = dict(yellow=float(np.quantile(scored.risk, 0.70)), red=float(np.quantile(scored.risk, 0.90)))


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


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
with open("app_data/model.pkl", "wb") as f:
    pickle.dump(dict(cal=cal, gbm=gbm, features=FINAL, cats=CATS, thr=thr, reliability=rel, light_stats=lt,
                     test_metrics=metrics), f)
print("player-weeks scored:", len(scored), "| clubs:", scored.club.nunique(), "| thresholds:", thr)
