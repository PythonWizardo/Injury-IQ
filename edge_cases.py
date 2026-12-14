"""Where the final model struggles: the edge cases from the mid-term, measured again.

- players with no muscle injury on file (clean record)
- players who all have an injury history
- the what-if: does planning zero minutes lower the score?  (live model, weeks of 2025/26 with >= 60 minutes)
- season to season: AUC per validation season

    python3 edge_cases.py      -> ergebnisse/edge_cases_test.csv   (needs train_evaluate.py and prepare_dashboard.py first)
"""
import gzip
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

d = pd.read_csv("ergebnisse/test_predictions.csv")
y, p = d.label, d["p_XGBoost final"]
clean, history = d.muscle_career == 0, d.muscle_career > 0
rows = [
    dict(case="clean record: share of weeks", value=round(clean.mean(), 3)),
    dict(case="clean record: share of injuries", value=round(y[clean].sum() / y.sum(), 3)),
    dict(case="clean record: AUC inside the group", value=round(roc_auc_score(y[clean], p[clean]), 3)),
    dict(case="clean record: share of weeks red", value=round((d.light[clean] == "red").mean(), 4)),
    dict(case="injury history: AUC inside the group", value=round(roc_auc_score(y[history], p[history]), 3)),
    dict(case="all test weeks: AUC", value=round(roc_auc_score(y, p), 3)),
]

# the what-if as the app computes it: zero minutes in the coming week
m = pickle.load(gzip.open("app_data/model.pkl.gz"))


def score(df):
    x = df[m["features"]].copy()
    for c, cats in m["cats"].items():
        x[c] = pd.Categorical(x[c], categories=cats)
    return m["cal"].predict_proba(x)[:, 1]


s = d[d.min_7d >= 60].copy()
z = s.copy()
z["min_28d"] = s.min_28d - s.min_7d
z["min_7d"] = 0
z["acr"] = z["ewma_acwr"] = 0.0
z["bench_jump"] = 0
z.loc[z.min_28d <= 0, ["acr", "ewma_acwr"]] = np.nan
diff = score(z) - score(s)
rows += [dict(case="what-if weeks tested", value=len(s)),
         dict(case="what-if: score goes down", value=round((diff < -0.0005).mean(), 3)),
         dict(case="what-if: score unchanged", value=round((abs(diff) <= 0.0005).mean(), 3)),
         dict(case="what-if: score goes up", value=round((diff > 0.0005).mean(), 3))]

v = pd.read_csv("ergebnisse/validation_per_season.csv")
v = v[v.model.str.startswith("XGBoost")]
rows += [dict(case=f"AUC validation season {s}/{str(s + 1)[2:]}", value=round(a, 3)) for s, a in zip(v.season, v.AUC)]

out = pd.DataFrame(rows)
out.to_csv("ergebnisse/edge_cases_test.csv", index=False)
print(out.to_string(index=False))
