"""Step 2 – honest evaluation of InjuryIQ: train / validation / test.

  * Validation: seasons 2020/21 – 2024/25. Each season is scored by a model trained only on EARLIER seasons
    (rolling origin). All modelling choices (features, LightGBM settings) were made on these seasons only.
  * Test: season 2025/26, never used for any choice. Scored once, by a model trained on all seasons up to 2024/25.

Compared models: baseline logistic regression (3 features), logistic regression (all features), a small neural
network (MLP), the mid-term LightGBM (14 features) and the final LightGBM (32 features).

Usage:  python3 train_evaluate.py      ->  results and figures in ergebnisse/
"""
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (BASE, CATEGORICAL, FINAL, LABELS, MIDTERM, MIDTERM_PARAMS, PARAMS, TEST_SEASON, TOP5_FILE,
                      VALIDATION_SEASONS, XGB_PARAMS)
import xgboost as xgb

OUT = "ergebnisse"
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv("daten/player_weeks.csv", parse_dates=["week"])
df = df[df.label_known == 1]  # weeks whose 14-day outcome is already in the injury data
# training data of the final model: the five top leagues (evaluation stays on the Bundesliga weeks in df)
dft = pd.read_csv(TOP5_FILE, parse_dates=["week"])
dft = dft[dft.label_known == 1]
for c in CATEGORICAL:
    cats = sorted(set(df[c].dropna().unique()) | set(dft[c].dropna().unique()))
    df[c] = pd.Categorical(df[c], categories=cats)
    dft[c] = pd.Categorical(dft[c], categories=cats)


# ------------------------------------------------------------------ models
def logreg(feats):
    num = [f for f in feats if f not in CATEGORICAL]
    cat = [f for f in feats if f in CATEGORICAL]
    pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)]
                            + ([("cat", OneHotEncoder(handle_unknown="ignore"), cat)] if cat else []))
    return make_pipeline(pre, LogisticRegression(class_weight="balanced", max_iter=3000, C=0.1))


def mlp():
    num = [f for f in FINAL if f not in CATEGORICAL]
    pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return make_pipeline(pre, MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True,
                                            max_iter=200, random_state=0))


MODELS = {  # name: (features, factory)
    "Baseline: logistic regression (3 features)": (BASE, lambda: logreg(BASE)),
    "Logistic regression (32 features)": (FINAL, lambda: logreg(FINAL)),
    "Neural network, MLP (32 features)": (FINAL, mlp),
    "LightGBM mid-term (14 features)": (MIDTERM, lambda: lgb.LGBMClassifier(**MIDTERM_PARAMS)),
    "LightGBM (32 features, Bundesliga)": (FINAL, lambda: lgb.LGBMClassifier(**PARAMS)),
    "XGBoost final (32 features, top-5 leagues)": (FINAL, lambda: xgb.XGBClassifier(**XGB_PARAMS)),
}
TOP5 = {"XGBoost final (32 features, top-5 leagues)"}  # trained on dft instead of df
FIN = "XGBoost final (32 features, top-5 leagues)"
SHORT = {k: s for k, s in zip(MODELS, ["Baseline (LogReg, 3)", "LogReg (32)", "Neural net (MLP)", "LightGBM mid-term",
                                       "LightGBM (Bundesliga)", "XGBoost final"])}


def train(name, before):
    d = dft if name in TOP5 else df
    return d[d.season < before]


def scores(y, p):
    y = np.asarray(y)
    k = int(len(p) * 0.10)
    top = np.argsort(-p)[:k]
    return dict(AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p),
                top10_hit_rate=y[top].mean(), lift_top10=y[top].mean() / y.mean())


# ------------------------------------------------------------------ 1) validation (rolling origin)
print("=== VALIDATION: seasons", VALIDATION_SEASONS, "(each trained on earlier seasons only)")
val_rows = []
for s in VALIDATION_SEASONS:
    va = df[df.season == s]
    for name, (F, make) in MODELS.items():
        tr = train(name, s)
        p = make().fit(tr[F], tr.label).predict_proba(va[F])[:, 1]
        val_rows.append(dict(model=name, season=s, **scores(va.label, p)))
val = pd.DataFrame(val_rows)
val_mean = val.groupby("model", sort=False)[["AUC", "PR_AUC", "top10_hit_rate", "lift_top10"]].mean()
print(val_mean.round(4).to_string())
val.to_csv(f"{OUT}/validation_per_season.csv", index=False)
val_mean.round(4).to_csv(f"{OUT}/metrics_validation.csv")

# ------------------------------------------------------------------ 2) test (2025/26, once)
print(f"\n=== TEST: season {TEST_SEASON}/{str(TEST_SEASON + 1)[2:]} (trained on all seasons up to {TEST_SEASON - 1})")
tr, te = df[df.season < TEST_SEASON], df[df.season == TEST_SEASON]
y = te.label.values
preds, test_rows = {}, []
rng = np.random.default_rng(0)
boot = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
for name, (F, make) in MODELS.items():
    trn = train(name, TEST_SEASON)
    p = make().fit(trn[F], trn.label).predict_proba(te[F])[:, 1]
    preds[name] = p
    sc = scores(y, p)
    b_auc = [roc_auc_score(y[i], p[i]) for i in boot]
    b_pr = [average_precision_score(y[i], p[i]) for i in boot]
    b_hit = []
    for i in boot:
        k = int(len(i) * 0.10)
        b_hit.append(y[i][np.argsort(-p[i])[:k]].mean())
    test_rows.append(dict(model=name, **sc, AUC_lo=np.percentile(b_auc, 2.5), AUC_hi=np.percentile(b_auc, 97.5),
                          PR_AUC_lo=np.percentile(b_pr, 2.5), PR_AUC_hi=np.percentile(b_pr, 97.5),
                          top10_lo=np.percentile(b_hit, 2.5), top10_hi=np.percentile(b_hit, 97.5)))
test = pd.DataFrame(test_rows).set_index("model")
print(test.round(4).to_string())
print(f"Test set: {len(y)} player-weeks, {int(y.sum())} muscle injuries (base rate {y.mean():.2%})")
test.round(4).to_csv(f"{OUT}/metrics_test.csv")

# paired bootstrap: final vs baseline / mid-term
fin = preds[FIN]
for other in ["Baseline: logistic regression (3 features)", "LightGBM mid-term (14 features)",
              "LightGBM (32 features, Bundesliga)"]:
    d = np.array([roc_auc_score(y[i], fin[i]) - roc_auc_score(y[i], preds[other][i]) for i in boot])
    print(f"AUC difference final - {SHORT[other]}: {d.mean():+.3f} (95% CI {np.percentile(d, 2.5):+.3f} to "
          f"{np.percentile(d, 97.5):+.3f}); final better in {np.mean(d > 0):.0%} of resamples")

# ------------------------------------------------------------------ 3) calibration + traffic light on test
tr = train(FIN, TEST_SEASON)
cal = CalibratedClassifierCV(xgb.XGBClassifier(**XGB_PARAMS), method="isotonic",
                             cv=list(GroupKFold(n_splits=4).split(tr, tr.label, tr.player_id))).fit(tr[FINAL], tr.label)
p_cal = cal.predict_proba(te[FINAL])[:, 1]
print(f"\nCalibrated: Brier {brier_score_loss(y, p_cal):.4f} (always-predict-base-rate: "
      f"{brier_score_loss(y, np.full(len(y), tr.label.mean())):.4f}); mean forecast {p_cal.mean():.2%} vs actual {y.mean():.2%}")
# traffic-light thresholds from the TRAINING period only (top 30 % / top 10 % of out-of-fold scores)
oof = np.zeros(len(tr))
for a, b in GroupKFold(n_splits=4).split(tr, tr.label, tr.player_id):
    m = CalibratedClassifierCV(xgb.XGBClassifier(**XGB_PARAMS), method="isotonic", cv=3).fit(tr.iloc[a][FINAL],
                                                                                           tr.label.iloc[a])
    oof[b] = m.predict_proba(tr.iloc[b][FINAL])[:, 1]
thr = dict(yellow=float(np.quantile(oof, 0.70)), red=float(np.quantile(oof, 0.90)))
light = np.where(p_cal >= thr["red"], "red", np.where(p_cal >= thr["yellow"], "yellow", "green"))
lt = pd.DataFrame(dict(light=light, y=y)).groupby("light").y.agg(["size", "mean"]).reindex(["red", "yellow", "green"])
lt["share_of_injuries"] = pd.DataFrame(dict(light=light, y=y)).groupby("light").y.sum().reindex(lt.index) / y.sum()
print("Traffic light on test (thresholds fixed on training data):", {k: round(v, 4) for k, v in thr.items()})
print(lt.round(4).to_string())
lt.round(4).to_csv(f"{OUT}/traffic_light_test.csv")

# ------------------------------------------------------------------ 4) SHAP (final model, test season)
gbm = xgb.XGBClassifier(**XGB_PARAMS).fit(tr[FINAL], tr.label)
sv = shap.TreeExplainer(gbm).shap_values(te[FINAL])
sv = sv[1] if isinstance(sv, list) else sv
imp = pd.Series(np.abs(sv).mean(0), index=FINAL).sort_values(ascending=False)
print("\nSHAP importance (top 10):\n", imp.head(10).round(4).to_string())
imp.round(5).to_csv(f"{OUT}/shap_importance.csv")
te.assign(risk=p_cal, light=light, **{f"p_{SHORT[k]}": v for k, v in preds.items()}).to_csv(
    f"{OUT}/test_predictions.csv", index=False)

# ------------------------------------------------------------------ 5) figures
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#b8b8b8", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
COL = {SHORT[k]: c for k, c in zip(MODELS, [ORANGE, GREY, GREY, AQUA, GREY, BLUE])}

# (a) test AUC with 95 % CI
fig, ax = plt.subplots(figsize=(8, 4))
order = list(MODELS)
yy = np.arange(len(order))[::-1]
for yi, n in zip(yy, order):
    r = test.loc[n]
    ax.plot([r.AUC_lo, r.AUC_hi], [yi, yi], color=COL[SHORT[n]], lw=2, solid_capstyle="round")
    ax.plot(r.AUC, yi, "o", ms=10, color=COL[SHORT[n]], mec="white", mew=2)
    ax.text(r.AUC_hi + 0.004, yi, f"{r.AUC:.3f}", va="center", color=INK, fontsize=11)
ax.set_yticks(yy, [SHORT[n] for n in order])
ax.axvline(0.5, color="#dddddd", lw=1)
ax.set_xlim(0.6, 0.78)
ax.set_xlabel("AUC on unseen season 2025/26 (dot) with 95% bootstrap interval")
ax.grid(axis="x", color="#eeeeee")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_test_auc.png", dpi=200); plt.close(fig)

# (b) AUC per season: baseline vs mid-term vs final (validation seasons + test)
per = pd.concat([val[["model", "season", "AUC"]],
                 pd.DataFrame([dict(model=n, season=TEST_SEASON, AUC=test.loc[n, "AUC"]) for n in order])])
fig, ax = plt.subplots(figsize=(8, 4))
for n, c in [(order[0], ORANGE), (order[3], AQUA), (order[5], BLUE)]:
    d = per[per.model == n].sort_values("season")
    ax.plot(d.season, d.AUC, "-o", color=c, lw=2, ms=8, mec="white", mew=2, label=SHORT[n])
ax.axvspan(TEST_SEASON - 0.4, TEST_SEASON + 0.4, color="#f2f2f2", zorder=0)
ax.text(TEST_SEASON, 0.555, "test", ha="center", color=INK2, fontsize=10)
ax.set_xticks(per.season.unique(), [f"{s % 100:02d}/{(s + 1) % 100:02d}" for s in per.season.unique()])
ax.set_ylabel("AUC"); ax.set_ylim(0.55, 0.75); ax.grid(axis="y", color="#eeeeee")
ax.legend(frameon=False, loc="upper left", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_auc_per_season.png", dpi=200); plt.close(fig)

# (c) hit rate per risk decile on test (final, calibrated)
dec = pd.DataFrame(dict(p=p_cal, y=y))
dec["decile"] = pd.qcut(dec.p.rank(method="first"), 10, labels=range(1, 11))
hr = dec.groupby("decile", observed=True).y.mean()
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(hr.index.astype(int), hr.values * 100, color=[BLUE if i == 10 else "#9cc3ef" for i in hr.index.astype(int)],
       width=0.8, edgecolor="white", linewidth=2)
ax.axhline(y.mean() * 100, color=INK2, lw=1, ls="--")
ax.text(1, y.mean() * 100 + 0.15, f"average {y.mean():.1%}", color=INK2, fontsize=10)
ax.text(10, hr.iloc[-1] * 100 + 0.15, f"{hr.iloc[-1]:.1%}", ha="center", color=INK, fontsize=11)
ax.set_xticks(range(1, 11)); ax.set_xlabel("Risk decile (1 = lowest predicted risk, 10 = highest)")
ax.set_ylabel("Muscle injury within 14 days (%)"); ax.grid(axis="y", color="#eeeeee")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_deciles.png", dpi=200); plt.close(fig)

# (d) calibration
q = pd.qcut(pd.Series(p_cal).rank(method="first"), 10, labels=False)
cb = pd.DataFrame(dict(p=p_cal, y=y, q=q)).groupby("q").mean()
fig, ax = plt.subplots(figsize=(5, 5))
mx = max(cb.p.max(), cb.y.max()) * 100 * 1.1
ax.plot([0, mx], [0, mx], color="#dddddd", lw=1)
ax.plot(cb.p * 100, cb.y * 100, "-o", color=BLUE, lw=2, ms=8, mec="white", mew=2)
ax.set_xlabel("Predicted risk (%)"); ax.set_ylabel("Observed injury rate (%)"); ax.set_xlim(0, mx); ax.set_ylim(0, mx)
ax.grid(color="#eeeeee")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_calibration.png", dpi=200); plt.close(fig)

# (e) SHAP importance (top 10)
top = imp.head(10)[::-1]
fig, ax = plt.subplots(figsize=(8, 4.5))
new = set(FINAL) - set(MIDTERM)
ax.barh([LABELS[f] for f in top.index], top.values, color=[BLUE if f in new else "#9cc3ef" for f in top.index],
        height=0.7, edgecolor="white", linewidth=2)
ax.set_xlabel("Mean |SHAP value| on test season (impact on prediction)")
ax.grid(axis="x", color="#eeeeee")
ax.text(0.98, 0.04, "dark = new since mid-term", transform=ax.transAxes, ha="right", color=INK2, fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_shap.png", dpi=200); plt.close(fig)
print("\nFigures written to", OUT)
