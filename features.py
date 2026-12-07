"""Shared feature lists and model settings (used by train_evaluate.py, prepare_dashboard.py and app.py)."""

# Baseline: 3 features, logistic regression
BASE = ["age", "muscle_365d", "min_28d"]

# Mid-term model (14 features)
MIDTERM = ["min_7d", "min_28d", "acr", "games_lt72h_21d", "bench_jump", "muscle_365d", "days_since_return",
           "same_group_before", "age", "height_in_cm", "month", "position", "foot", "phase"]

# Added for the final (all computed from data available before the Monday)
INJURY_HISTORY = ["muscle_career", "days_missed_365d", "last_muscle_days_missed", "days_since_muscle_return", "any_inj_365d"]
LOAD_PATTERN = ["games_7d", "games_14d", "min_season", "min_prev_season", "full90_streak", "ewma_acwr", "eu_games_28d"]
CLUB_CONTEXT = ["club_games_14d", "club_away_14d", "days_since_coach_change"]
STATUS = ["log_market_value"]
SCHEDULE_AHEAD = ["club_games_next_14d"]  # club fixtures in the next 14 days (published fixture list)
SQUAD = ["injured_teammates"]  # teammates injured on that Monday

# Tested on the validation seasons and NOT kept (no gain): match events from game_events.csv
TESTED_NOT_KEPT = ["inj_sub_7d", "inj_sub_28d", "inj_sub_365d", "days_since_inj_sub", "early_sub_14d", "rest_sub_28d", "yellow_28d",
                   "days_since_transfer", "team_ppg_5", "league_position", "nt_tourn_min_120d", "intl_break",
                   # API-Football match statistics 2017/18 onwards (test_new_features.py): no gain either
                   "duels_28d", "duels_7d", "duels_p90_28d", "dribbles_28d", "fouls_drawn_28d", "tackles_28d", "rating_28d"]

FINAL = MIDTERM + INJURY_HISTORY + LOAD_PATTERN + CLUB_CONTEXT + STATUS + SCHEDULE_AHEAD + SQUAD
CATEGORICAL = ["position", "foot", "phase"]
NEVER_FEATURES = ["label", "next_group", "days_missed_next"]  # outcome columns: using them would leak the answer

# LightGBM settings chosen on the rolling validation seasons 2020/21–2024/25 (see README, "How we chose the model")
PARAMS = dict(n_estimators=600, learning_rate=0.015, num_leaves=7, min_child_samples=400, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.5, reg_lambda=5, random_state=0, verbose=-1)
MIDTERM_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, random_state=0, verbose=-1)

# Final model since 7 Dec 2026: XGBoost trained on the five top leagues (Bundesliga, Premier League, La Liga, Serie A,
# Ligue 1; same features), evaluated on Bundesliga weeks only. Chosen on the validation seasons
# (compare_models.py, ergebnisse/model_comparison_validation.csv); LightGBM on the Bundesliga alone was the earlier final.
XGB_PARAMS = dict(n_estimators=700, learning_rate=0.02, max_depth=3, min_child_weight=50, subsample=0.8, colsample_bytree=0.5,
                  reg_lambda=5, tree_method="hist", enable_categorical=True, random_state=0, n_jobs=4)
TRAIN_LEAGUES = ["L1", "GB1", "ES1", "IT1", "FR1"]
TOP5_FILE = "daten/player_weeks_top5.csv"  # built with INJURYIQ_LEAGUES=L1,GB1,ES1,IT1,FR1 python3 build_player_weeks.py

VALIDATION_SEASONS = [2020, 2021, 2022, 2023, 2024]  # each scored by a model trained on earlier seasons only
TEST_SEASON = 2025  # 2025/26: touched once, at the very end

LABELS = {
    "min_7d": "Minutes last 7 days", "min_28d": "Minutes last 28 days", "acr": "Load spike (7d vs 28d)",
    "games_lt72h_21d": "Short-rest games (21 d)", "bench_jump": "Starting after bench spell",
    "muscle_365d": "Muscle injuries last 365 d", "days_since_return": "Days since last return",
    "same_group_before": "Ever had a muscle injury", "age": "Age", "height_in_cm": "Height",
    "month": "Month", "position": "Position", "foot": "Strong foot", "phase": "Season phase",
    "muscle_career": "Muscle injuries (career)", "days_missed_365d": "Days missed last 365 d",
    "last_muscle_days_missed": "Severity of last muscle injury", "days_since_muscle_return": "Days since muscle-injury return",
    "any_inj_365d": "Injuries of any kind last 365 d", "games_7d": "Games last 7 days", "games_14d": "Games last 14 days",
    "min_season": "Minutes this season", "min_prev_season": "Minutes last season", "full90_streak": "Full-90 streak",
    "ewma_acwr": "Load trend (EWMA 7d/28d)", "eu_games_28d": "European games last 28 d",
    "club_games_14d": "Club fixtures last 14 d", "club_away_14d": "Away games last 14 d",
    "days_since_coach_change": "Days since coach change", "log_market_value": "Market value (log)",
    "club_games_next_14d": "Club fixtures next 14 d", "injured_teammates": "Injured teammates",
}
