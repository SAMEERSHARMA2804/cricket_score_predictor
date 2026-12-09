from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "t20i_info.csv"
FEATURES = ["batting_team", "bowling_team", "city", "current_score", "balls_left", "wicket_left", "current_run_rate", "last_five"]

st.set_page_config(page_title="T20 Cricket Score Predictor", page_icon="🏏", layout="centered")
st.title("🏏 T20 Cricket Score Predictor")
st.write("Estimate the final first-innings score from the current match situation using the historical T20I dataset.")


@st.cache_resource(show_spinner="Preparing match data and training the model...")
def train_model():
    if not DATA_PATH.exists():
        raise FileNotFoundError("t20i_info.csv is missing from the repository.")
    df = pd.read_csv(DATA_PATH)
    required = {"match_id", "batting_team", "bowling_team", "ball", "runs", "player_dismissed", "city", "venue"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    df = df.copy().sort_values(["match_id", "ball"])
    df["city"] = df["city"].fillna(df["venue"].fillna("").astype(str).str.split().str[0])
    city_counts = df["city"].value_counts()
    eligible_cities = city_counts[city_counts > 100].index
    if len(eligible_cities):
        df = df[df["city"].isin(eligible_cities)].copy()

    ball_parts = df["ball"].astype(str).str.split(".", n=1, expand=True)
    df["over"] = pd.to_numeric(ball_parts[0], errors="coerce").fillna(0).astype(int)
    df["ball_no"] = pd.to_numeric(ball_parts[1], errors="coerce").fillna(0).astype(int)
    df["ball_bowled"] = df["over"] * 6 + df["ball_no"]
    df["balls_left"] = (120 - df["ball_bowled"]).clip(lower=0)
    df["current_score"] = df.groupby("match_id")["runs"].cumsum()
    dismissed = df["player_dismissed"].fillna("0").astype(str).ne("0").astype(int)
    df["wicket_left"] = 10 - dismissed.groupby(df["match_id"]).cumsum()
    valid_balls = df["ball_bowled"].where(df["ball_bowled"] > 0)
    df["current_run_rate"] = (df["current_score"] * 6 / valid_balls).fillna(0)
    df["last_five"] = df.groupby("match_id")["runs"].transform(lambda values: values.rolling(30, min_periods=1).sum())
    totals = df.groupby("match_id")["runs"].sum().rename("final_score")
    df = df.join(totals, on="match_id")
    df = df[FEATURES + ["final_score"]].dropna()
    if len(df) < 100:
        raise ValueError("Not enough usable match records were found to train the model.")

    categorical = ["batting_team", "bowling_team", "city"]
    numeric = [column for column in FEATURES if column not in categorical]
    preprocessing = ColumnTransformer([
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
    ])
    model = Pipeline([
        ("preprocess", preprocessing),
        ("regressor", RandomForestRegressor(n_estimators=160, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    ])
    model.fit(df[FEATURES], df["final_score"])
    teams = sorted(set(df["batting_team"].dropna()) | set(df["bowling_team"].dropna()))
    cities = sorted(df["city"].dropna().unique().tolist())
    return model, teams, cities, len(df)


try:
    model, teams, cities, rows_used = train_model()
except Exception as exc:
    st.error("The cricket prediction model could not be prepared.")
    st.caption(str(exc))
    st.stop()

st.caption(f"Model trained from {rows_used:,} ball-by-ball records in the repository dataset. Estimates are illustrative, not live match data.")
if len(teams) < 2 or not cities:
    st.error("The dataset does not contain enough teams or venues for predictions.")
    st.stop()

with st.form("prediction_form"):
    batting_team = st.selectbox("Batting team", teams)
    bowling_options = [team for team in teams if team != batting_team]
    bowling_team = st.selectbox("Bowling team", bowling_options)
    city = st.selectbox("City", cities)
    current_score = st.number_input("Current score", min_value=0, max_value=300, value=75)
    overs = st.number_input("Overs completed", min_value=0.1, max_value=19.5, value=10.0, step=0.1)
    wickets_lost = st.number_input("Wickets lost", min_value=0, max_value=9, value=3)
    last_five = st.number_input("Runs scored in last 5 overs", min_value=0, max_value=150, value=40)
    submitted = st.form_submit_button("Predict final score", type="primary", use_container_width=True)

if submitted:
    balls_in_current_over = round((overs - int(overs)) * 10)
    if balls_in_current_over > 5:
        st.warning("Cricket overs use ball notation from .0 to .5. For example, enter 10.4 for 10 overs and 4 balls.")
    else:
        balls_bowled = min(120, int(overs) * 6 + balls_in_current_over)
        if balls_bowled <= 0:
            st.warning("Enter at least one ball of play.")
        else:
            sample = pd.DataFrame(
                [{
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "city": city,
                    "current_score": current_score,
                    "balls_left": max(0, 120 - balls_bowled),
                    "wicket_left": 10 - wickets_lost,
                    "current_run_rate": current_score * 6 / balls_bowled,
                    "last_five": last_five,
                }],
                columns=FEATURES,
            )
            prediction = max(current_score, round(float(model.predict(sample)[0])))
            st.success(f"Estimated final score: {prediction} runs")
            st.metric("Projected additional runs", max(0, prediction - current_score))
            st.caption("This model is trained on historical T20I data and does not account for live pitch, weather, player form or real-time match conditions.")
