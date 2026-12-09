# T20 Cricket Score Predictor

A Streamlit demo that estimates a first-innings T20 score from the current match situation using the repository's historical ball-by-ball dataset.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Keep `t20i_info.csv` in the repository root beside `app.py`. The app trains its model from this file on first launch and caches it for the session.

## Inputs

- Batting and bowling teams
- City
- Current score, overs completed and wickets lost
- Runs scored in the last five overs

## Limitations

This is an educational historical-data model, not a live-score service. It does not account for current pitch conditions, weather, player availability or live match events. Predictions are estimates, not guaranteed outcomes.
