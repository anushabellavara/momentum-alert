# Momentum: catch the day a strong habit breaks

MGT 8040 Data Mining, Group 7 (Georgia State University, Fall 2026).

Momentum checks tonight whether tomorrow is likely to be a **coasting day**: a day after a strong week when exercise quietly collapses. If tomorrow is in the riskiest 20% of days, it finds a free 20-minute gap in your calendar and books it only if you approve.

## Pages
- **Tonight's check**: set yesterday's exercise and steps, the date, holiday and season. See tomorrow's risk with plain-language reasons. Optionally load your calendar (.ics); approving downloads a calendar event.
- **Replay a real week**: a real week from May 2023, night by night, showing when Momentum would have alerted.
- **Dashboard**: exercise over time, personas, when coasting days happen, and how the alert did on held-out test days.

## Run it
    pip install -r requirements.txt
    streamlit run app.py

## How it works
- Data: 1,042 real Apple Watch days (daily totals only: exercise minutes, steps, stand hours). A day counts only if the watch was worn (6+ stand hours).
- Personas (A6): K-Means (K = 4) on the residual of a flat linear model, grad-school context and past-week exercise.
- Model (A7): logistic regression on five night-before features (yesterday's exercise and steps, weekend, holiday week, January to March), none of which built the personas. 80/20 stratified split, seed 42. Test AUC 0.73. A tuned Random Forest did not beat it.
- Alert line: the riskiest 20% of training days (about 31% risk).

## Limits
Built on one person's data, so the risk score is an illustration for anyone else. The calendar only changes the suggested slots. Nothing is saved or uploaded; event names are never shown.

## Files
- `app.py`: the app
- `data/Momentum_Dashboard_Data.csv`: the 1,042 real days with personas, risk scores and alert outcomes
- `sample_calendar.ics`: a sample weekly class schedule
- `.streamlit/config.toml`: colours
