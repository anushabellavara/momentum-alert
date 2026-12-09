# Momentum: catch the day a strong habit breaks

**Live app:** [momentum-alert.streamlit.app](https://momentum-alert.streamlit.app) ·

MGT 8040 Data Mining, Group 7, Georgia State University, Fall 2026

**Team:** Anusha Bellavara Mallikarjuna · Kriday Kallalathil · Janvee Mavani

Most fitness apps celebrate your streak. None warn you the night before you break it. Momentum checks tonight whether tomorrow is likely to be a 

**coasting day** (a day after a strong week when exercise quietly collapses). On a risky day, it finds a free 20-minute slot in your calendar and books it only if you approve.

## Key results (1,042 real Apple Watch days)
| What | Result |
|---|---|
| The cliff | Before grad school, a strong week meant 38 min the next day vs 12 after a lazy week; during grad school, 24 vs 21. Interaction β₃ = −0.49 (exploratory). |
| Method check | On 1,000 synthetic days with the cliff planted, the method recovered β₃ = −0.52. |
| Personas | K-Means (K = 4): All-In Sprinter, Time-Squeezed Grad Student, Stalled Starter, Coasting Regular (target). |
| Early warning | Logistic regression on 5 night-before features: test AUC 0.73 (Random Forest 0.70). Shuffled labels 0.45. Riskiest 10% of nights are 2.4× more likely to be coasting days. |
| The return | Flagging 1 day in 5 catches half of all coasting days (2.5× random). |

**Follow-up:** after instructor feedback, I re-ran the clustering without the primary driver. See [FOLLOWUP.md](FOLLOWUP.md).

## Try the app
- **Tonight's check:** set yesterday's exercise and steps, pick a date, see tomorrow's risk with plain-language reasons. Optionally upload a calendar (.ics); approving downloads a calendar event.
- **Sample calendars:** download a working-mom or IT-professional schedule from the app to test the slot finder.
- **Replay a real week:** a real week from May 2023, night by night.
- **Dashboard:** exercise over time, personas, and how the alert did on held-out test days.

## Run it locally
    pip install -r requirements.txt
    streamlit run app.py

## How it works
- **Data:** 1,042 real Apple Watch days (daily totals only: exercise minutes, steps, stand hours). A day counts only if the watch was worn (6+ stand hours).
- **Personas (A6):** K-Means (K = 4) on the residual of a flat linear model, grad-school context and past-week exercise.
- **Model (A7):** logistic regression on five night-before features (yesterday's exercise and steps, weekend, holiday week, January to March), none of which built the personas. 80/20 stratified split, seed 42.
- **Alert line:** the riskiest 20% of training days (about 31% risk).

## Limits
Built on one person's data, so the risk score is an illustration for anyone else; a pilot with real members is the next test. The calendar only shapes the suggested slots: it is read during the session, never stored, and event names are never shown.

## Files
- `app.py`: the app
- `data/Momentum_Dashboard_Data.csv`: the 1,042 real days with personas, risk scores and alert outcomes
- `Sample_Working_Mom_Calendar.ics`, `Sample_IT_Professional_Calendar.ics`, `sample_calendar.ics`: sample schedules
- `FOLLOWUP.md`, `followup_shortfall.png`: follow-up analysis
