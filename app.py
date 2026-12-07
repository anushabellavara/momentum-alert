"""Momentum: catch the day a strong habit breaks.

MGT 8040 Data Mining, Group 7. Run with:  streamlit run app.py
"""
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Momentum", page_icon="📈", layout="wide")

TEAL, ORANGE, RED, GREEN, GREY = "#0F4C5C", "#E07A2E", "#B23A48", "#5B8E7D", "#8AA1A8"
FEATURES = ["exercise_yesterday", "steps_yesterday_k", "weekend", "holiday_week", "jan_to_mar"]
PERSONAS = ["The Stalled Starter", "The Coasting Regular", "The All-In Sprinter", "The Time-Squeezed Grad Student"]
PERSONA_COLORS = [ORANGE, RED, GREEN, GREY]
# Share of past workouts that reached 30 minutes, by start hour (from the earlier Momentum history)
HOUR_HIT = {5: (38, 1.0), 6: (24, 1.0), 7: (19, .947), 8: (57, .877), 9: (92, .902), 10: (48, .979),
            11: (7, .429), 12: (12, .667), 13: (9, 1.0), 14: (4, .75), 16: (4, .75), 17: (26, .692),
            18: (58, .655), 19: (32, .531), 20: (8, .375)}
LOCAL_TZ = ZoneInfo("America/New_York")  # GSU class time zone
PREF_WINDOWS = {"In the morning": (6, 10), "Around midday": (11, 14), "In the evening": (17, 21)}


# ---------------------------------------------------------------- data and model
@st.cache_data
def load_data():
    d = pd.read_csv("data/Momentum_Dashboard_Data.csv", parse_dates=["date"])
    return d


@st.cache_resource
def train_model(d):
    """Same model as A7: 80/20 stratified split, seed 42, logistic regression on leading features."""
    X_tr, X_te, y_tr, y_te = train_test_split(d[FEATURES], d["coasting_day"], test_size=0.2,
                                              stratify=d["coasting_day"], random_state=42)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    cut = float(np.quantile(m.predict_proba(X_tr)[:, 1], 0.8))  # riskiest 20% of training days
    auc = roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])
    return m, cut, auc


def risk(model, row):
    x = pd.DataFrame([row])[FEATURES]
    p = model.predict_proba(x)[0, 1]
    sc, lr = model[0], model[1]
    contrib = lr.coef_[0] * (x.values[0] - sc.mean_) / sc.scale_
    return p, contrib


def reasons(row, contrib, d):
    avg_ex, avg_steps = d["exercise_yesterday"].mean(), d["steps_yesterday_k"].mean()
    text = {
        "exercise_yesterday": (f"Big day yesterday ({row['exercise_yesterday']:.0f} min). The day after a hard effort is when streaks break."
                               if row["exercise_yesterday"] > avg_ex else f"Light day yesterday ({row['exercise_yesterday']:.0f} min), so less risk of coasting."),
        "steps_yesterday_k": (f"Lots of steps yesterday ({row['steps_yesterday_k']:.1f}k)." if row["steps_yesterday_k"] > avg_steps
                              else f"Fewer steps yesterday ({row['steps_yesterday_k']:.1f}k)."),
        "weekend": "Tomorrow is a weekend day, when routines slip." if row["weekend"] else "Tomorrow is a weekday, with its usual routine.",
        "holiday_week": "It's a holiday week." if row["holiday_week"] else "Not a holiday week.",
        "jan_to_mar": "January to March, a high-effort season." if row["jan_to_mar"] else "Outside January to March.",
    }
    order = np.argsort(-np.abs(contrib))[:3]
    return [("↑" if contrib[i] > 0 else "↓", text[FEATURES[i]]) for i in order]


# ---------------------------------------------------------------- calendar
def sample_busy(day):
    sched = {0: [(7.5, 8.25), (12, 13), (15, 16)], 1: [(7.5, 8.25), (10, 12), (15, 16), (17.5, 21.75)],
             2: [(7.5, 8.25), (15, 16), (17.5, 18.5)], 3: [(7.5, 8.25), (10, 12), (15, 16), (19.25, 21.75)],
             4: [(7.5, 8.25), (15, 16)], 5: [], 6: []}
    return sched[day.weekday()]


def ics_busy(raw, day):
    """Busy blocks (decimal hours) on one day. Event names are never read or shown."""
    import icalendar
    import recurring_ical_events
    cal = icalendar.Calendar.from_ical(raw)
    start = datetime.combine(day, time.min)
    blocks = []
    for ev in recurring_ical_events.of(cal).between(start, start + timedelta(days=1)):
        if str(ev.get("TRANSP", "")).upper() == "TRANSPARENT" or str(ev.get("STATUS", "")).upper() == "CANCELLED":
            continue
        s, e = ev.decoded("DTSTART"), ev.decoded("DTEND") if ev.get("DTEND") else None
        if not isinstance(s, datetime):  # all-day events do not block time
            continue
        if s.tzinfo:  # convert to Eastern time; the cloud server itself runs on UTC
            s = s.astimezone(LOCAL_TZ).replace(tzinfo=None)
        e = (e.astimezone(LOCAL_TZ).replace(tzinfo=None) if e is not None and e.tzinfo else e) or s + timedelta(hours=1)
        a = s.hour + s.minute / 60 if s.date() == day else 0
        b = e.hour + e.minute / 60 if e.date() == day else 24
        blocks.append((a, b))
    return blocks


def free_slots(busy, pref, length=20 / 60, buffer=0.25):
    out = []
    for s in np.arange(6, 20.75, 0.25):
        e = s + length
        if any(s < b + buffer and e > a - buffer for a, b in busy):
            continue
        n, hit = HOUR_HIT.get(int(s), (0, 0.7))
        if pref == "When Group 7's past workouts went best":
            score, why = (n * hit + 10 * 0.75) / (n + 10), f"{hit:.0%} of {n} past workouts at this hour hit 30 min"
        else:
            a, b = PREF_WINDOWS[pref]
            inside = a <= s < b
            score, why = (2 if inside else 0) - abs(s - (a + b) / 2) / 24, "in your preferred time of day" if inside else "closest free time to your preference"
        out.append((score, s, e, why))
    best, seen = [], set()
    for score, s, e, why in sorted(out, key=lambda t: (-t[0], t[1])):
        if int(s) not in seen:
            seen.add(int(s))
            best.append((s, e, why))
        if len(best) == 3:
            break
    return best


def fmt(h):
    return (datetime.min + timedelta(hours=h)).strftime("%-I:%M %p")


def ics_event(day, s, e, kind="20-minute workout"):
    st_ = datetime.combine(day, time.min) + timedelta(hours=s)
    en = datetime.combine(day, time.min) + timedelta(hours=e)
    f = "%Y%m%dT%H%M%S"
    return ("BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//Momentum//EN\r\nBEGIN:VEVENT\r\n"
            f"UID:{st_.strftime(f)}@momentum\r\nDTSTAMP:{datetime.now().strftime(f)}\r\n"
            f"DTSTART:{st_.strftime(f)}\r\nDTEND:{en.strftime(f)}\r\nSUMMARY:{kind} (Momentum)\r\n"
            "END:VEVENT\r\nEND:VCALENDAR\r\n")


# ---------------------------------------------------------------- pages
d = load_data()
model, cut, auc = train_model(d)

st.sidebar.title("Momentum")
st.sidebar.caption("Catch the day a strong habit breaks. MGT 8040, Group 7.")
page = st.sidebar.radio("Page", ["Tonight's check", "Replay a real week", "Dashboard"])
st.sidebar.markdown(f"**Model:** logistic regression on 5 night-before features  \n"
                    f"**Test AUC:** {auc:.2f}  \n**Alert line:** {cut:.0%} risk (riskiest 20% of days)")

if page == "Tonight's check":
    st.title("Tonight's check")
    st.info("**Try it in 3 steps**  \n"
            "**1.** Move the sliders to match yesterday: your exercise minutes and steps.  \n"
            "**2.** Pick the day to plan for. Optional: upload your calendar (.ics) to get slots around your schedule.  \n"
            "**3.** See tomorrow's risk. If it's high, pick a slot and tap **Approve** to add it to your calendar.  \n"
            "No calendar? Download a sample below and upload it, or skip it and a built-in schedule is used. "
            "Use the menu (top left) for the **Replay** and **Dashboard** pages.")
    import os
    samples = [("Sample: working mom", "Sample_Working_Mom_Calendar.ics", "Mornings free Mon/Wed, evenings Tue/Thu, packed Friday"),
               ("Sample: IT professional", "Sample_IT_Professional_Calendar.ics", "Office Tue-Thu with a commute, cricket on Saturday")]
    cols = st.columns(len(samples))
    for col, (label, fname, desc) in zip(cols, samples):
        if os.path.exists(fname):
            with open(fname, "rb") as fh:
                col.download_button(f"Download {label.split(': ')[1]} calendar", fh.read(), file_name=fname, mime="text/calendar")
            col.caption(desc + ". Made-up data.")
    st.caption("Only facts known tonight. Nothing about tomorrow itself.")
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        ex = st.slider("Yesterday's exercise (minutes)", 0, 150, 85)
        steps = st.slider("Yesterday's steps (thousands)", 2.0, 32.0, 24.0, 0.5)
        tomorrow = date.today() + timedelta(days=1)
        plan = st.date_input("Plan for", tomorrow)
        md = (plan.month, plan.day)
        is_hol = (11, 20) <= md <= (12, 1) or md >= (12, 20) or md <= (1, 2)  # Thanksgiving and winter break, as in the data
        hol = st.checkbox("Holiday week", value=is_hol, key=f"hol_{plan}", help="Ticked automatically for Thanksgiving week and Dec 20 to Jan 2.")
        jm = st.checkbox("January to March", value=plan.month <= 3, key=f"jm_{plan}")
        st.divider()
        up = st.file_uploader("Your calendar (.ics), optional", type="ics",
                              help="Google Calendar: Settings > Import & export > Export (unzip it). Apple: File > Export. Outlook: Save Calendar.")
        st.caption("Read only in this session: nothing is saved, and event names are never shown.")
        pref = st.selectbox("I like to work out", ["When Group 7's past workouts went best", *PREF_WINDOWS])
    def busy_on(day_):
        return ics_busy(up.getvalue(), day_) if up else sample_busy(day_)

    row = {"exercise_yesterday": ex, "steps_yesterday_k": steps, "weekend": int(plan.weekday() >= 5),
           "holiday_week": int(hol), "jan_to_mar": int(jm)}
    p, contrib = risk(model, row)
    flag = p >= cut
    with right:
        c1, c2 = st.columns(2)
        c1.metric("Chance tomorrow is a coasting day", f"{p:.0%}", f"{p - d['coasting_day'].mean():+.0%} vs a typical night",
                  delta_color="inverse")
        c2.metric("Alert line", f"{cut:.0%}", "Alert" if flag else "No alert", delta_color="off")
        st.progress(min(p, 1.0))
        for arrow, txt in reasons(row, contrib, d):
            st.markdown(f"**{arrow}** {txt}")
        st.divider()
        if not flag:
            st.success("No alert tonight. Tomorrow looks like an ordinary day, so Momentum stays quiet.")
        else:
            try:
                busy = ics_busy(up.getvalue(), plan) if up else sample_busy(plan)
                src = "your calendar" if up else "the sample class schedule"
            except Exception:
                busy, src = sample_busy(plan), "the sample class schedule (your file could not be read)"
            st.subheader(f"Keep the streak alive on {plan:%A}")
            slots = free_slots(busy, pref)
            options, note = [], ""
            if slots:
                note = f"Free 20-minute gaps in {src}, with a 15-minute buffer around every event."
                options = [(plan, s_, e_, why, "20-minute workout") for s_, e_, why in slots]
            else:
                st.warning(f"{plan:%A} is fully booked in {src}: no free 20-minute gap.")
                quick = free_slots(busy, pref, length=10 / 60, buffer=5 / 60)
                if quick:
                    s_, e_, _ = quick[0]
                    options.append((plan, s_, e_, "a short walk still counts toward the streak", "10-minute walk"))
                for k in range(1, 7):
                    nd = plan + timedelta(days=k)
                    try:
                        nb = busy_on(nd)
                    except Exception:
                        nb = sample_busy(nd)
                    nxt = free_slots(nb, pref)
                    if nxt:
                        s_, e_, why = nxt[0]
                        options.append((nd, s_, e_, why, "20-minute workout"))
                        break
                note = "Here are the best next options."
                if not options:
                    st.info("No free time found in the next week. Momentum will try again tomorrow night.")
            if options:
                st.caption(note)
                pick = st.radio("Choose a slot", range(len(options)),
                                format_func=lambda i: f"{options[i][4]}: {options[i][0]:%a %b %-d}, {fmt(options[i][1])} to {fmt(options[i][2])}  ·  {options[i][3]}")
                day_, s, e, _, kind = options[pick]
                st.download_button("Approve and add to my calendar", ics_event(day_, s, e, kind),
                                   file_name="momentum_workout.ics", mime="text/calendar", type="primary")
                st.caption("Nothing is booked unless you approve. The file opens in Google, Apple or Outlook calendar.")
        if up:
            st.divider()
            st.subheader("Your week at a glance")
            st.caption("Busy times only, from your calendar. Event names are never read or shown. Teal = best free 20-minute slot each day.")
            rows, picks = [], []
            for k in range(7):
                dd = plan + timedelta(days=k)
                try:
                    bl = busy_on(dd)
                except Exception:
                    bl = []
                lab = dd.strftime("%a %b %-d")
                rows += [{"day": lab, "start": a, "end": b} for a, b in bl]
                fs = free_slots(bl, pref)
                if fs:
                    picks.append({"day": lab, "start": fs[0][0], "end": fs[0][1]})
            order = [(plan + timedelta(days=k)).strftime("%a %b %-d") for k in range(7)]
            y = alt.Y("day:N", sort=order, title=None)
            x = alt.X("start:Q", title="Hour of day", scale=alt.Scale(domain=[5, 22]), axis=alt.Axis(values=list(range(5, 23, 2))))
            busy_c = alt.Chart(pd.DataFrame(rows or [{"day": order[0], "start": 5, "end": 5}])).mark_bar(color="#C9DCDF", cornerRadius=3).encode(y=y, x=x, x2="end:Q")
            chart = busy_c
            if picks:
                chart = busy_c + alt.Chart(pd.DataFrame(picks)).mark_bar(color=TEAL, cornerRadius=3).encode(y=y, x=x, x2="end:Q")
            st.altair_chart(chart.properties(height=260), use_container_width=True)

elif page == "Replay a real week":
    st.title("A real week, replayed night by night")
    wk = d[(d["date"] >= "2023-05-16") & (d["date"] <= "2023-05-21")].copy()
    wk["risk"] = model.predict_proba(wk[FEATURES])[:, 1]
    wk["day"] = wk["date"].dt.strftime("%a")
    step = st.slider("Nights revealed", 0, len(wk), len(wk))
    show = wk.copy()
    show["shown_min"] = np.where(np.arange(len(wk)) < step, show["exercise_min"], np.nan)
    show["result"] = np.where(show["coasting_day"] == 1, "Coasting day", "Exercise that day")
    bars = alt.Chart(show).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("day:N", sort=list(wk["day"]), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("shown_min:Q", title="Exercise minutes", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("result:N", scale=alt.Scale(domain=["Exercise that day", "Coasting day"], range=[TEAL, RED]), legend=alt.Legend(orient="top", title=None)))
    labels = alt.Chart(show).mark_text(dy=-8, fontWeight="bold").encode(x=alt.X("day:N", sort=list(wk["day"])), y="shown_min:Q", text=alt.Text("shown_min:Q", format=".0f"))
    st.altair_chart(bars + labels, use_container_width=True)
    t = wk[["day", "risk", "exercise_min", "coasting_day"]].assign(
        **{"Risk the night before": lambda x: x["risk"].map("{:.0%}".format),
           "Alert?": lambda x: np.where(x["risk"] >= cut, "Yes", "No"),
           "What happened": lambda x: np.where(x["coasting_day"] == 1, "Streak broke", "Worked out"),
           "Minutes": lambda x: x["exercise_min"].astype(int)})
    st.dataframe(t[["day", "Risk the night before", "Alert?", "Minutes", "What happened"]].iloc[:max(step, 1)],
                 hide_index=True, use_container_width=True)
    st.info("Real days from May 2023. Momentum alerted on three nights: two weren't needed (a strong day followed anyway), "
            "and one came the night before the streak broke, the highest risk of the week. This is one example week: "
            "overall, flagging the riskiest 1 in 5 days caught about half of coasting days on held-out data.")

else:
    st.title("Dashboard")
    period = st.segmented_control("Period", ["All days", "Before grad school", "During grad school"], default="All days")
    v = d if period in (None, "All days") else d[d["period"] == period]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Real days", f"{len(v):,}")
    k2.metric("Average exercise", f"{v['exercise_min'].mean():.0f} min/day")
    k3.metric("Lost days (under 10 min)", f"{v['lost_day'].mean():.0%}")
    k4.metric("Coasting days", f"{v['coasting_day'].mean():.0%}")

    wkly = v.set_index("date")["exercise_min"].resample("MS").mean().dropna().reset_index()
    line = alt.Chart(wkly).mark_line(color=TEAL, strokeWidth=2.5, point=alt.OverlayMarkDef(color=TEAL)).encode(
        x=alt.X("date:T", title=None), y=alt.Y("exercise_min:Q", title="Monthly average minutes"))
    rule = alt.Chart(pd.DataFrame({"date": [pd.Timestamp("2025-08-25")], "label": ["Grad school starts"]})).mark_rule(
        color=ORANGE, strokeDash=[4, 3]).encode(x="date:T")
    rtext = alt.Chart(pd.DataFrame({"date": [pd.Timestamp("2025-08-25")], "label": ["Grad school starts"]})).mark_text(
        align="left", dx=4, dy=-90, color=ORANGE).encode(x="date:T", text="label")
    st.subheader("Exercise over time")
    st.altair_chart(line + rule + rtext, use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.subheader("Personas")
        pc = v.groupby("Persona").agg(days=("date", "size"), avg_min=("exercise_min", "mean"),
                                      residual=("Baseline_Residual", "mean")).reindex(PERSONAS).dropna().reset_index()
        st.altair_chart(alt.Chart(pc).mark_bar().encode(
            y=alt.Y("Persona:N", sort=PERSONAS, title=None, axis=alt.Axis(labelLimit=260)), x=alt.X("days:Q", title="Days"),
            color=alt.Color("Persona:N", scale=alt.Scale(domain=PERSONAS, range=PERSONA_COLORS), legend=None),
            tooltip=["Persona", "days", alt.Tooltip("avg_min:Q", format=".0f", title="Avg minutes"),
                     alt.Tooltip("residual:Q", format=".1f", title="Flat-model error")]), use_container_width=True)
    with b:
        st.subheader("When coasting days happen")
        wd = v.groupby(["weekday_num", "weekday"])["coasting_day"].mean().reset_index()
        st.altair_chart(alt.Chart(wd).mark_bar(color=RED).encode(
            x=alt.X("weekday:N", sort=list(wd.sort_values("weekday_num")["weekday"]), title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("coasting_day:Q", title="Share of days", axis=alt.Axis(format="%"))), use_container_width=True)

    st.subheader("How the alert did on held-out test days")
    tst = v[v["split"] == "Test"]
    oc = tst["outcome"].value_counts().reindex(["Caught", "Missed", "False alarm", "Correctly quiet"]).fillna(0).reset_index()
    oc.columns = ["outcome", "days"]
    c, e = st.columns([1, 1])
    c.altair_chart(alt.Chart(oc).mark_arc(innerRadius=60).encode(
        theta="days:Q", color=alt.Color("outcome:N", scale=alt.Scale(domain=list(oc["outcome"]), range=[GREEN, RED, ORANGE, GREY]),
                                        legend=alt.Legend(title=None)), tooltip=["outcome", "days"]), use_container_width=True)
    e.markdown(f"**{int(oc.loc[0, 'days'])}** coasting days caught, **{int(oc.loc[1, 'days'])}** missed, "
               f"**{int(oc.loc[2, 'days'])}** false alarms, **{int(oc.loc[3, 'days'])}** correctly quiet "
               f"(test days only, alert line {cut:.0%}).")
    e.caption("Test days only, so the model is judged on days it never saw. A false alarm costs one reminder; "
              "a missed coasting day costs the streak.")
