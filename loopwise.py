"""LoopWise: ward-wise waste forecast and circular action planner.
Run:  pip install streamlit pandas numpy scikit-learn
      streamlit run app.py
All data, costs and prices below are SIMULATED for demonstration."""
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# name: (population, wet share, dry share)
WARDS = {"Market": (40000, .65, .22), "Office area": (25000, .35, .50),
         "Old town": (55000, .55, .28), "New suburb": (30000, .50, .35)}
FEATURES = ["ward_id", "population", "month", "weekday", "temp", "rain", "festival"]
# name: (waste type, cost in lakh rupees, tonnes/day it can handle)
COMPOST = [("No compost unit", "wet", 0, 0), ("Small compost unit", "wet", 4, 3),
           ("Large compost unit", "wet", 9, 8)]
RECYCLE = [("No recycling centre", "dry", 0, 0), ("Recycling centre", "dry", 5, 3),
           ("Recovery facility", "dry", 11, 7)]
CAPTURE = 0.7                        # assumed share of a waste type people segregate
VALUE = {"wet": 1500, "dry": 6000}   # assumed rupees earned per tonne

def make_data(days=730, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2025-01-01", periods=days):
        temp = 28 + 6*np.sin((d.dayofyear-60)/365*2*np.pi) + rng.normal(0, 2)
        rain = int(rng.random() < (.55 if d.month in (6, 7, 8, 9) else .08))
        fest = int(d.month in (10, 11) and rng.random() < .15)
        for i, (ward, (pop, _, _)) in enumerate(WARDS.items()):
            tonnes = pop*0.00045 * (1 + .30*fest + .08*rain + .10*(d.weekday() >= 5))
            rows.append([d, ward, i, pop, d.month, d.weekday(), temp, rain, fest,
                         tonnes*rng.normal(1, .05)])
    return pd.DataFrame(rows, columns=["date", "ward"] + FEATURES[:1] +
                        FEATURES[1:] + ["tonnes"])

def train(df):
    cut = df.date.max() - pd.Timedelta(days=90)   # test on the last 90 days
    old, new = df[df.date <= cut], df[df.date > cut]
    model = HistGradientBoostingRegressor(random_state=1).fit(old[FEATURES], old.tonnes)
    pred = model.predict(new[FEATURES])
    return model, mean_absolute_error(new.tonnes, pred), r2_score(new.tonnes, pred)

def forecast(model, month, weekday, temp, rain, festival):
    X = pd.DataFrame([[i, v[0], month, weekday, temp, rain, festival]
                      for i, v in enumerate(WARDS.values())], columns=FEATURES)
    return dict(zip(WARDS, model.predict(X)))

def optimise(waste, budget):
    """Best actions within budget (lakh): keeps the most tonnes out of landfill."""
    best = {0: (0.0, [])}            # spent -> (tonnes diverted, plan)
    for ward, total in waste.items():
        share = {"wet": WARDS[ward][1], "dry": WARDS[ward][2]}
        new = {}
        for spent, (saved, plan) in best.items():
            for combo in itertools.product(COMPOST, RECYCLE):
                cost = spent + sum(a[2] for a in combo)
                if cost > budget:
                    continue
                got = {kind: min(cap, total*share[kind]*CAPTURE)
                       for _, kind, _, cap in combo}
                gain = saved + sum(got.values())
                if cost not in new or gain > new[cost][0]:
                    row = {"Ward": ward, "Waste (t/day)": round(float(total), 1),
                           "Compost": combo[0][0], "Recycling": combo[1][0],
                           "Cost (lakh)": combo[0][2] + combo[1][2],
                           "Diverted (t/day)": round(float(sum(got.values())), 1),
                           "Loop score": round(float(100*sum(got.values())/total)),
                           "Value (Rs/day)": round(float(sum(VALUE[k]*v for k, v in got.items())))}
                    new[cost] = (gain, plan + [row])
        best = new
    cost = max(best, key=lambda c: (best[c][0], -c))
    return pd.DataFrame(best[cost][1]), cost

def main():
    import streamlit as st
    st.set_page_config(page_title="LoopWise", layout="wide")
    st.title("LoopWise: test before you spend")
    st.caption("Demo with simulated data, costs and prices.")
    df = make_data()
    model, mae, r2 = st.cache_resource(lambda: train(make_data()))()
    s = st.sidebar
    budget = s.slider("Budget (lakh rupees)", 0, 80, 30)
    month = s.slider("Month", 1, 12, 10)
    day = s.selectbox("Day", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    temp = s.slider("Temperature (°C)", 15, 45, 29)
    rain = int(s.checkbox("Rainy day"))
    fest = int(s.checkbox("Festival day"))
    wd = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].index(day)

    today = forecast(model, month, wd, temp, rain, fest)
    normal = forecast(model, month, wd, temp, 0, 0)
    # Plan facilities for an ordinary day, not a one-off festival spike
    plan, spent = optimise(normal, budget)

    st.subheader("Waste forecast (tonnes per day)")
    st.bar_chart(pd.DataFrame({"Ordinary day": normal, "Selected day": today}), stack=False)
    for ward in WARDS:
        rise = 100*(today[ward]/normal[ward] - 1)
        if rise > 5:
            st.warning(f"{ward}: {rise:.0f}% above an ordinary day due to the selected rain or festival.")
    st.subheader(f"Recommended plan: {spent} lakh of {budget} lakh used")
    st.dataframe(plan, hide_index=True)
    a, b = st.columns(2)
    a.metric("Kept out of landfill", f"{plan['Diverted (t/day)'].sum():.1f} t/day")
    b.metric("Estimated recovery value", f"Rs {plan['Value (Rs/day)'].sum():,}/day")
    st.caption(f"Model test on last 90 simulated days: MAE {mae:.2f} t, R² {r2:.2f}")

if __name__ == "__main__":
    main()
