"""Generate synthetic workforce-operations data with 5 planted problems.

Run from the project root:  python data/generate_data.py
Writes 4 CSV files and answer_sheet.json into the data/ folder.
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
AS_OF = pd.Timestamp(date.today())
OUT = Path(__file__).parent
rng = np.random.default_rng(SEED)

TEAMS = ["Analytics", "Platform", "Cloud", "Cybersecurity", "Testing", "Delivery"]
TEAM_W = [0.18, 0.17, 0.17, 0.14, 0.17, 0.17]
LOCATIONS = ["Mumbai", "Pune", "Bengaluru", "Hyderabad", "Chennai", "Gurugram"]
SPIKE_TEAM, SLOW_LOCATION, STALLED_TEAM = "Platform", "Pune", "Analytics"


def rand_dates(start, end, n):
    """n random dates between start and end (Timestamps)."""
    span = (end - start).days
    return start + pd.to_timedelta(rng.integers(0, span + 1, n), unit="D")


def days(n):
    return pd.to_timedelta(n, unit="D")


# ---------------- employees ----------------
n_emp = 3000
emp = pd.DataFrame({
    "emp_id": [f"E{i:05d}" for i in range(1, n_emp + 1)],
    "team": rng.choice(TEAMS, n_emp, p=TEAM_W),
    "location": rng.choice(LOCATIONS, n_emp),
    "join_date": rand_dates(AS_OF - days(1460), AS_OF - days(30), n_emp),
    "exit_date": pd.NaT,
    "exit_reason": None,
})

# Normal attrition: about 14% of people leave at some point after 90 days of service
leavers = rng.random(n_emp) < 0.14
for i in np.where(leavers)[0]:
    first, last = emp.at[i, "join_date"] + days(90), AS_OF - days(1)
    if first < last:
        emp.at[i, "exit_date"] = rand_dates(first, last, 1)[0]
        emp.at[i, "exit_reason"] = rng.choice(
            ["Better offer", "Relocation", "Higher studies", "Personal reasons", "Compensation"])

# PROBLEM 1: attrition spike in one team over two months
win_start, win_end = AS_OF - days(120), AS_OF - days(60)
pool = emp[(emp.team == SPIKE_TEAM) & emp.exit_date.isna() & (emp.join_date < win_start - days(120))]
chosen = pool.sample(min(55, len(pool)), random_state=SEED).index
emp.loc[chosen, "exit_date"] = rand_dates(win_start, win_end, len(chosen))
emp.loc[chosen, "exit_reason"] = rng.choice(["Better offer", "Compensation"], len(chosen))

clean_emp = emp.copy()  # used for onboarding before data-quality problems are added

# ---------------- onboarding ----------------
recent = clean_emp[clean_emp.join_date >= AS_OF - days(365)]
slow = (recent.location == SLOW_LOCATION).to_numpy()
duration = np.where(slow, rng.integers(25, 41, len(recent)), rng.integers(7, 15, len(recent)))  # PROBLEM 3
done = recent.join_date.to_numpy() + pd.to_timedelta(duration, unit="D").to_numpy()
finished = done <= AS_OF.to_datetime64()
steps = np.where(slow,
                 rng.choice(["Access approval", "Background verification"], len(recent)),
                 rng.choice(["Laptop provisioning", "Access approval", "Training enrollment"], len(recent)))
onb = pd.DataFrame({
    "emp_id": recent.emp_id.to_numpy(),
    "start_date": recent.join_date.to_numpy(),
    "completed_date": pd.Series(done).where(finished),
    "pending_step": np.where(finished, None, steps),
})

# ---------------- positions ----------------
n_pos = 800
opened = rand_dates(AS_OF - days(365), AS_OF, n_pos)
fill = opened + days(rng.integers(10, 56, n_pos))
is_open = fill > AS_OF  # only recently opened positions stay open
pos = pd.DataFrame({
    "req_id": [f"R{i:05d}" for i in range(1, n_pos + 1)],
    "team": rng.choice(TEAMS, n_pos, p=TEAM_W),
    "opened_date": opened,
    "filled_date": fill.where(~is_open),
    "status": np.where(is_open, "Open", "Filled"),
})
# PROBLEM 4: positions open for more than 60 days, mostly in one team
stalled = pd.DataFrame({
    "req_id": [f"R{i:05d}" for i in range(n_pos + 1, n_pos + 51)],
    "team": [STALLED_TEAM] * 45 + list(rng.choice([t for t in TEAMS if t != STALLED_TEAM], 5)),
    "opened_date": list(rand_dates(AS_OF - days(200), AS_OF - days(61), 45))
                   + list(rand_dates(AS_OF - days(90), AS_OF - days(61), 5)),
    "filled_date": pd.NaT,
    "status": "Open",
})
pos = pd.concat([pos, stalled], ignore_index=True)

# ---------------- purchase orders ----------------
n_po = 700
raised = rand_dates(AS_OF - days(540), AS_OF - days(10), n_po)
expiry = raised + days(rng.integers(180, 366, n_po))
status = np.where(expiry < AS_OF, rng.choice(["Closed", "Expired"], n_po, p=[0.75, 0.25]),
                  np.where(expiry <= AS_OF + days(30), "Renewed", "Active"))
po = pd.DataFrame({
    "po_id": [f"PO{i:05d}" for i in range(1, n_po + 1)],
    "team": rng.choice(TEAMS, n_po, p=TEAM_W),
    "amount": np.round(rng.lognormal(12.5, 0.6, n_po), -2),
    "raised_date": raised,
    "expiry_date": expiry,
    "status": status,
})
# PROBLEM 2: active purchase orders expiring within 30 days and not renewed
risky = pd.DataFrame({
    "po_id": [f"PO{i:05d}" for i in range(n_po + 1, n_po + 26)],
    "team": rng.choice(TEAMS, 25, p=TEAM_W),
    "amount": np.round(rng.lognormal(13.0, 0.5, 25), -2),
    "raised_date": rand_dates(AS_OF - days(350), AS_OF - days(180), 25),
    "expiry_date": rand_dates(AS_OF + days(3), AS_OF + days(28), 25),
    "status": "Active",
})
po = pd.concat([po, risky], ignore_index=True)

# PROBLEM 5: duplicate and missing records (employees table)
emp.loc[emp.sample(frac=0.02, random_state=SEED).index, "location"] = None
emp = pd.concat([emp, emp.sample(40, random_state=SEED)], ignore_index=True)
emp = emp.sample(frac=1, random_state=SEED).reset_index(drop=True)

# ---------------- save ----------------
for name, df in {"employees": emp, "positions": pos, "onboarding": onb, "purchase_orders": po}.items():
    df.to_csv(OUT / f"{name}.csv", index=False)

# ---------------- answer sheet (the ground truth to test against) ----------------
exits = clean_emp.dropna(subset=["exit_date"])
in_win = exits[(exits.exit_date >= win_start) & (exits.exit_date <= win_end)]
onb_days = (pd.to_datetime(onb.completed_date) - pd.to_datetime(onb.start_date)).dt.days
onb_loc = onb.assign(days=onb_days).merge(clean_emp[["emp_id", "location"]], on="emp_id")
old_open = pos[(pos.status == "Open") & (pos.opened_date < AS_OF - days(60))]
answer = {
    "as_of_date": str(AS_OF.date()),
    "1_attrition_spike": {"team": SPIKE_TEAM, "window": [str(win_start.date()), str(win_end.date())],
                          "exits_in_window_by_team": in_win.team.value_counts().to_dict()},
    "2_pos_expiring_not_renewed": int(((po.status == "Active") & (po.expiry_date <= AS_OF + days(30))).sum()),
    "3_avg_onboarding_days_by_location": onb_loc.groupby("location")["days"].mean().round(1).to_dict(),
    "4_open_over_60_days_by_team": old_open.team.value_counts().to_dict(),
    "5_data_quality": {"duplicate_employee_rows": int(emp.duplicated().sum()),
                       "missing_location": int(emp.location.isna().sum())},
}
(OUT / "answer_sheet.json").write_text(json.dumps(answer, indent=2))

print({k: len(v) for k, v in {"employees": emp, "positions": pos, "onboarding": onb, "purchase_orders": po}.items()})
print(json.dumps(answer, indent=2))