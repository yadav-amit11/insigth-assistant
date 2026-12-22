"""Phase 2: data quality checks and statistics.
Python calculates everything here; the LLM only explains the result later.
Try it:  python -m src.profiler
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
DAY = pd.Timedelta(days=1)


def read_csv(path):
    df = pd.read_csv(path)
    for col in df.columns:
        if "date" in col.lower():
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def load_tables(folder=DATA):
    """Return ({table_name: DataFrame}, as_of_date). Uses the as-of date saved with the data."""
    folder = Path(folder)
    tables = {p.stem: read_csv(p) for p in sorted(folder.glob("*.csv"))}
    sheet = folder / "answer_sheet.json"
    as_of = json.loads(sheet.read_text())["as_of_date"] if sheet.exists() else None
    return tables, pd.Timestamp(as_of or date.today())


# ---------- generic checks: work on any table ----------
def profile_table(df):
    n = len(df)
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    miss = df.isna().sum()
    info = {
        "rows": n,
        "columns": list(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        # empty non-date cells; columns that are mostly empty are optional fields, not errors
        "missing_values": {c: int(miss[c]) for c in df.columns if c not in dates and 0 < miss[c] <= n / 2},
        "mostly_empty_columns": [c for c in df.columns if c not in dates and miss[c] > n / 2],
        # an empty date often just means "has not happened yet"
        "empty_dates": {c: int(miss[c]) for c in dates if miss[c]},
        "date_ranges": {c: [str(df[c].min().date()), str(df[c].max().date())] for c in dates if df[c].notna().any()},
        "outliers": {},
    }
    for c in df.select_dtypes("number").columns:  # IQR method
        q1, q3 = df[c].quantile([0.25, 0.75])
        fence = 1.5 * (q3 - q1)
        count = int(((df[c] < q1 - fence) | (df[c] > q3 + fence)).sum())
        if count:
            info["outliers"][c] = {"count": count, "max": float(df[c].max())}
    return info


def month_on_month(counts):
    pct = (counts.pct_change() * 100).round(1)
    return {str(k): {"value": int(v), "change_pct": None if pd.isna(pct[k]) else float(pct[k])}
            for k, v in counts.items()}


# ---------- business measures: run only if the expected tables and columns exist ----------
def has(t, name, *cols):
    return name in t and all(c in t[name].columns for c in cols)


def workforce_measures(t, as_of):
    m = {}

    if has(t, "employees", "emp_id", "team", "join_date", "exit_date"):
        emp = t["employees"].drop_duplicates()
        start = as_of - 180 * DAY
        exits = emp[emp.exit_date.between(start, as_of)]
        base = emp[(emp.join_date <= start) & (emp.exit_date.isna() | (emp.exit_date > start))]
        rate = (exits.groupby("team").size() / base.groupby("team").size() * 100).fillna(0).round(1)
        flagged = rate[rate >= 2 * rate.median()].index.tolist()
        # monthly view uses the last 6 complete months
        this_month = as_of.to_period("M").to_timestamp()
        window = emp[(emp.exit_date >= this_month - pd.DateOffset(months=6)) & (emp.exit_date < this_month)]
        by_month = window.groupby(window.exit_date.dt.to_period("M")).size()
        m["attrition"] = {
            "rate_pct_last_180_days_by_team": rate.sort_values(ascending=False).to_dict(),
            "flagged_teams": flagged,
            "monthly_exits_all_teams": month_on_month(by_month),
            "monthly_exits_flagged_teams": {
                team: {str(k): int(v) for k, v in
                       window[window.team == team].groupby(window.exit_date.dt.to_period("M")).size().items()}
                for team in flagged},
        }

    if has(t, "positions", "team", "opened_date", "filled_date", "status"):
        p = t["positions"].drop_duplicates()
        filled = p.dropna(subset=["filled_date"])
        days_to_fill = (filled.filled_date - filled.opened_date).dt.days
        old_open = p[(p.status == "Open") & (p.opened_date < as_of - 60 * DAY)]
        m["positions"] = {
            "open_total": int((p.status == "Open").sum()),
            "avg_days_to_fill_by_team": days_to_fill.groupby(filled.team).mean().round(1).to_dict(),
            "open_over_60_days_by_team": old_open.groupby("team").size().sort_values(ascending=False).to_dict(),
        }

    if has(t, "onboarding", "emp_id", "start_date", "completed_date") and has(t, "employees", "emp_id", "location"):
        loc = t["employees"].drop_duplicates("emp_id")[["emp_id", "location"]]
        o = t["onboarding"].merge(loc, on="emp_id", how="left")
        o["location"] = o.location.fillna("Unknown")
        o["days"] = (o.completed_date - o.start_date).dt.days
        avg = o.groupby("location").days.mean().round(1).sort_values(ascending=False)
        m["onboarding"] = {
            "avg_days_by_location": avg.to_dict(),
            "slow_locations": avg[avg >= 2 * avg.median()].index.tolist(),
            "not_completed_by_location": o[o.completed_date.isna()].groupby("location").size()
                                          .sort_values(ascending=False).to_dict(),
        }

    if has(t, "purchase_orders", "team", "amount", "expiry_date", "status"):
        po = t["purchase_orders"].drop_duplicates()
        risky = po[(po.status == "Active") & po.expiry_date.between(as_of, as_of + 30 * DAY)]
        m["purchase_orders"] = {
            "expiring_in_30_days_not_renewed": len(risky),
            "amount_at_risk": float(risky.amount.sum()),
            "by_team": risky.groupby("team").size().sort_values(ascending=False).to_dict(),
            "status_counts": po.status.value_counts().to_dict(),
        }
    return m


def build_summary(tables, as_of):
    return {
        "as_of_date": str(as_of.date()),
        "tables": {name: profile_table(df) for name, df in tables.items()},
        "measures": workforce_measures(tables, as_of),
    }


def to_json(summary, pretty=False):
    """Compact JSON is what goes to the LLM (fewer tokens); pretty is for reading."""
    return json.dumps(summary, indent=1 if pretty else None, separators=(",", ":"),
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    tables, as_of = load_tables()
    summary = build_summary(tables, as_of)
    print(to_json(summary, pretty=True))
    print(f"\nCompact size sent to the LLM: {len(to_json(summary))} characters")
    