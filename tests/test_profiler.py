import json
import pytest
from src.profiler import DATA, build_summary, load_tables


@pytest.fixture(scope="module")
def result():
    tables, as_of = load_tables()
    truth = json.loads((DATA / "answer_sheet.json").read_text())
    return build_summary(tables, as_of), truth


def test_finds_attrition_spike(result):
    summary, truth = result
    assert truth["1_attrition_spike"]["team"] in summary["measures"]["attrition"]["flagged_teams"]


def test_finds_expiring_purchase_orders(result):
    summary, truth = result
    assert summary["measures"]["purchase_orders"]["expiring_in_30_days_not_renewed"] == truth["2_pos_expiring_not_renewed"]


def test_finds_slow_onboarding_location(result):
    summary, truth = result
    slow = max(truth["3_avg_onboarding_days_by_location"], key=truth["3_avg_onboarding_days_by_location"].get)
    assert slow in summary["measures"]["onboarding"]["slow_locations"]


def test_finds_stalled_positions(result):
    summary, truth = result
    found = summary["measures"]["positions"]["open_over_60_days_by_team"]
    assert found == truth["4_open_over_60_days_by_team"]


def test_finds_duplicates_and_missing_values(result):
    summary, truth = result
    employees = summary["tables"]["employees"]
    assert employees["duplicate_rows"] == truth["5_data_quality"]["duplicate_employee_rows"]
    assert employees["missing_values"]["location"] == truth["5_data_quality"]["missing_location"]