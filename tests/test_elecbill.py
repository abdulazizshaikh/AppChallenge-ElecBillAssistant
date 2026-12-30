import io
import json

import pytest
from PIL import Image

import generate
from elecbill import answer, checks
from elecbill.errors import BillError
from elecbill.facts import derived_figures, evaluate, shift_month, unusual_months
from elecbill.images import prepare_image
from elecbill.llm import make_client
from elecbill.models import BillReading


def make_reading(**changes) -> BillReading:
    level1 = {
        "provider": "KE", "tariff": "A1-R", "sanctioned_load_kw": 3, "bill_month": "2026-07",
        "reading_date": "2026-07-10", "issue_date": "2026-07-12", "due_date": "2026-07-26",
        "previous_reading": 1000, "current_reading": 1151, "units_consumed": 151,
        "charges": [{"type": "energy", "amount": 2900.62}, {"type": "subsidy", "amount": 40}, {"type": "fpa", "amount": 0}],
        "total_charges": 2860.62, "taxes": [{"type": "gst", "amount": 569.62}], "total_taxes": 569.62,
        "current_bill": 3430.24, "arrears": None, "payable_within_due_date": 3430, "payable_after_due_date": 3700,
    }
    other = {
        "is_electricity_bill": True, "multiplying_factor": None, "all_charge_lines_readable": True,
        "all_tax_lines_readable": True, "other_details": [], "consumption_registers": [],
        "history": [{"month": "2025-07", "units": 239, "bill_amount": None, "payment": None}],
    }
    for key, value in changes.items():
        (other if key in other else level1)[key] = value
    return BillReading(level1=level1, **other)


def results(reading):
    return {c.name: c.result for c in checks.run_checks(reading)}


def test_output_follows_level1_rules():
    output = make_reading(due_date="26-07-2026").level1.to_output()
    assert output["due_date"] is None
    assert output["charges"] == [{"type": "energy", "amount": 2900.62}, {"type": "subsidy", "amount": -40}]
    assert '"sanctioned_load_kw": 3,' in json.dumps(output)


def test_clean_bill_is_ready():
    reading = make_reading()
    assert set(results(reading).values()) == {checks.MATCH}
    assert checks.case_status(reading, checks.run_checks(reading)) == checks.READY


def test_one_rupee_is_allowed_but_not_more():
    assert results(make_reading(current_bill=3431.24))["Current bill"] == checks.MATCH
    assert results(make_reading(current_bill=3431.25))["Current bill"] == checks.MISMATCH


def test_multiplying_factor_is_applied():
    assert results(make_reading(multiplying_factor=2, units_consumed=302))["Units"] == checks.MATCH


@pytest.mark.parametrize("change, name", [
    ({"taxes": []}, "Taxes"), ({"total_charges": None}, "Charges"),
    ({"all_tax_lines_readable": False}, "Taxes"), ({"previous_reading": None}, "Units"),
])
def test_missing_values_cannot_be_checked(change, name):
    assert results(make_reading(**change))[name] == checks.CANT_CHECK


def test_missing_due_date_needs_review():
    reading = make_reading(due_date=None)
    assert checks.case_status(reading, checks.run_checks(reading)) == checks.NEEDS_REVIEW


def test_figures_match_the_brief():
    figures = derived_figures(make_reading())
    assert figures["current_bill_per_unit"] == 22.72
    assert figures["cost_per_unit_without_taxes"] == 18.94
    assert figures["units_change_from_same_month_last_year"] == -88


def test_peak_and_off_peak_readings_are_added():
    rows = [{"label": "Off peak", "previous_reading": 36, "current_reading": 274},
            {"label": "Peak", "previous_reading": 8, "current_reading": 56}]
    assert results(make_reading(consumption_registers=rows, units_consumed=286))["Units"] == checks.MATCH
    assert results(make_reading(consumption_registers=rows, units_consumed=238))["Units"] == checks.MISMATCH


def test_history_figures_use_the_right_periods():
    # Units from training-style data: August 2025 to July 2026, with a bill for August 2026.
    units = [721, 597, 656, 182, 143, 155, 175, 142, 154, 267, 412, 525]
    months = [f"2025-{n:02d}" for n in range(8, 13)] + [f"2026-{n:02d}" for n in range(1, 8)]
    history = [{"month": m, "units": u, "bill_amount": 100, "payment": 0} for m, u in zip(months, units)]
    figures = derived_figures(make_reading(bill_month="2026-08", units_consumed=676, history=history))
    assert figures["earlier_months_highest"] == {"month": "2025-08", "units": 721}
    assert figures["latest_12_months_highest"] == {"month": "2026-08", "units": 676}
    assert figures["summer_total_minus_winter_total"] == (412 + 525 + 676) - (143 + 155 + 175)
    assert figures["units_change_from_same_month_last_year"] == -45
    assert figures["next_month_estimate"]["units"] == round((597 + (412 + 525 + 676) / 3) / 2)


def test_shift_month_crosses_years():
    assert shift_month("2026-01", -1) == "2025-12"
    assert shift_month("2026-12", 1) == "2027-01"


def test_unusual_months():
    rows = [{"month": f"2026-0{n}", "units": u, "bill_amount": None, "payment": None}
            for n, u in enumerate([100, 110, 105, 300], 1)]
    assert unusual_months(make_reading(history=rows)) == ["2026-04"]


def test_evaluate_allows_only_arithmetic():
    assert evaluate("(239 - 151) / 239 * 100") == pytest.approx(36.82, abs=0.01)
    for bad in ("__import__('os')", "2 ** 999", "1 / 0", "True"):
        with pytest.raises(ValueError):
            evaluate(bad)


def test_wrong_arithmetic_and_missing_answers_are_caught():
    result = answer.AnswerSet(answers=[
        {"number": 1, "answer": "x", "calculations": [{"expression": "2 + 2", "result": 5}]}])
    assert len(answer.find_problems(result, 2)) == 2


def test_identifiers_are_removed_but_amounts_stay():
    text = answer.remove_identifiers("CNIC 42101-1234567-1, ref 0400012345678, PKR 1,234,567.89")
    assert text == "CNIC [removed], ref [removed], PKR 1,234,567.89"


def test_bad_image_and_missing_key_give_clear_errors():
    with pytest.raises(BillError, match="can't be opened"):
        prepare_image(b"not an image")
    with pytest.raises(BillError, match="key is missing"):
        make_client(None)


def test_generate_fills_both_files(tmp_path, monkeypatch):
    bills = tmp_path / "bills"
    bills.mkdir()
    buffer = io.BytesIO()
    Image.new("RGB", (50, 50)).save(buffer, format="PNG")
    (bills / "KESC_0002.png").write_bytes(buffer.getvalue())
    template = tmp_path / "level2.csv"
    template.write_text("bill_id,question_id,question,answer\nKESC_0002,Q1,Why?,\nKESC_0002,Q2,When?,\n")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(generate.extract, "extract_bill", lambda client, png: make_reading())
    monkeypatch.setattr(generate, "answer_questions", lambda c, p, r, questions: [f"Re: {q}" for q in questions])
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["generate.py", "--bills", str(bills), "--questions", str(template),
                                     "--out", str(out), "--cache", str(tmp_path / "cache")])
    assert generate.main() == 0
    assert '"{""provider"":""KE"",' in (out / "level1.csv").read_text()
    assert "KESC_0002,Q2,When?,Re: When?" in (out / "level2.csv").read_text()
