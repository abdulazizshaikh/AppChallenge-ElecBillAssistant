"""Figures calculated in code, so the model never has to do the common arithmetic itself."""

import ast
import operator
from statistics import mean, median

from elecbill.models import BillReading

_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
}


def derived_figures(reading: BillReading) -> dict:
    """Common calculations. Anything that needs a missing value is left out."""
    bill = reading.level1
    figures: dict = {}

    def add(name: str, value: float) -> None:
        figures[name] = round(value, 2)

    if bill.current_bill and bill.units_consumed:
        add("current_bill_per_unit", bill.current_bill / bill.units_consumed)
    if bill.current_bill and bill.total_taxes is not None:
        add("current_bill_minus_taxes", bill.current_bill - bill.total_taxes)
        add("taxes_percent_of_current_bill", 100 * bill.total_taxes / bill.current_bill)
        if bill.units_consumed:
            add("cost_per_unit_without_taxes", (bill.current_bill - bill.total_taxes) / bill.units_consumed)
    if bill.payable_within_due_date is not None and bill.payable_after_due_date is not None:
        extra = bill.payable_after_due_date - bill.payable_within_due_date
        add("extra_cost_of_paying_late", extra)
        if bill.payable_within_due_date > 0:
            add("late_cost_percent", 100 * extra / bill.payable_within_due_date)

    figures.update(_history_figures(reading))
    return figures


def _history_figures(reading: BillReading) -> dict:
    """Usage figures. 'Earlier' months leave out this bill; 'latest 12' ends with this bill."""
    bill = reading.level1
    figures: dict = {}
    units = {r.month: r.units for r in reading.history if r.units is not None}
    earlier = {month: value for month, value in units.items() if month != bill.bill_month}
    if not earlier:
        return figures

    average = mean(earlier.values())
    figures["earlier_months_printed"] = len(earlier)
    figures["earlier_months_average_units"] = round(average, 2)
    figures["earlier_months_highest"] = _highest(earlier)
    amounts = [r.bill_amount for r in reading.history if r.bill_amount is not None and r.month != bill.bill_month]
    if amounts:
        figures["earlier_bills_printed"] = len(amounts)
        figures["earlier_bills_average_amount"] = round(mean(amounts), 2)
    payments = [r.payment for r in reading.history if r.payment is not None and r.month != bill.bill_month]
    if payments:
        figures["earlier_payments_printed"] = len(payments)
        figures["earlier_payments_total"] = round(sum(payments), 2)
    figures["months_with_payment_of_zero"] = [r.month for r in reading.history if r.payment == 0]

    if bill.bill_month is None or bill.units_consumed is None:
        return figures
    now = bill.units_consumed
    units[bill.bill_month] = now
    figures["units_minus_earlier_average"] = round(now - average, 2)
    if average:
        figures["units_vs_earlier_average_percent"] = round(100 * (now - average) / average, 2)

    latest = {m: units[m] for m in (shift_month(bill.bill_month, -n) for n in range(12)) if m in units}
    figures["latest_12_months_highest"] = _highest(latest)
    figures["latest_12_months_average_units"] = round(mean(latest.values()), 2)
    summer = {m: u for m, u in latest.items() if m[-2:] in ("06", "07", "08")}
    winter = {m: u for m, u in latest.items() if m[-2:] in ("12", "01", "02")}
    if len(summer) == len(winter) == 3:
        figures["summer_units_by_month"] = summer
        figures["winter_units_by_month"] = winter
        figures["summer_total_minus_winter_total"] = round(sum(summer.values()) - sum(winter.values()), 2)

    last_year = shift_month(bill.bill_month, -12)
    if last_year in units:
        figures["same_month_last_year"] = {"month": last_year, "units": units[last_year]}
        figures["units_change_from_same_month_last_year"] = round(now - units[last_year], 2)

    recent = {m: units[m] for m in (shift_month(bill.bill_month, -n) for n in (2, 1, 0)) if m in units}
    if len(recent) == 3:
        figures["latest_3_months_units"] = recent
        next_month = shift_month(bill.bill_month, 1)
        next_last_year = shift_month(next_month, -12)
        if next_last_year in units:
            figures["next_month_estimate"] = {
                "month": next_month,
                "units": round((units[next_last_year] + mean(recent.values())) / 2),
                "method": f"average of {units[next_last_year]:g} units in {next_last_year} "
                          f"and the latest 3 month average of {mean(recent.values()):.2f} units",
            }

    if bill.current_bill and now:
        rate = bill.current_bill / now
        previous = shift_month(bill.bill_month, -1)
        if previous in units:
            figures["estimated_bill_at_previous_month_units"] = {
                "month": previous, "units": units[previous], "amount": round(rate * units[previous], 2)}
        figures["estimated_monthly_cost_at_latest_12_month_average"] = round(rate * mean(latest.values()), 2)
    return figures


def shift_month(month: str, offset: int) -> str:
    year, number = map(int, month.split("-"))
    total = year * 12 + number - 1 + offset
    return f"{total // 12}-{total % 12 + 1:02d}"


def unusual_months(reading: BillReading) -> list[str]:
    """Months using over 1.5 times, or under half, the typical (median) units."""
    rows = [r for r in reading.history if r.units is not None]
    if len(rows) < 4:
        return []
    typical = median(r.units for r in rows)
    return [r.month for r in rows if r.units > 1.5 * typical or r.units < 0.5 * typical]


def evaluate(expression: str) -> float:
    """Work out plain arithmetic safely. Raises ValueError for anything else."""
    if len(expression) > 500:
        raise ValueError("Expression is too long")
    try:
        return _evaluate_node(ast.parse(expression.strip(), mode="eval").body)
    except (SyntaxError, ZeroDivisionError, RecursionError, OverflowError) as error:
        raise ValueError("Not a valid calculation") from error


def _evaluate_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate_node(node.left), _evaluate_node(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate_node(node.operand)
    raise ValueError("Only numbers and + - * / are allowed")


def _highest(units: dict[str, float]) -> dict:
    month = max(units, key=units.get)
    return {"month": month, "units": units[month]}
