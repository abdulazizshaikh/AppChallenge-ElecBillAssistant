"""The four bill checks and the case status. Nothing here changes the Level 1 values."""

from dataclasses import dataclass
from decimal import Decimal

from elecbill.models import BillReading

MATCH = "Match"
MISMATCH = "Doesn't match"
CANT_CHECK = "Can't check"
READY = "Ready"
NEEDS_REVIEW = "Needs review"
TOLERANCE = Decimal("1")
REVIEW_NOTE = "Please review: a value may be misread, or a line may be printed elsewhere on the bill."


@dataclass(frozen=True)
class Check:
    name: str
    result: str
    detail: str


def run_checks(reading: BillReading) -> list[Check]:
    return [_units(reading), _charges(reading), _taxes(reading), _current_bill(reading)]


def case_status(reading: BillReading, checks: list[Check]) -> str:
    bill = reading.level1
    missing = bill.due_date is None or bill.payable_within_due_date is None
    if missing or any(check.result == MISMATCH for check in checks):
        return NEEDS_REVIEW
    return READY


def _units(reading: BillReading) -> Check:
    bill = reading.level1
    name = "Units"
    if len(reading.consumption_registers) > 1:
        return _units_by_register(reading)
    missing = _missing({
        "previous reading": bill.previous_reading,
        "current reading": bill.current_reading,
        "units consumed": bill.units_consumed,
    })
    if missing:
        return Check(name, CANT_CHECK, missing)
    previous, current, units = map(_dec, (bill.previous_reading, bill.current_reading, bill.units_consumed))
    computed = current - previous
    working = f"{current:,} - {previous:,}"
    if reading.multiplying_factor is not None:
        factor = _dec(reading.multiplying_factor)
        computed *= factor
        working = f"({working}) x MF {factor:,}"
    return _compare(name, working, computed, "units consumed", units)


def _units_by_register(reading: BillReading) -> Check:
    """Peak and off-peak use have their own readings, so add them up before comparing."""
    name = "Units"
    rows = reading.consumption_registers
    if any(row.previous_reading is None or row.current_reading is None for row in rows):
        return Check(name, CANT_CHECK, "At least one meter reading is not available on the bill.")
    if reading.level1.units_consumed is None:
        return Check(name, CANT_CHECK, "Not available on the bill: units consumed.")
    pairs = [(_dec(row.current_reading), _dec(row.previous_reading)) for row in rows]
    computed = sum(current - previous for current, previous in pairs)
    working = " + ".join(f"({current:,} - {previous:,})" for current, previous in pairs)
    if reading.multiplying_factor is not None:
        factor = _dec(reading.multiplying_factor)
        computed *= factor
        working = f"({working}) x MF {factor:,}"
    return _compare(name, working, computed, "units consumed", _dec(reading.level1.units_consumed))


def _charges(reading: BillReading) -> Check:
    bill = reading.level1
    return _sum_check("Charges", "charge", bill.charges, bill.total_charges, reading.all_charge_lines_readable)


def _taxes(reading: BillReading) -> Check:
    bill = reading.level1
    return _sum_check("Taxes", "tax", bill.taxes, bill.total_taxes, reading.all_tax_lines_readable)


def _current_bill(reading: BillReading) -> Check:
    bill = reading.level1
    name = "Current bill"
    missing = _missing({
        "total charges": bill.total_charges,
        "total taxes": bill.total_taxes,
        "current bill": bill.current_bill,
    })
    if missing:
        return Check(name, CANT_CHECK, missing)
    charges, taxes = _dec(bill.total_charges), _dec(bill.total_taxes)
    return _compare(name, f"{charges:,} + {taxes:,}", charges + taxes, "current bill", _dec(bill.current_bill))


def _sum_check(name: str, kind: str, lines: list, total: float | None, readable: bool) -> Check:
    if not readable:
        return Check(name, CANT_CHECK, f"At least one {kind} line is unreadable.")
    if not lines:
        return Check(name, CANT_CHECK, f"No {kind} breakdown was read from the bill.")
    if total is None:
        return Check(name, CANT_CHECK, f"Not available on the bill: {name.lower()} total.")
    amounts = [_dec(line.amount) for line in lines]
    working = " + ".join(f"{amount:,}" if amount >= 0 else f"({amount:,})" for amount in amounts)
    return _compare(name, working, sum(amounts), f"total {name.lower()}", _dec(total))


def _compare(name: str, working: str, computed: Decimal, label: str, printed: Decimal) -> Check:
    difference = abs(computed - printed)
    detail = f"{working} = {computed:,}, against {label} {printed:,}."
    if difference <= TOLERANCE:
        return Check(name, MATCH, detail)
    return Check(name, MISMATCH, f"{detail} Difference: {difference:,}. {REVIEW_NOTE}")


def _missing(values: dict[str, float | None]) -> str:
    names = [name for name, value in values.items() if value is None]
    return f"Not available on the bill: {', '.join(names)}." if names else ""


def _dec(value: float) -> Decimal:
    number = Decimal(str(value))
    return number.quantize(Decimal(1)) if number == number.to_integral_value() else number
