"""Data shapes shared by the app and the CSV command."""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ChargeType = Literal[
    "energy", "fixed", "fpa", "quarterly_adjustment",
    "surcharge", "meter_rent", "subsidy", "other",
]
TaxType = Literal["gst", "electricity_duty", "income_tax", "municipal_tax", "other_tax"]


class Charge(BaseModel):
    type: ChargeType
    amount: float


class Tax(BaseModel):
    type: TaxType
    amount: float


class Level1(BaseModel):
    """The Level 1 JSON object. Field order here is the output order."""

    provider: Literal["KE", "LESCO", "IESCO"] | None
    tariff: str | None
    sanctioned_load_kw: float | None
    bill_month: str | None = Field(description="YYYY-MM")
    reading_date: str | None = Field(description="YYYY-MM-DD")
    issue_date: str | None = Field(description="YYYY-MM-DD")
    due_date: str | None = Field(description="YYYY-MM-DD")
    previous_reading: float | None
    current_reading: float | None
    units_consumed: float | None
    charges: list[Charge]
    total_charges: float | None
    taxes: list[Tax]
    total_taxes: float | None
    current_bill: float | None
    arrears: float | None
    payable_within_due_date: float | None
    payable_after_due_date: float | None

    @field_validator("bill_month")
    @classmethod
    def _valid_month(cls, value: str | None) -> str | None:
        return value if value and _is_date(value + "-01") else None

    @field_validator("reading_date", "issue_date", "due_date")
    @classmethod
    def _valid_date(cls, value: str | None) -> str | None:
        return value if value and _is_date(value) else None

    @field_validator("charges")
    @classmethod
    def _clean_charges(cls, lines: list[Charge]) -> list[Charge]:
        for line in lines:
            if line.type == "subsidy":
                line.amount = -abs(line.amount)
        return [line for line in lines if line.amount != 0]

    @field_validator("taxes")
    @classmethod
    def _clean_taxes(cls, lines: list[Tax]) -> list[Tax]:
        return [line for line in lines if line.amount != 0]

    def to_output(self) -> dict:
        """Plain dict for JSON, with whole numbers written as 3 rather than 3.0."""
        return _whole_numbers(self.model_dump())


class HistoryMonth(BaseModel):
    month: str = Field(description="YYYY-MM")
    units: float | None
    bill_amount: float | None
    payment: float | None


class Register(BaseModel):
    """One row of the meter table. Peak and off-peak units are metered separately."""

    label: str
    previous_reading: float | None
    current_reading: float | None


class PrintedDetail(BaseModel):
    label: str
    value: str


class BillReading(BaseModel):
    """Everything read from one bill: Level 1 plus what questions and checks need."""

    is_electricity_bill: bool
    level1: Level1
    multiplying_factor: float | None
    consumption_registers: list[Register]
    all_charge_lines_readable: bool
    all_tax_lines_readable: bool
    history: list[HistoryMonth]
    other_details: list[PrintedDetail]

    @field_validator("history")
    @classmethod
    def _sorted_history(cls, rows: list[HistoryMonth]) -> list[HistoryMonth]:
        return sorted((r for r in rows if _is_date(r.month + "-01")), key=lambda r: r.month)


def _is_date(value: str) -> bool:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _whole_numbers(value):
    if isinstance(value, dict):
        return {key: _whole_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_whole_numbers(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value
