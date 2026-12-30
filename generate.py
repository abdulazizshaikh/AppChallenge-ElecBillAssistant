"""Run the solution on a folder of bills and write level1.csv and level2.csv."""

import argparse
import csv
import hashlib
import json
import os
import sys
import tomllib
from pathlib import Path

from pydantic import ValidationError

from elecbill import extract
from elecbill.answer import answer_questions
from elecbill.errors import BillError
from elecbill.images import EXTENSIONS, prepare_image
from elecbill.llm import READ, make_client
from elecbill.models import BillReading

SECRETS = Path(__file__).parent / ".streamlit" / "secrets.toml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bills", type=Path, required=True, help="folder of bill images")
    parser.add_argument("--questions", type=Path, help="level2.csv template that holds the questions")
    parser.add_argument("--out", type=Path, default=Path("output"), help="folder for the CSV files")
    parser.add_argument("--cache", type=Path, default=Path(".cache"), help="folder for saved bill readings")
    args = parser.parse_args()

    try:
        client = make_client(read_api_key())
        bills = find_bills(args.bills)
        columns, rows = read_questions(args.questions) if args.questions else ([], [])
        missing = {row["bill_id"] for row in rows} - bills.keys()
        if missing:
            raise BillError(f"No image found for: {', '.join(sorted(missing))}")
    except BillError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    level1, failures = [], 0
    for bill_id, path in bills.items():
        print(f"{bill_id}: reading")
        cell = ""
        try:
            png = prepare_image(path.read_bytes())
            reading = read_with_cache(client, png, args.cache)
            cell = json.dumps(reading.level1.to_output(), ensure_ascii=False, separators=(",", ":"))
            mine = [row for row in rows if row["bill_id"] == bill_id]
            print(f"{bill_id}: answering {len(mine)} questions")
            for row, text in zip(mine, answer_questions(client, png, reading, [r["question"] for r in mine])):
                row["answer"] = text
        except BillError as error:
            failures += 1
            print(f"{bill_id}: FAILED. {error}", file=sys.stderr)
        level1.append({"bill_id": bill_id, "json": cell})

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "level1.csv", ["bill_id", "json"], level1)
    if rows:
        write_csv(args.out / "level2.csv", columns, rows)
    print(f"Wrote results to {args.out}. Bills: {len(bills)}. Failed: {failures}.")
    return 1 if failures else 0


def read_api_key() -> str | None:
    """Use the environment first, then the same local secrets file as the app."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key or not SECRETS.exists():
        return key
    try:
        return tomllib.loads(SECRETS.read_text(encoding="utf-8")).get("ANTHROPIC_API_KEY")
    except tomllib.TOMLDecodeError as error:
        raise BillError(f"{SECRETS.name} is not valid. Check the quotation marks.") from error


def find_bills(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise BillError(f"Folder not found: {folder}")
    images = sorted(p for p in folder.iterdir() if p.suffix.lower().lstrip(".") in EXTENSIONS)
    if not images:
        raise BillError(f"No bill images found in {folder}")
    return {path.stem: path for path in images}


def read_questions(path: Path) -> tuple[list[str], list[dict]]:
    """Keep the template's columns and row order, and only fill in the answer column."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns, rows = list(reader.fieldnames or []), list(reader)
    except OSError as error:
        raise BillError(f"Can't open {path}") from error
    if not {"bill_id", "question"} <= set(columns):
        raise BillError(f"{path} must have bill_id and question columns.")
    if "answer" not in columns:
        columns.append("answer")
    return columns, rows


def read_with_cache(client, png: bytes, folder: Path) -> BillReading:
    """Reuse a saved reading if the image, model and instructions are unchanged."""
    key = hashlib.sha256(png + f"{READ.model} {READ.effort}".encode() + extract.SYSTEM.encode()).hexdigest()
    path = folder / f"{key}.json"
    if path.exists():
        try:
            return BillReading.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError:
            pass  # saved by an older version, so read the bill again
    reading = extract.extract_bill(client, png)
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(reading.model_dump_json(), encoding="utf-8")
    return reading


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
