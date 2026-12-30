"""Compare models, effort levels and caching on the test bills. Uses paid API requests."""

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from elecbill.answer import answer_questions, draft_reply
from elecbill.errors import BillError, ServiceError
from elecbill.extract import extract_bill
from elecbill.facts import derived_figures
from elecbill.images import prepare_image
from elecbill.llm import ANSWER, HAIKU, OPUS, SONNET, Job, make_client
from elecbill.models import BillReading
from generate import find_bills, read_api_key, read_questions

# US dollars per million tokens: input, cache write, cache read, output. Checked 30 December 2026.
PRICES = {OPUS: (4, 5, 0.20, 20), SONNET: (2, 2.50, 0.10, 10), HAIKU: (0.10, 0.125, 0.01, 0.50)}

READ_JOBS = {"opus-high": Job(OPUS, "high"), "opus-medium": Job(OPUS, "medium")}
ANSWER_JOBS = {
    f"{name}-{effort}": Job(model, effort)
    for name, model in (("opus", OPUS), ("sonnet", SONNET), ("haiku", HAIKU))
    for effort in ("high", "medium")
}
REPLY_JOBS = {"opus-low": Job(OPUS, "low"), "sonnet-low": Job(SONNET, "low"), "haiku-low": Job(HAIKU, "low")}
REPLY_SAMPLES = [("IESCO_0002", "Q8"), ("KESC_0002", "Q4"), ("KESC_0005", "Q12"), ("LESCO_0001", "Q3"), ("LESCO_0008", "Q6")]
CACHE_BILL = "KESC_0002"
WORKERS = 4
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="folder that holds bills/ and csv/level2.csv")
    parser.add_argument("--checked", type=Path, required=True, help="level1.csv that a person has checked")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    args = parser.parse_args()
    try:
        client = make_client(read_api_key())
        images = {b: prepare_image(p.read_bytes()) for b, p in find_bills(args.data / "bills").items()}
        _, rows = read_questions(args.data / "csv" / "level2.csv")
        checked = read_checked(args.checked)
        run(client, images, rows, checked, args.out)
    except BillError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Done. Open {args.out / 'summary.md'}")
    return 0


def run(client, images: dict, rows: list[dict], checked: dict, out: Path) -> None:
    questions = {b: {r["question_id"]: r["question"] for r in rows if r["bill_id"] == b} for b in images}

    def read(name, bill):
        return lambda log: extract_bill(client, images[bill], READ_JOBS[name], log).model_dump()

    reads = run_all({(name, b): read(name, b) for name in READ_JOBS for b in images}, out / "reading")
    readings = {b: BillReading.model_validate(reads["opus-high", b]["result"])
                for b in images if reads["opus-high", b]["result"]}

    def answer(name, bill):
        asked = questions[bill]
        return lambda log: dict(zip(asked, answer_questions(
            client, images[bill], readings[bill], list(asked.values()), job=ANSWER_JOBS[name], on_usage=log)))

    answers = run_all({(name, b): answer(name, b) for name in ANSWER_JOBS for b in readings}, out / "answers")

    def reply(name, bill, number, language):
        source = answers["opus-high", bill]["result"][number]
        return lambda log: {"answer": source, "reply": draft_reply(
            client, questions[bill][number], source, language, REPLY_JOBS[name], log)}

    replies = run_all({
        (name, f"{b}_{q}_{language}"): reply(name, b, q, language)
        for name in REPLY_JOBS for b, q in REPLY_SAMPLES for language in ("English", "Urdu")
        if answers.get(("opus-high", b), {}).get("result")
    }, out / "replies")

    def ask_three(reuse):
        """Ask three questions one after another, as staff would in the app."""
        asked = [questions[CACHE_BILL][q] for q in ("Q3", "Q5", "Q12")]
        return lambda log: [answer_questions(client, images[CACHE_BILL], readings[CACHE_BILL], [q], reuse, ANSWER, log)[0]
                            for q in asked]

    caching = {}
    if CACHE_BILL in readings:
        caching = run_all({("without", CACHE_BILL): ask_three(False), ("with", CACHE_BILL): ask_three(True)}, out / "caching")

    write_replies(replies, out / "replies.csv")
    (out / "summary.md").write_text(summary(reads, answers, replies, caching, readings, checked), encoding="utf-8")


def run_all(tasks: dict, folder: Path) -> dict:
    """Run tasks a few at a time. Reuse results that are already saved."""
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {key: pool.submit(run_one, task, folder / key[0] / f"{key[1]}.json") for key, task in tasks.items()}
        return {key: future.result() for key, future in futures.items()}


def run_one(task, path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    usage, start, result, error, finished = [], time.monotonic(), None, None, True
    try:
        result = task(usage.append)
    except BillError as problem:
        error, finished = str(problem), not isinstance(problem, ServiceError)
    record = {"result": result, "error": error, "seconds": round(time.monotonic() - start, 1),
              "usage": [usage_row(u) for u in usage]}
    print(f"{path.parent.name} {path.stem}: {error or 'ok'}")
    if finished:  # after an API problem, leave the task to be tried again on the next run
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def usage_row(usage) -> dict | None:
    if usage is None:
        return None
    return {"input": usage.input_tokens, "cache_write": usage.cache_creation_input_tokens or 0,
            "cache_read": usage.cache_read_input_tokens or 0, "output": usage.output_tokens}


def cost(record: dict, model: str) -> float:
    prices = PRICES[model]
    return sum(
        row[kind] * price for row in record["usage"] if row
        for kind, price in zip(("input", "cache_write", "cache_read", "output"), prices)
    ) / 1_000_000


def key_figures(reading: BillReading) -> dict[str, list[set]]:
    """The figures a correct answer must contain. Any one value from each set is enough."""
    bill, facts = reading.level1, derived_figures(reading)
    fpa = {c.amount for c in bill.charges if c.type == "fpa"}
    if fpa and bill.payable_within_due_date and bill.current_bill:
        fpa.add(round(bill.payable_within_due_date - bill.current_bill - (bill.arrears or 0), 2))
    recent = list(facts.get("latest_3_months_units", {}).values())

    def pick(*names):
        return {facts[n] for n in names if n in facts}

    needed = {
        "Q2": [{facts[n]["units"] for n in ("latest_12_months_highest", "earlier_months_highest") if n in facts}],
        "Q3": [fpa],
        "Q4": [{bill.payable_after_due_date}],
        "Q5": [{abs(v) for v in pick("units_change_from_same_month_last_year")}],
        "Q6": [pick("earlier_months_average_units", "latest_12_months_average_units")],
        "Q7": [{abs(v) for v in pick("summer_total_minus_winter_total")}],
        "Q9": [{recent[0]}, {recent[-1]}] if recent else [],
        "Q10": [{facts["next_month_estimate"]["units"]}] if "next_month_estimate" in facts else [],
        "Q11": [pick("estimated_monthly_cost_at_latest_12_month_average", "earlier_bills_average_amount")],
        "Q12": [{facts["estimated_bill_at_previous_month_units"]["amount"]}]
        if "estimated_bill_at_previous_month_units" in facts else [],
    }
    return {q: [options - {None} for options in groups if options - {None}] for q, groups in needed.items()}


def numbers(text: str) -> list[float]:
    western = text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")).replace("٬", ",").replace("٫", ".")
    return [float(n.replace(",", "")) for n in re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", western)]


def wrong_answers(answers: dict[str, str], reading: BillReading) -> list[str]:
    """Question numbers whose answer lacks a required figure, or misses an unpaid month in Q8."""
    wrong = []
    for question, groups in key_figures(reading).items():
        found = numbers(answers.get(question, ""))
        if not all(any(abs(n - option) <= 0.51 for n in found for option in options) for options in groups):
            wrong.append(question)
    if "standard" not in answers.get("Q1", "").lower():  # all ten test bills are standard connections
        wrong.append("Q1")
    unpaid = derived_figures(reading).get("months_with_payment_of_zero", [])
    if any(MONTHS[int(m[-2:]) - 1] not in answers.get("Q8", "") for m in unpaid):
        wrong.append("Q8")
    return sorted(wrong, key=lambda q: int(q[1:]))


def reading_differences(record: dict, checked: dict, history: list) -> list[str]:
    if not record["result"]:
        return ["failed"]
    reading = BillReading.model_validate(record["result"])
    found = reading.level1.to_output()
    names = [name for name in checked if found[name] != checked[name]]
    return names + (["history"] if [r.model_dump() for r in reading.history] != history else [])


def summary(reads, answers, replies, caching, readings, checked) -> str:
    lines = ["# Model comparison", "", "Costs are calculated from the tokens each request used.", "",
             "## Reading the bill", "",
             "Level 1 is compared with the checked file. History is compared with the opus-high reading.", "",
             "| Setting | Bills with a difference | Cost per bill | Average seconds |", "|---|---|---|---|"]
    for name, job in READ_JOBS.items():
        records = {b: r for (n, b), r in reads.items() if n == name}
        different = {}
        for b, record in records.items():
            history = [r.model_dump() for r in readings[b].history] if b in readings else []
            fields = reading_differences(record, checked.get(b, {}), history)
            if fields:
                different[b] = fields
        detail = "; ".join(f"{b}: {', '.join(f)}" for b, f in different.items()) or "none"
        lines.append(f"| {name} | {detail} | {average_cost(records, job)} | {average_seconds(records)} |")

    lines += ["", "## Answering the 12 questions", "",
              "An automatic check looks for the key figure in each answer. It can't judge wording or extra claims.", "",
              "| Setting | Passed | Did not pass | Extra attempts | Cost per bill | Average seconds |", "|---|---|---|---|---|---|"]
    for name, job in ANSWER_JOBS.items():
        records = {b: r for (n, b), r in answers.items() if n == name}
        missed = [f"{b} {q}" for b, r in records.items() if r["result"] for q in wrong_answers(r["result"], readings[b])]
        failed = [f"{b} (all): {r['error']}" for b, r in records.items() if not r["result"]]
        total = 12 * len(records)
        passed = total - len(missed) - 12 * len(failed)
        extra = sum(max(len(r["usage"]) - 1, 0) for r in records.values())
        lines.append(f"| {name} | {passed} of {total} | {'; '.join(missed + failed) or 'none'} | {extra} | "
                     f"{average_cost(records, job)} | {average_seconds(records)} |")

    lines += ["", "## Drafting replies", "", "Read the replies side by side in replies.csv, especially the Urdu.", "",
              "| Setting | Replies | With a number that isn't in the answer | Cost per 100 replies | Average seconds |",
              "|---|---|---|---|---|"]
    for name, job in REPLY_JOBS.items():
        records = {k: r for (n, k), r in replies.items() if n == name}
        added = [k for k, r in records.items() if r["result"]
                 and set(numbers(r["result"]["reply"])) - set(numbers(r["result"]["answer"]))]
        added += [f"{k} failed: {r['error']}" for k, r in records.items() if not r["result"]]
        lines.append(f"| {name} | {len(records)} | {'; '.join(added) or 'none'} | "
                     f"{average_cost(records, job, 100)} | {average_seconds(records)} |")

    lines += ["", "## Reusing the bill between questions", "",
              "The same three questions about one bill, asked one at a time.", "",
              "| Bill reused | Input cost | Total cost | Tokens read from cache |", "|---|---|---|---|"]
    for (name, _), record in caching.items():
        no_output = {"usage": [row | {"output": 0} for row in record["usage"] if row]}
        reused = sum(row["cache_read"] for row in record["usage"] if row)
        lines.append(f"| {'yes' if name == 'with' else 'no'} | ${cost(no_output, ANSWER.model):.4f} | "
                     f"${cost(record, ANSWER.model):.4f} | {reused:,} |")

    total = sum(cost(r, jobs[n].model) for jobs, records in
                ((READ_JOBS, reads), (ANSWER_JOBS, answers), (REPLY_JOBS, replies)) for (n, _), r in records.items())
    total += sum(cost(r, ANSWER.model) for r in caching.values())
    malformed = sum(row is None for group in (reads, answers, replies, caching) for r in group.values() for row in r["usage"])
    lines += ["", f"Total cost of this comparison: ${total:.2f}. Malformed replies not included in the cost: {malformed}.", ""]
    return "\n".join(lines)


def average_cost(records: dict, job: Job, scale: int = 1) -> str:
    return f"${scale * sum(cost(r, job.model) for r in records.values()) / len(records):.4f}" if records else "not run"


def average_seconds(records: dict) -> str:
    return f"{sum(r['seconds'] for r in records.values()) / len(records):.1f}" if records else "not run"


def write_replies(replies: dict, path: Path) -> None:
    samples = sorted({sample for _, sample in replies})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:  # the BOM lets Excel show Urdu correctly
        writer = csv.writer(file)
        writer.writerow(["sample", "answer", *REPLY_JOBS])
        for sample in samples:
            results = [replies[name, sample]["result"] or {} for name in REPLY_JOBS]
            source = next((r["answer"] for r in results if r), "")
            writer.writerow([sample, source, *(r.get("reply", "failed") for r in results)])


def read_checked(path: Path) -> dict[str, dict]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            return {row["bill_id"]: json.loads(row["json"]) for row in csv.DictReader(file)}
    except (OSError, KeyError, ValueError) as error:
        raise BillError(f"Can't read the checked results in {path}") from error


if __name__ == "__main__":
    sys.exit(main())
