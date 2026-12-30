# Electricity bill helpdesk assistant

Helpdesk staff upload a photo, scan or screenshot of a K-Electric, LESCO or IESCO bill. The app reads it,
checks that the printed numbers agree, answers the customer's questions and drafts a reply in English or Urdu.

**Live app:** https://appchallenge-elecbillassistant-aziz.streamlit.app (staff password needed)

## Requirements

- Python 3.13
- Exact package versions are in `requirements.txt` (`anthropic`, `pillow`, `pydantic`, `streamlit`)
- A Claude API key with credit, from the [Claude Console](https://platform.claude.com/settings/keys)

## Set up

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Open `.streamlit/secrets.toml` and enter your API key and a staff password. Git ignores this file.

## Start the app

```bash
streamlit run app.py
```

## Generate level1.csv and level2.csv

```bash
python generate.py --bills test/bills --questions test/csv/level2.csv --out output
```

This writes `output/level1.csv` and `output/level2.csv`. The command makes at least two API requests per bill.
Bill readings are saved in `.cache`, so a second run doesn't pay to read the same images again. Delete that
folder to read them afresh. If a bill fails, its cells stay blank, the reason is printed and the exit code is 1.

## Compare models

```bash
python compare.py --data test --checked output/level1.csv --out output/comparison
```

This scores cheaper models and lower effort against readings that a person has checked, and measures what
reusing the bill between questions saves. It makes about 120 paid API requests. Finished work is saved, so if
the command stops you can run it again without paying twice. Results are in `summary.md` in the output folder.

## Run the tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests don't call the API.

## AI usage

| Category | Used |
|---|---|
| Models in the solution | Claude Opus 5.6 (`claude-opus-5-6`) for reading bills. Claude Sonnet 5.6 (`claude-sonnet-5-6`) for answering questions and drafting replies. If either declines a request, the API may use another Claude model that Anthropic selects. |
| APIs and services | Anthropic Claude API. Streamlit Community Cloud for hosting. |
| OCR libraries | none |
| Invoice or receipt extraction services | none |
| AI tools used to write the code | Claude Code |

Each job has its own model and effort setting, near the top of `elecbill/llm.py`.

`compare.py` also tests Claude Haiku 5.5 (`claude-haiku-5-5`), which the app doesn't use. On the 10 test bills,
Sonnet at medium effort got all 120 key figures right, the same as Opus at high effort, for half the cost.
The first `level2.csv` was generated with Opus, before this change.

## How it works

| File | Purpose |
|---|---|
| `app.py` | The helpdesk screen |
| `generate.py` | The command that writes both CSV files |
| `compare.py` | The command that compares models, effort levels and caching |
| `elecbill/extract.py` | Level 1: bill image to structured data |
| `elecbill/answer.py` | Level 2: answers and draft replies |
| `elecbill/facts.py` | Averages, comparisons and estimates, calculated in code |
| `elecbill/checks.py` | The four bill checks and the case status |
| `elecbill/images.py` | Image validation |
| `elecbill/llm.py` | The only file that calls the Claude API |

## Key design decisions

- The app and the command use the same extraction and answering functions.
- The model reads and explains, and code calculates. The model must also list any extra arithmetic it used.
  Code recalculates it, and asks once more if anything is wrong.
- The app reuses the bill between questions through prompt caching, which lasts about 5 minutes.
- Printed values are never corrected. The bill check only reports whether they agree.
- When peak and off-peak use have separate readings, Level 1 holds the first row, and the units check adds up all rows.
- Some IESCO and LESCO bills print only a summary. "Total Electricity Charges" is recorded as `energy`,
  "Subsidies" as `subsidy`, "Total FPA" as `fpa` and "Net Electricity Charges" as `total_charges`.
  FPA is printed outside that subtotal, so the charges check shows "Doesn't match" and staff are asked to review.

## Security

- Secrets stay in Streamlit secrets or environment variables, never in the code.
- The app won't open without a staff password.
- Uploads are limited by type, file size and pixel count, then re-encoded, which removes photo metadata.
- The app keeps bills in memory for the session only. The command saves bill readings in `.cache`.
- Instructions found inside a bill or question are treated as data.
- The model is told to leave out personal identifiers, and code removes CNICs and long ID numbers from answers.

## Known limitations

- Bill images are sent to Anthropic. Its terms and retention period apply.
- Very blurred or cropped bills may be misread, so staff should check the figures before replying.
- The code that removes ID numbers can't recognise names or short ID numbers.
- Estimates are simple averages of the usage printed on the bill, not forecasts based on tariffs.
- There is one shared password, with no separate staff accounts.
