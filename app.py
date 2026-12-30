"""Helpdesk screen. Start it with: streamlit run app.py"""

import hashlib
import hmac
import os
import time

import streamlit as st

from elecbill.answer import MAX_QUESTION_LENGTH, answer_questions, draft_reply
from elecbill.checks import CANT_CHECK, MATCH, NEEDS_REVIEW, READY, case_status, run_checks
from elecbill.errors import BillError
from elecbill.extract import extract_bill
from elecbill.facts import unusual_months
from elecbill.images import EXTENSIONS, prepare_image
from elecbill.llm import make_client

MAX_CASES = 20  # per session, to limit memory and API cost


def setting(name: str) -> str | None:
    """Read a value from Streamlit secrets, or from the environment."""
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        return os.environ.get(name)


def require_password() -> None:
    if st.session_state.get("signed_in"):
        return
    st.title("Electricity bill helpdesk")
    expected = setting("APP_PASSWORD")
    if not expected:
        st.error("APP_PASSWORD is not set. Add it to the app's secrets, then reload.")
        st.stop()
    with st.form("sign_in"):
        entered = st.text_input("Staff password", type="password")
        if st.form_submit_button("Sign in"):
            if hmac.compare_digest(entered.encode(), expected.encode()):
                st.session_state.signed_in = True
                st.rerun()
            time.sleep(2)  # slows down guessing
            st.error("That password isn't right.")
    st.stop()


def upload_bills(cases: dict) -> None:
    with st.sidebar.form("upload", clear_on_submit=True):
        files = st.file_uploader("Bill images", type=list(EXTENSIONS), accept_multiple_files=True)
        submitted = st.form_submit_button("Read bills", type="primary")
    if not submitted:
        return
    for file in files:
        data = file.getvalue()
        case_id = hashlib.sha256(data).hexdigest()
        if case_id in cases:
            continue
        if len(cases) >= MAX_CASES:
            st.sidebar.error(f"This session is full ({MAX_CASES} bills). Clear the cases to add more.")
            break
        with st.spinner(f"Reading {file.name}"):
            try:
                image = prepare_image(data)
                reading = extract_bill(make_client(setting("ANTHROPIC_API_KEY")), image)
            except BillError as error:
                st.sidebar.error(f"{file.name}: {error}")
                continue
        checks = run_checks(reading)
        cases[case_id] = {
            "name": file.name, "image": image, "reading": reading,
            "checks": checks, "status": case_status(reading, checks),
        }


def choose_case(cases: dict) -> dict | None:
    """Show the filtered case list and return the case being viewed."""
    left, middle, right = st.columns(3)
    status = left.selectbox("Status", ["All", NEEDS_REVIEW, READY])
    provider = middle.selectbox("Provider", ["All", "KE", "LESCO", "IESCO"])
    order = right.selectbox("Sort by", ["Upload order", "Due date"])

    shown = [
        key for key, case in cases.items()
        if status in ("All", case["status"]) and provider in ("All", case["reading"].level1.provider)
    ]
    if order == "Due date":
        shown.sort(key=lambda key: cases[key]["reading"].level1.due_date or "9999")
    if not shown:
        st.info("No cases match these filters.")
        return None

    st.dataframe([_case_row(cases[key]) for key in shown], hide_index=True, width="stretch")
    selected = st.selectbox("Open case", shown, format_func=lambda key: cases[key]["name"])
    return cases[selected] | {"id": selected}


def _case_row(case: dict) -> dict:
    bill = case["reading"].level1
    return {
        "Bill": case["name"], "Provider": bill.provider, "Bill month": bill.bill_month,
        "Payable (PKR)": bill.payable_within_due_date, "Due date": bill.due_date, "Status": case["status"],
    }


def show_details(reading) -> None:
    bill = reading.level1
    summary = {
        "Payable by due date": money(bill.payable_within_due_date),
        "Payable after due date": money(bill.payable_after_due_date),
        "Current bill": money(bill.current_bill),
        "Arrears": money(bill.arrears),
    }
    for column, (label, value) in zip(st.columns(2) * 2, summary.items()):
        column.metric(label, value)

    facts = {
        "Provider": bill.provider, "Tariff": bill.tariff, "Sanctioned load (kW)": bill.sanctioned_load_kw,
        "Bill month": bill.bill_month, "Reading date": bill.reading_date, "Issue date": bill.issue_date,
        "Due date": bill.due_date, "Previous reading": bill.previous_reading,
        "Current reading": bill.current_reading, "Units consumed": bill.units_consumed,
    }
    st.table([{"Field": label, "Value": plain(value)} for label, value in facts.items()])
    show_lines("Charges", bill.charges, bill.total_charges)
    show_lines("Taxes", bill.taxes, bill.total_taxes)


def show_lines(title: str, lines: list, total: float | None) -> None:
    st.subheader(title)
    rows = [{"Type": line.type.replace("_", " "), "Amount": money(line.amount)} for line in lines]
    st.table(rows + [{"Type": "Printed total", "Amount": money(total)}])


def show_checks(case: dict) -> None:
    st.write(f"Case status: **{case['status']}**")
    for check in case["checks"]:
        box = st.success if check.result == MATCH else st.info if check.result == CANT_CHECK else st.warning
        box(f"**{check.name}: {check.result}**  \n{check.detail}")
    bill = case["reading"].level1
    if bill.due_date is None or bill.payable_within_due_date is None:
        st.warning("The due date or the amount payable by the due date could not be read.")


def show_history(reading) -> None:
    rows = [{"Month": r.month, "Units": r.units} for r in reading.history if r.units is not None]
    if not rows:
        st.info("No consumption history was read from this bill.")
        return
    st.bar_chart(rows, x="Month", y="Units")
    unusual = unusual_months(reading)
    if unusual:
        st.write(f"Unusual months: {', '.join(unusual)}. These are over 1.5 times, or under half, the typical usage.")


def show_questions(case: dict) -> None:
    answer_key, reply_key = f"answer_{case['id']}", f"reply_{case['id']}"
    with st.form(f"ask_{case['id']}"):
        question = st.text_area("Customer's question", max_chars=MAX_QUESTION_LENGTH)
        submitted = st.form_submit_button("Get answer", type="primary")
    if submitted and question.strip():
        with st.spinner("Checking the bill"):
            try:
                client = make_client(setting("ANTHROPIC_API_KEY"))
                answer = answer_questions(client, case["image"], case["reading"], [question], reuse_bill=True)[0]
                st.session_state[answer_key] = (question, answer)
                st.session_state.pop(reply_key, None)
            except BillError as error:
                st.error(str(error))

    if answer_key not in st.session_state:
        return
    question, answer = st.session_state[answer_key]
    st.caption("Answer for staff to check")
    st.text(answer)

    language = st.radio("Reply language", ["English", "Urdu"], horizontal=True)
    if st.button("Draft a reply"):
        with st.spinner("Writing the reply"):
            try:
                client = make_client(setting("ANTHROPIC_API_KEY"))
                st.session_state[reply_key] = draft_reply(client, question, answer, language)
            except BillError as error:
                st.error(str(error))
    if reply_key in st.session_state:
        edited = st.text_area("Edit the reply before sending", st.session_state[reply_key], height=220)
        st.caption("Use the copy icon below to copy your edited reply.")
        st.code(edited, language=None, wrap_lines=True)


def money(value: float | None) -> str:
    return "Not available" if value is None else f"PKR {value:,.2f}"


def plain(value) -> str:
    if value is None:
        return "Not available"
    if isinstance(value, float):
        return f"{value:,.0f}" if value.is_integer() else f"{value:,.2f}"
    return value


def main() -> None:
    st.set_page_config(page_title="Electricity bill helpdesk", layout="wide")
    require_password()
    cases = st.session_state.setdefault("cases", {})
    st.sidebar.caption("Bills are sent to the Claude API for reading. This app keeps them only for this session.")
    upload_bills(cases)
    if st.sidebar.button("Clear all cases"):
        st.session_state.clear()
        st.session_state.signed_in = True
        st.rerun()

    st.title("Electricity bill helpdesk")
    if not cases:
        st.info("Upload one or more bill images in the sidebar to begin.")
        return
    case = choose_case(cases)
    if case is None:
        return

    image_column, work_column = st.columns(2)
    image_column.image(case["image"], width="stretch")
    with work_column:
        details, checks, questions, history = st.tabs(["Details", "Bill check", "Questions", "History"])
        with details:
            show_details(case["reading"])
        with checks:
            show_checks(case)
        with questions:
            show_questions(case)
        with history:
            show_history(case["reading"])


main()
