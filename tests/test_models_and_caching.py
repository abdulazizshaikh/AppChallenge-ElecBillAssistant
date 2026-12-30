from types import SimpleNamespace

import compare
from elecbill import answer, llm
from elecbill.errors import ServiceError
from elecbill.models import BillReading
from tests.test_elecbill import make_reading


class FakeClient:
    """Stands in for the Claude API and records each request."""

    def __init__(self, reply):
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))
        self._reply = reply

    def _parse(self, **request):
        self.requests.append(request)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_creation_input_tokens=0, cache_read_input_tokens=0)
        return SimpleNamespace(stop_reason="end_turn", parsed_output=self._reply(request), usage=usage)


def one_answer(request):
    return answer.AnswerSet(answers=[{"number": 1, "answer": "PKR 1", "calculations": []}])


def test_only_haiku_goes_without_a_backup_model():
    client = FakeClient(one_answer)
    for model in (llm.OPUS, llm.SONNET, llm.HAIKU):
        answer.answer_questions(client, b"png", make_reading(), ["Why?"], job=llm.Job(model, "medium"))
    assert ["fallbacks" in r for r in client.requests] == [True, True, False]
    assert [r["output_config"] for r in client.requests] == [{"effort": "medium"}] * 3


def test_bill_is_identical_and_cached_before_the_question():
    client = FakeClient(one_answer)
    for question in ("Why so high?", "When is it due?"):
        answer.answer_questions(client, b"png", make_reading(), [question], reuse_bill=True)
    first, second = (r["messages"][0]["content"] for r in client.requests)
    assert first[:2] == second[:2] and first[2] != second[2]
    assert first[1]["cache_control"] == {"type": "ephemeral"}
    assert "Why so high?" not in first[1]["text"]


def test_one_off_requests_do_not_pay_to_write_the_cache():
    client = FakeClient(one_answer)
    answer.answer_questions(client, b"png", make_reading(), ["Why?"])
    assert "cache_control" not in str(client.requests)


def test_numbers_reads_urdu_digits():
    assert compare.numbers("PKR ۳٬۴۳۰٫۲۴ and 1,234.50, 88") == [3430.24, 1234.5, 88]


def test_cost_uses_each_token_price():
    row = {"input": 1_000_000, "cache_write": 1_000_000, "cache_read": 1_000_000, "output": 1_000_000}
    assert compare.cost({"usage": [row, None]}, llm.OPUS) == 29.2


def test_wrong_and_right_answers_are_told_apart():
    reading = make_reading()
    right = {"Q1": "A standard connection", "Q2": "239", "Q3": "0", "Q4": "PKR 3,700.00", "Q5": "88 fewer", "Q6": "239"}
    assert "Q5" not in compare.wrong_answers(right, reading)
    assert "Q5" in compare.wrong_answers(right | {"Q5": "87 fewer"}, reading)


def test_saved_results_are_not_paid_for_twice(tmp_path):
    calls = []

    def task(log):
        calls.append(1)
        log(None)
        return "result"

    for _ in range(2):
        assert compare.run_one(task, tmp_path / "a" / "b.json")["result"] == "result"
    assert len(calls) == 1


def test_api_problems_are_tried_again(tmp_path):
    def task(log):
        raise ServiceError("Rate limit")

    path = tmp_path / "a" / "b.json"
    assert compare.run_one(task, path)["error"] == "Rate limit"
    assert not path.exists()


def test_reading_round_trips_through_saved_json():
    reading = make_reading()
    assert BillReading.model_validate(reading.model_dump()) == reading
