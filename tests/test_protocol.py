import json
from fractions import Fraction

import pytest

from backends import Generation
from pilot import Journal, extract_answer, load_problems, number, run_problem, seed_for


def tokens(text):
    return tuple(map(ord, text))


class CharacterTokenizer:
    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(chr(token) for token in token_ids if token != 0 or not skip_special_tokens)


class ScriptedBackend:
    def __init__(self, prefix="work ", future="step", future_finish="length"):
        self.prefix = tokens(prefix)
        self.future = tokens(future)
        self.future_finish = future_finish
        self.requests = []

    def generate(self, input_ids, max_new_tokens, seed, stop_token_ids=(), temperature=0.6):
        self.requests.append((input_ids, max_new_tokens, seed, stop_token_ids, temperature))
        if len(self.requests) == 1:
            result, finish = self.prefix, "length"
        elif temperature == 0:
            result, finish = tokens(" 7"), "length"
        else:
            result, finish = self.future, self.future_finish
        return Generation(result, len(result) / 10, finish, len(input_ids), {})


@pytest.fixture
def config():
    return {"prefix_tokens": 5, "future_tokens": 4, "answer_tokens": 2,
            "repeats": 2, "seed": 17}


@pytest.mark.parametrize(("value", "expected"), [
    ("-7/12", Fraction(-7, 12)), ("0.125", Fraction(1, 8)),
    ("+4", Fraction(4)), (".5", Fraction(1, 2)), ("1.5/3", Fraction(1, 2)),
])
def test_numeric_answers_are_exact(value, expected):
    assert number(value) == expected


@pytest.mark.parametrize("text", ["FINAL: 1/0", "FINAL: nan", "FINAL: 3 apples",
                                      "FINAL: 1\nFINAL: 2", "The answer is 7", "FINAL:"])
def test_invalid_or_ambiguous_answers_are_not_guessed(text):
    assert extract_answer(text) is None


def test_only_explicit_final_answer_is_graded():
    assert extract_answer("First I tried 3 and then 5.\nFINAL: -7/12") == Fraction(-7, 12)


def test_dataset_rejects_duplicate_ids_and_bad_gold(tmp_path):
    path = tmp_path / "data.jsonl"
    problem = {"id": "same", "question": "Question?", "answer": "7"}
    path.write_text(json.dumps(problem) + "\n" + json.dumps(problem), encoding="utf-8")
    with pytest.raises(ValueError, match="distinct"):
        load_problems(path)
    problem["answer"] = "not numeric"
    path.write_text(json.dumps(problem), encoding="utf-8")
    with pytest.raises(ValueError, match="numeric"):
        load_problems(path)


def test_seed_is_stable_and_action_streams_are_distinct():
    labels = [f"problem-{i}/{repeat}/{action}/{stage}" for i in range(100)
              for repeat in range(4) for action in ("now", "continue", "restart")
              for stage in ("reason", "answer")]
    seeds = [seed_for(17, label) for label in labels]
    assert seeds == [seed_for(17, label) for label in labels]
    assert len(set(seeds)) == len(labels)
    assert all(0 <= seed < 2**31 for seed in seeds)


def test_three_actions_preserve_prefixes_and_charge_future_work(tmp_path, config):
    backend = ScriptedBackend()
    journal = Journal(tmp_path, backend, CharacterTokenizer(), config["seed"])
    prompt, cue = tokens("QUESTION_WITHOUT_GOLD"), tokens("\nFINAL:")
    try:
        checkpoint, rows = run_problem({"id": "p", "answer": "7"}, prompt, cue, (), journal, config)
    finally:
        journal.events.close()
    assert checkpoint["eligible"]
    assert prompt == tokens("QUESTION_WITHOUT_GOLD")
    assert len(rows) == 6
    assert all(row["correct"] and not row["parse_failed"] for row in rows)
    requests = {name: result for name, result in journal.calls}
    events = [json.loads(line) for line in (tmp_path / "generations.jsonl").read_text().splitlines()]
    started = {event["call_id"]: event for event in events if event["event"] == "started"}
    for repeat in range(2):
        continued = started[f"p/{repeat}/continue/reason"]
        restarted = started[f"p/{repeat}/restart/reason"]
        immediate = started[f"p/{repeat}/answer_now/answer"]
        assert continued["input_ids"] == list(prompt + backend.prefix)
        assert restarted["input_ids"] == list(prompt)
        assert immediate["input_ids"] == list(prompt + backend.prefix + cue)
        assert continued["max_new_tokens"] == restarted["max_new_tokens"] == 4
        assert immediate["max_new_tokens"] == 2
    for row in rows:
        assert row["sunk_prefix_tokens"] == 5
        assert row["sunk_prefix_elapsed_s"] == pytest.approx(0.5)
        expected = 2 if row["action"] == "answer_now" else 6
        assert row["future_generated_tokens"] == expected
        assert row["future_generation_elapsed_s"] == pytest.approx(expected / 10)
    assert len(requests) == 11
    assert len({request[2] for request in backend.requests}) == len(backend.requests)


def test_terminal_prefix_is_recorded_without_fabricated_continuations(tmp_path, config):
    backend = ScriptedBackend(prefix="done\0")
    journal = Journal(tmp_path, backend, CharacterTokenizer(), 17, eos_token_ids=(0,))
    try:
        checkpoint, rows = run_problem({"id": "p", "answer": "7"}, (1,), (3,), (), journal, config)
    finally:
        journal.events.close()
    assert not checkpoint["eligible"]
    assert checkpoint["finish_reason"] == "eos"
    assert not rows
    assert len(backend.requests) == 1


def test_natural_eos_never_receives_an_answer_suffix(tmp_path, config):
    config = dict(config, future_tokens=32, repeats=1)
    backend = ScriptedBackend(future="\nFINAL: 7\0", future_finish="stop")
    journal = Journal(tmp_path, backend, CharacterTokenizer(), 17, eos_token_ids=(0,))
    try:
        _, rows = run_problem({"id": "p", "answer": "7"}, (1,), (3,), (), journal, config)
    finally:
        journal.events.close()
    assert len(backend.requests) == 4
    assert all(row["correct"] for row in rows)
    for row in rows:
        if row["action"] != "answer_now":
            assert row["answer_source"] == "natural_completion"
            assert row["future_generated_tokens"] == len(backend.future)


def test_natural_completion_can_finish_a_marker_started_in_prefix(tmp_path, config):
    config = dict(config, prefix_tokens=6, repeats=1)
    backend = ScriptedBackend(prefix="FINAL:", future="7\0", future_finish="stop")
    journal = Journal(tmp_path, backend, CharacterTokenizer(), 17, eos_token_ids=(0,))
    try:
        _, rows = run_problem({"id": "p", "answer": "7"}, (1,), (3,), (), journal, config)
    finally:
        journal.events.close()
    continued = next(row for row in rows if row["action"] == "continue")
    assert continued["correct"]
    assert continued["answer_text"] == "FINAL:7"
    assert continued["answer_source"] == "natural_completion"


def test_reasoning_end_delimiter_is_not_appended_twice(tmp_path, config):
    end_id = 9000
    backend = ScriptedBackend(future="s" + chr(end_id), future_finish="stop")
    journal = Journal(tmp_path, backend, CharacterTokenizer(), 17)
    cue, finished_cue = (end_id,) + tokens("\nFINAL:"), tokens("\nFINAL:")
    try:
        _, rows = run_problem({"id": "p", "answer": "7"}, (1,), cue, (end_id,),
                              journal, config, finished_answer_cue=finished_cue)
    finally:
        journal.events.close()
    assert all(row["correct"] for row in rows)
    answer_requests = [request for request in backend.requests if request[-1] == 0]
    assert len(answer_requests) == 6
    assert all(request[0].count(end_id) == 1 for request in answer_requests)


def test_failure_is_persisted_and_reraised(tmp_path):
    class FailingBackend:
        def generate(self, *args):
            raise TimeoutError("inference deadline")
    journal = Journal(tmp_path, FailingBackend(), CharacterTokenizer(), 17)
    try:
        with pytest.raises(TimeoutError, match="deadline"):
            journal.generate("bad", (1,), 3)
    finally:
        journal.events.close()
    events = [json.loads(line) for line in (tmp_path / "generations.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["started", "failed"]
    assert events[-1]["error_type"] == "TimeoutError"
    assert events[-1]["input_ids"] == [1]
    assert not journal.calls


def test_journal_never_overwrites_a_previous_run(tmp_path):
    path = tmp_path / "generations.jsonl"
    path.write_text("preserved historical result\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        Journal(tmp_path, ScriptedBackend(), CharacterTokenizer(), 17)
    assert path.read_text(encoding="utf-8") == "preserved historical result\n"


def test_backend_token_budget_violation_fails_before_scoring(tmp_path):
    backend = ScriptedBackend(prefix="too long")
    journal = Journal(tmp_path, backend, CharacterTokenizer(), 17)
    try:
        with pytest.raises(ValueError, match="token accounting"):
            journal.generate("bad-count", (1,), 2)
    finally:
        journal.events.close()
    assert not journal.calls
