import pytest

from experiments.continuation import run
from experiments.continuation.analyze import COLUMNS, RESULTS, counts, read_scores


def test_recorded_scores():
    scores = read_scores(RESULTS)
    assert len(scores) == 960
    assert counts(scores) == {
        (0, 0): 393, (0, 1): 63, (0, 2): 232,
        (1, 0): 10, (1, 1): 21, (1, 2): 241,
    }
    assert [sum(column) for column in zip(*scores.values())] == [272, 517, 513]


@pytest.mark.parametrize("rows", [
    "x,A,1,0,1\n",
    "x,A,1,0,1\nx,A,0,1,0\n",
    "x,A,1,0,1\nx,B,0,2,0\n",
    "x,A,1,0,1\nx,B,0,1\n",
])
def test_incomplete_or_invalid_scores(tmp_path, rows):
    path = tmp_path / "results.csv"
    path.write_text(",".join(COLUMNS) + "\n" + rows, encoding="utf-8")
    with pytest.raises(ValueError):
        read_scores(path)


class ToyTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [1, 2]

    def decode(self, ids, skip_special_tokens):
        return "".join(chr(i) for i in ids if i not in run.EOS)


def test_both_draws_start_at_the_prefix(monkeypatch):
    prefixes = {("x", "A"): [65] * 256, ("x", "B"): [66] * 256}
    draws = []

    def batch(phase, rep, inputs, limit, sample=False):
        if phase == "prefix":
            return prefixes
        if phase == "now":
            return {key: [ord("8")] for key in inputs}
        if phase == "reason":
            draws.append(inputs)
            return {
                ("x", "A"): [run.STOP],
                ("x", "B"): [*map(ord, "\nFINAL: 7"), run.EOS[0]],
            }
        if phase == "reason_answer":
            assert list(inputs) == [("x", "A")]
            assert inputs["x", "A"][-4:] == [run.STOP] + run.SHORT
            return {("x", "A"): [ord("7") + rep]}

    monkeypatch.setattr(run, "flush", lambda: None)
    monkeypatch.setattr(run, "batch", batch)
    rows = list(run.sample_block(ToyTokenizer(), [("x", "What is 3 + 4?", "7")]))
    assert rows == [("x", "A", 0, 1, 0), ("x", "B", 0, 1, 1)]
    expected = {key: [1, 2] + ids for key, ids in prefixes.items()}
    assert draws == [expected, expected]
    assert list(draws[0]) == list(reversed(draws[1]))


def test_cannot_overwrite_scores(monkeypatch):
    monkeypatch.setattr("sys.argv", ["run", str(RESULTS)])
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2
