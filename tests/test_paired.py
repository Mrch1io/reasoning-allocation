from itertools import product

import pytest

from experiments.continuation import paired, run
from experiments.continuation.analyze import RESULTS, read_scores


def test_recorded_pairs():
    scores = read_scores(RESULTS)
    winners = paired.selected(scores)
    assert len(winners) == 76
    assert list(winners.values()).count("A") == 45
    rows = paired.read_pairs(paired.PAIRED, winners)
    assert list(map(sum, zip(*rows))) == [370, 280, 176, 176]
    gaps = [a - b for a, b, _, _ in rows]
    assert sum(g > 0 for g in gaps) == 44
    assert gaps.count(0) == 16
    assert paired.swap_pvalue(gaps) == 53046829687321 / 2**60
    assert paired.gains(scores, winners, gaps) == pytest.approx((90 / 15360, 58 / 15360))


@pytest.mark.parametrize("gaps", [[0, 0], [8, -1, 0, 2], [-3, 1, -2], [1, -1, 1, -1]])
def test_swaps_match_enumeration(gaps):
    totals = [sum(row) for row in product(*[(g, -g) for g in gaps])]
    right = sum(t >= sum(gaps) for t in totals)
    both = sum(abs(t) >= abs(sum(gaps)) for t in totals)
    assert paired.swap_pvalue(gaps) == right / len(totals)
    assert paired.swap_pvalue(gaps, two_sided=True) == both / len(totals)


@pytest.mark.parametrize("rows", ["", "x,1,2,3,4\nx,1,2,3,4\n", "y,1,2,3,4\n",
                                  "x,9,0,0,0\n", "x,0,0,0\n", "x,-1,2,3,4\n"])
def test_invalid_pairs(tmp_path, rows):
    path = tmp_path / "paired.csv"
    path.write_text(",".join(paired.PAIRED_COLUMNS) + "\n" + rows, encoding="utf-8")
    with pytest.raises(ValueError):
        paired.read_pairs(path, {"x": "B"})


def test_paired_seeds_and_alternating_order():
    order = [list(run.keys(["x"], rep, "validation")) for rep in range(8)]
    assert order == [order[0], order[0][::-1]] * 4
    for rep, keys in enumerate(order):
        assert len({run.seed("validation", *key, "reason", rep) for key in keys}) == 1
        assert len({run.seed("negative", *key, "restart", rep) for key in keys}) == 2


def test_prompt_only_restarts(monkeypatch):
    scores = {("x", "A"): (1, 0, 0), ("x", "B"): (0, 1, 0),
              ("y", "A"): (0, 0, 1), ("y", "B"): (1, 1, 0)}
    states = {("x", "A"): [7] + [1] * 256, ("x", "B"): [7] + [2] * 256}
    monkeypatch.setattr(run, "read_scores", lambda path: scores)
    monkeypatch.setattr(run, "paired_prefixes", lambda tok, items, order: states)

    def draw(tok, inputs, rep, send, *, restart):
        assert inputs == ({key: [7] for key in states} if restart else states)
        assert list(inputs) == list(run.keys(["x"], rep, "validation"))
        for key in inputs:
            yield key, 3 if restart or key[1] == "B" else 2

    monkeypatch.setattr(run, "draw", draw)
    rows = list(run.repeat_pairs(None, [("x", "", "3"), ("y", "", "0")]))
    assert rows == [("x", 0, 8, 8, 8)]


def test_changed_prefixes_stop_the_retest(monkeypatch):
    states = {("x", "A"): [1] * 256, ("x", "B"): [2] * 256}
    monkeypatch.setattr(run, "sample_prefixes", lambda tok, block: states)
    with pytest.raises(ValueError, match="prefixes differ"):
        run.paired_prefixes(None, [("x", "", "1")], ["x"])


def test_cannot_overwrite_paired_scores(monkeypatch):
    monkeypatch.setattr("sys.argv", ["run", "--paired", str(paired.PAIRED)])
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2
