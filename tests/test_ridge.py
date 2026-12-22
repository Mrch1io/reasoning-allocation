import csv
from collections import Counter

import pytest

from experiments.continuation import features, ridge
from experiments.continuation.analyze import RESULTS, read_scores


def test_repetition_counts():
    ids = list(range(256))
    assert features.prefix_features(ids) == (0, 0, 0, 0, 0, 0, 1 / 256)
    assert features.prefix_features(ids[:192] + ids[:64])[4:] == (1, 0, 1 / 256)
    same = [7] * 256
    assert features.prefix_features(same) == (
        1 - 1 / 256, 1 - 1 / 255, 1 - 1 / 254, 1 - 1 / 253, 1, 63 / 64, 1)
    assert features.difference(ids, same) == tuple(-v for v in features.difference(same, ids))


@pytest.mark.parametrize("tokens", [[1] * 255, [2] * 257, [-1] * 256, [1.5] * 256])
def test_invalid_prefix(tokens):
    with pytest.raises(ValueError):
        features.prefix_features(tokens)


def test_unmatched_prefixes_leave_no_file(tmp_path):
    path = tmp_path / "features.csv"
    with pytest.raises(ValueError, match="prefixes differ"):
        features.write_features([("x", [1] * 256, [2] * 256)], path)
    assert not path.exists()


@pytest.mark.parametrize("row", ["x,0,0,0,0,0,0,0,1", "x,0,0,0,0,0,0,nan", "y,0,0,0,0,0,0,0"])
def test_bad_feature_rows(tmp_path, row):
    path = tmp_path / "features.csv"
    path.write_text(",".join(features.COLUMNS) + "\ny,0,0,0,0,0,0,0\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        features.read_features(path)


def test_ridge_with_redundant_features():
    x = {"a": (2, 2, 0), "b": (-2, -2, 0)}
    y = {"a": (1, 0, 1), "b": (-1, 0, -1)}
    gain, continued, stopped = ridge.fit(x, y, ["a", "b"])
    assert gain == pytest.approx((1 / 4.2, 1 / 4.2, 0))
    assert gain == stopped
    assert continued == (0, 0, 0)


def test_both_continuations_correct_but_only_b_needed_one():
    scores = {("x", "A"): (1, 1, 1), ("x", "B"): (0, 1, 1)}
    assert ridge.targets(scores, "x") == (-1, 0, -1)
    assert ridge.evaluate(scores, {"x": -1}) == (1, 1)
    assert ridge.evaluate(scores, {"x": 1}) == (1, 0)
    assert ridge.evaluate(scores, {"x": 0}) == (1, .5)


def test_held_out_labels_and_scaling():
    x = features.read_features(features.FEATURES)
    scores = read_scores(RESULTS)
    before = ridge.cross_validate(x, scores)
    held_out = [p for p in x if ridge.fold(p) == 0]
    for p in held_out:
        for side in "AB":
            scores[p, side] = (0, 0, 0)
    # An extreme value in one test row must not affect the rest of its fold.
    x[held_out[0]] = (1.0,) * 7
    after = ridge.cross_validate(x, scores)
    assert all(before[p] == after[p] for p in held_out[1:])


def test_recorded_predictions(tmp_path):
    x = features.read_features(features.FEATURES)
    scores = read_scores(RESULTS)
    predictions = ridge.cross_validate(x, scores)
    assert Counter(map(ridge.fold, predictions)) == {0: 104, 1: 96, 2: 98, 3: 100, 4: 82}
    assert ridge.fold_gains(scores, predictions) == [-.5, 1.25, 3.5, 1.75, -.5]
    assert ridge.evaluate(scores, dict.fromkeys(x, 0)) == (257.5, 136)
    for i, expected in enumerate([(264, 135), (263, 135), (259, 132)]):
        assert ridge.evaluate(scores, {p: row[i] for p, row in predictions.items()}) == expected

    path = tmp_path / "predictions.csv"
    ridge.write_predictions(predictions, path)
    with pytest.raises(FileExistsError):
        ridge.write_predictions(predictions, path)
    reference = features.FEATURES.with_name("predictions.csv")
    with reference.open(encoding="utf-8") as old, path.open(encoding="utf-8") as new:
        a, b = csv.reader(old), csv.reader(new)
        assert next(a) == next(b) == list(ridge.COLUMNS)
        for saved, current in zip(a, b, strict=True):
            assert saved[:2] == current[:2]
            assert list(map(float, saved[2:])) == pytest.approx(list(map(float, current[2:])), abs=1e-13)
