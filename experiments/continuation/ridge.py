"""Pick one prefix to continue and score both answers."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

from .analyze import RESULTS, read_scores
from .features import FEATURES, read_features

FOLDS = 5
PENALTY = 0.1
COLUMNS = ("problem_id", "fold", "gain_a_minus_b", "continue_a_minus_b", "stop_b_minus_a")


def fold(pid):
    return int.from_bytes(hashlib.sha256(pid.encode()).digest()[:4], "big") % FOLDS


def targets(scores, pid):
    now_a, a1, a2 = scores[pid, "A"]
    now_b, b1, b2 = scores[pid, "B"]
    continued = (a1 + a2 - b1 - b2) / 2
    # Continuing A leaves B to answer immediately.
    stopped = now_b - now_a
    return continued + stopped, continued, stopped


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def fit(features, labels, train):
    n = len(train)
    if not n:
        raise ValueError("Empty training fold")
    columns = list(zip(*(features[p] for p in train), strict=True))
    scales = [math.sqrt(dot(c, c) / n) or 1.0 for c in columns]
    x = [[v / s for v in c] for c, s in zip(columns, scales)]
    y = list(zip(*(labels[p] for p in train), strict=True))

    # One 7x7 ridge system with three right-hand sides. The penalty keeps
    # every pivot positive even when two features are identical.
    matrix = [[dot(a, b) for b in x + y] for a in x]
    for i, row in enumerate(matrix):
        row[i] += n * PENALTY
    for i, row in enumerate(matrix):
        pivot = row[i]
        row[:] = [v / pivot for v in row]
        for j, other in enumerate(matrix):
            if i != j:
                factor = other[i]
                other[:] = [v - factor * w for v, w in zip(other, row)]

    coefficients = zip(*(row[len(x):] for row in matrix))
    return [tuple(v / s for v, s in zip(col, scales)) for col in coefficients]


def cross_validate(features, scores):
    if not features or scores.keys() != {(pid, side) for pid in features for side in "AB"}:
        raise ValueError("Features and scores must cover the same pairs")
    ids = sorted(features)
    labels = {p: targets(scores, p) for p in ids}
    folds = {p: fold(p) for p in ids}
    predictions = {}
    for k in range(FOLDS):
        train = [p for p in ids if folds[p] != k]
        weights = fit(features, labels, train)
        for p in ids:
            if folds[p] == k:
                predictions[p] = tuple(dot(features[p], w) for w in weights)
    return predictions


def sign(value):
    return (value > 0) - (value < 0)


def evaluate(scores, predictions):
    continued = stopped = 0.0
    for pid, prediction in predictions.items():
        a, a1, a2 = scores[pid, "A"]
        b, b1, b2 = scores[pid, "B"]
        # Average the two assignments for a tie or a fair coin.
        pick_a = (1 + sign(prediction)) / 2
        continued += (pick_a * (a1 + a2) + (1 - pick_a) * (b1 + b2)) / 2
        stopped += pick_a * b + (1 - pick_a) * a
    return continued, stopped


def fold_gains(scores, predictions):
    # A coin flip takes the same side half the time.
    gains = [0.0] * FOLDS
    for pid, (gain, _, _) in predictions.items():
        gains[fold(pid)] += sign(gain) * targets(scores, pid)[0] / 2
    return gains


def write_predictions(predictions, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for pid in sorted(predictions):
            writer.writerow((pid, fold(pid), *predictions[pid]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--output", type=Path, help="Write the out-of-fold predictions to a new CSV")
    args = parser.parse_args()
    scores = read_scores(RESULTS)
    predictions = cross_validate(read_features(args.features), scores)
    if args.output:
        write_predictions(predictions, args.output)

    baseline = sum(evaluate(scores, dict.fromkeys(predictions, 0)))
    print(f"{len(predictions)} problems, {len(scores)} answers, {FOLDS} folds")
    print("Rule                 Continued    Stopped    Total    vs random")

    def report(name, values):
        continued, stopped = evaluate(scores, values)
        total = continued + stopped
        delta = 100 * (total - baseline) / len(scores)
        print(f"{name:20} {continued:9.1f} {stopped:10.1f} {total:8.1f} {delta:+10.3f} pp")

    for name, choice in (("Random", 0), ("Always A", 1), ("Always B", -1)):
        report(name, dict.fromkeys(predictions, choice))
    for i, name in enumerate(("Gain", "Continuation only", "Stop only")):
        report(name, {p: row[i] for p, row in predictions.items()})
    print("Extra correct answers by fold (gain vs random):",
          " ".join(f"{v:+.2f}" for v in fold_gains(scores, predictions)))


if __name__ == "__main__":
    main()
