"""Count how often the two continuations answered correctly."""

import argparse
import csv
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).with_name("results.csv")
COLUMNS = ("problem_id", "prefix", "answer_now", "continuation_1", "continuation_2")


def read_scores(path):
    scores = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if tuple(next(reader, ())) != COLUMNS:
            raise ValueError(f"Unexpected header in {path}")
        for line, row in enumerate(reader, 2):
            if len(row) != len(COLUMNS) or any(x not in ("0", "1") for x in row[2:]):
                raise ValueError(f"Expected three binary scores on line {line}")
            pid, side, now, first, second = row
            if not pid or side not in ("A", "B") or (pid, side) in scores:
                raise ValueError(f"Invalid or duplicate prefix on line {line}")
            scores[pid, side] = int(now), int(first), int(second)

    if not scores or len(scores) != 2 * len({pid for pid, _ in scores}):
        raise ValueError("Expected two prefixes per problem")
    return scores


def counts(scores):
    return Counter((now, first + second) for now, first, second in scores.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=RESULTS)
    scores = read_scores(parser.parse_args().csv)
    table = counts(scores)
    print("Initial answer    Neither    One    Both    Total")
    for now, label in enumerate(("Wrong", "Correct")):
        neither, one, both = (table[now, n] for n in range(3))
        print(f"{label:16}{neither:9}{one:7}{both:8}{neither + one + both:9}")
    _, first, second = map(sum, zip(*scores.values()))
    print(f"\nDraw 1 got {first} right. Draw 2 got {second} right.")
    print(f"Only one draw was correct on {table[0, 1] + table[1, 1]} prefixes.")


if __name__ == "__main__":
    main()
