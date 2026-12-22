"""Rebuild the repetition features from the first 256 generated tokens."""

import argparse
import csv
import hashlib
import json
import math
from itertools import batched, groupby
from pathlib import Path

FEATURES = Path(__file__).with_name("features.csv")
COLUMNS = ("problem_id", "rep1", "rep2", "rep3", "rep4", "overlap", "tail", "run")
PREFIX_HASH = "5c714ea53d110ddec689ceab049d3a4d96c6aeb672bf9a6ab348c0eb72c77df4"


def prefix_features(tokens):
    if len(tokens) != 256 or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("Expected 256 generated token IDs")
    repeated = [1 - len(set(zip(*(tokens[i:] for i in range(n))))) / (257 - n)
                for n in range(1, 5)]
    head, tail = set(tokens[:192]), tokens[192:]
    overlap = sum(t in head for t in tail) / 64
    longest = max(sum(1 for _ in run) for _, run in groupby(tokens))
    return (*repeated, overlap, 1 - len(set(tail)) / 64, longest / 256)


def difference(a, b):
    return tuple(x - y for x, y in zip(prefix_features(a), prefix_features(b)))


def read_features(path):
    rows = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if tuple(next(reader, ())) != COLUMNS:
            raise ValueError(f"Unexpected header in {path}")
        for line, row in enumerate(reader, 2):
            if len(row) != len(COLUMNS) or not row[0] or row[0] in rows:
                raise ValueError(f"Invalid or duplicate problem on line {line}")
            values = tuple(map(float, row[1:]))
            if any(not math.isfinite(x) or abs(x) > 1 for x in values):
                raise ValueError(f"Invalid feature on line {line}")
            rows[row[0]] = values
    return rows


def write_features(pairs, path):
    # The scores in results.csv belong to these exact prefixes.
    digest = hashlib.sha256()
    rows = []
    for pid, a, b in pairs:
        rows.append((pid, *difference(a, b)))
        digest.update(json.dumps([pid, a, b], separators=(",", ":")).encode() + b"\n")
    if digest.hexdigest() != PREFIX_HASH:
        raise ValueError("Rebuilt prefixes differ from the original run")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)


def sample_pairs():
    from .run import problems, sample_prefixes, tokenizer

    tok = tokenizer()
    for block in batched(problems(), 8):
        states = sample_prefixes(tok, block)
        for pid, _, _ in block:
            yield pid, states[pid, "A"][-256:], states[pid, "B"][-256:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    if output.exists():
        parser.error(f"{output} already exists")
    write_features(sample_pairs(), output)
