"""Compare the two prefixes again, keeping all eight draws for a problem together."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from .analyze import RESULTS, read_scores

DRAWS = 8
PAIRED = Path(__file__).with_name("paired.csv")
PAIRED_COLUMNS = ("problem_id", "continue_a", "continue_b", "restart_a", "restart_b")


def selected(scores):
    winners = {}
    for pid, side in scores:
        if side != "A":
            continue
        a = sum(scores[pid, "A"][1:])
        b = sum(scores[pid, "B"][1:])
        if a != b:
            winners[pid] = "A" if a > b else "B"
    return winners


def read_pairs(path, winners):
    pairs = {}
    allowed = {str(i) for i in range(DRAWS + 1)}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if tuple(next(reader, ())) != PAIRED_COLUMNS:
            raise ValueError(f"Unexpected header in {path}")
        for line, row in enumerate(reader, 2):
            if len(row) != len(PAIRED_COLUMNS) or row[0] in pairs or row[0] not in winners:
                raise ValueError(f"Unexpected or duplicate problem on line {line}")
            pid, *values = row
            if not allowed.issuperset(values):
                raise ValueError(f"Expected counts from 0 to {DRAWS} on line {line}")
            a, b, ra, rb = map(int, values)
            pairs[pid] = (a, b, ra, rb) if winners[pid] == "A" else (b, a, rb, ra)
    if not pairs or pairs.keys() != winners.keys():
        raise ValueError("Expected one row for every non-tied problem")
    return list(pairs.values())


def swap_pvalue(gaps, *, two_sided=False):
    # From the all-positive assignment, each swap subtracts twice the absolute gap.
    weights = [abs(g) for g in gaps if g]
    observed = sum(gaps)
    limit = (sum(weights) - (abs(observed) if two_sided else observed)) // 2
    counts = [1] + [0] * limit
    for w in weights:
        for j in range(limit, w - 1, -1):
            counts[j] += counts[j - w]
    p = sum(counts) / (1 << len(weights))
    return min(1.0, 2 * p) if two_sided else p


def gains(scores, winners, gaps):
    # Continue one prefix and answer immediately on the other. Compared with a
    # coin flip, half the assignments change and both answers count. Ties add zero.
    now = sum(scores[pid, side][0] - scores[pid, "B" if side == "A" else "A"][0]
              for pid, side in winners.items())
    n = len(scores) // 2
    gain = sum(gaps) / (4 * DRAWS * n)
    return gain, gain - now / (4 * n)


def plot(path, gaps, restarts):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    fig.subplots_adjust(left=.095, right=.97, top=.9, bottom=.16, hspace=.48)
    ticks = range(-DRAWS, DRAWS + 1)
    colors = ["#b34b20" if x < 0 else "#a9b9c7" if x == 0 else "#007869" for x in ticks]
    freqs = [Counter(gaps), Counter(restarts)]
    peak = max(max(f.values()) for f in freqs)
    for ax, title, freq in zip(axes, ("Continue each prefix", "Restart from the prompt"), freqs):
        bars = ax.bar(ticks, [freq[x] for x in ticks], color=colors, width=.78)
        ax.bar_label(bars, labels=[str(freq[x]) if freq[x] else "" for x in ticks], padding=3,
                     color="#182f44")
        ax.set_title(title, loc="left", color="#182f44", weight="bold")
        ax.set(ylim=(0, peak * 1.2), ylabel="Problems", xticks=ticks, xlim=(-DRAWS - .6, DRAWS + .6))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#52677b", labelbottom=True)
        ax.grid(axis="y", color="#e3e9ee")
        ax.set_axisbelow(True)
    axes[1].set_xlabel("Difference in correct answers out of 8 (initial winner − other)", labelpad=10)
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=PAIRED)
    parser.add_argument("--plot", type=Path, help="Write a new PNG with Matplotlib")
    args = parser.parse_args()
    scores = read_scores(RESULTS)
    winners = selected(scores)
    pairs = read_pairs(args.csv, winners)
    n = len(scores) // 2
    print(f"{len(pairs)} of {n} problems selected, {len(pairs) * DRAWS} draws per side")
    gaps = [a - b for a, b, _, _ in pairs]
    restarts = [a - b for _, _, a, b in pairs]
    for label, data, col in (("Continue", gaps, 0), ("Restart", restarts, 2)):
        first = sum(r[col] for r in pairs)
        other = first - sum(data)
        wins, losses = sum(g > 0 for g in data), sum(g < 0 for g in data)
        ties = len(data) - wins - losses
        print(f"{label}: {first} vs {other} correct, {wins} wins, {ties} ties, {losses} losses")
    print(f"Continue (one-sided): p = {swap_pvalue(gaps):.8f}")
    print(f"Restart (two-sided): p = {swap_pvalue(restarts, two_sided=True):.8f}")

    gain, net = gains(scores, winners, gaps)
    print(f"Gold ranking vs random across {n} problems, counting both answers")
    print(f"From continuation alone: {100 * gain:+.3f} pp. Including the immediate answer: {100 * net:+.3f} pp.")
    if args.plot:
        plot(args.plot, gaps, restarts)


if __name__ == "__main__":
    main()
