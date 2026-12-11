from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import random
import re
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot import number

MATH500_URL = (
    "https://huggingface.co/datasets/HuggingFaceH4/MATH-500"
    "/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
)
QUOTAS = {3: 13, 4: 13, 5: 14}
SEED = 42


def parse_rational(raw: str) -> str | None:
    s = raw.strip().strip("$").strip()
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    m = re.fullmatch(r"([+-]?)\\(?:d|t)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}", s)
    if m:
        sign, num, den = m.groups()
        if int(den) == 0:
            return None
        val = Fraction(int(num), int(den))
        if sign == "-":
            val = -val
        s = f"{val.numerator}/{val.denominator}" if val.denominator != 1 else str(val.numerator)
    try:
        number(s)
    except (ValueError, ZeroDivisionError):
        return None
    return s


def main() -> None:
    with urlopen(MATH500_URL, timeout=30) as resp:
        rows = [json.loads(line) for line in resp.read().decode("utf-8").splitlines() if line.strip()]

    by_level = defaultdict(list)
    for row in rows:
        level = row["level"]
        if level not in QUOTAS or "[asy]" in row["problem"]:
            continue
        ans = parse_rational(row["answer"])
        if ans is None:
            continue
        by_level[level].append({
            "id": row["unique_id"].removesuffix(".json").replace("/", "-"),
            "question": row["problem"].strip(),
            "answer": ans,
            "subject": row["subject"],
            "level": level,
        })

    rng = random.Random(SEED)
    dev = []
    for level, k in sorted(QUOTAS.items()):
        picked = rng.sample(by_level[level], k)
        dev.extend(picked)

    out = Path(__file__).resolve().parents[1] / "data" / "dev.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev).encode("utf-8")
    if out.exists():
        if out.read_bytes() == payload:
            print(f"unchanged ({len(dev)} problems) -> {out}")
            return
        raise SystemExit(f"refusing to overwrite existing {out} (content differs)")
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(payload)
    print(f"saved {len(dev)} problems -> {out}")


if __name__ == "__main__":
    main()
