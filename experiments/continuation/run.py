"""Sample Qwen3-8B continuations or repeat the comparison on the selected pairs."""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
from collections import Counter, defaultdict
from functools import partial
from itertools import batched
from pathlib import Path
from urllib.request import Request, urlopen

import pilot
from scripts.build_dev_set import parse_rational
from .analyze import COLUMNS, RESULTS, read_scores
from .paired import DRAWS, PAIRED_COLUMNS, selected

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DATA = ("https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/"
        "21a5633873b6a120296cce3e2df9d5550074f4a3")
SERVER = "http://127.0.0.1:30000"
SEED = 2026121401
EOS = (151645, 151643)
STOP = 151668
CUE = [198, STOP, 198, 98848, 25]
SHORT = [198, 98848, 25]


def problems():
    import pyarrow.parquet as pq

    # Use just the IDs and their order. Read the questions and solutions from MATH.
    ids = list(dict.fromkeys(pid for pid, _ in read_scores(RESULTS)))
    rows = defaultdict(list)
    for pid in ids:
        split, subject, index = pid.split("-")
        if split != "train" or not re.fullmatch("[a-z_]+", subject):
            raise ValueError(pid)
        rows[subject].append((pid, int(index)))

    items = {}
    for subject, indices in rows.items():
        with urlopen(f"{DATA}/{subject}/train-00000-of-00001.parquet", timeout=60) as response:
            table = pq.read_table(io.BytesIO(response.read()), columns=["problem", "solution"],
                                  use_threads=False)
        for pid, index in indices:
            solution = table["solution"][index].as_py()
            box, = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", solution)
            answer = parse_rational(box)
            if answer is None:
                raise ValueError(f"No numeric answer for {pid}")
            items[pid] = (pid, table["problem"][index].as_py().strip(), answer)

    ordered = [items[pid] for pid in ids]
    digest = hashlib.sha256(json.dumps(ordered).encode()).hexdigest()
    if digest != "f34680584f60127cf7b57bc7b1042c35ef67004bb0086b5e039dc8dec9e9a7cc":
        raise ValueError("Questions, answers or order differ from the original run")
    return ordered


def tokenizer():
    from transformers import AutoTokenizer

    server = pilot.SGLangBackend(SERVER)
    server.verify_identity(MODEL, REVISION)
    settings = server._request("/server_info")
    expected = dict(version="0.5.16", dtype="bfloat16", attention_backend="triton",
                    sampling_backend="pytorch", enable_deterministic_inference=True,
                    disable_radix_cache=False, random_seed=20261122, context_length=4096,
                    max_running_requests=16, quantization=None)
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"Expected {key}={value}, got {settings.get(key)}")

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    for text, ids in [("\n</think>\nFINAL:", CUE), ("\nFINAL:", SHORT), ("</think>", [STOP])]:
        if tok.encode(text, add_special_tokens=False) != ids:
            raise ValueError(f"Unexpected token IDs for {text!r}")
    return tok


def prompt(tok, question):
    text = question + "\nSolve step by step. End your answer with one line: FINAL: <number>."
    encoded = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                      return_dict=False, add_generation_prompt=True, enable_thinking=True)
    return encoded


def post(path, payload):
    # The pilot handles one request at a time. Here the batch order is part of the run.
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("SGLANG_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    request = Request(SERVER + path, data=json.dumps(payload).encode(), headers=headers)
    with urlopen(request, timeout=240) as response:
        return response.read()


def flush():
    if b"Cache flushed" not in post("/flush_cache", {}):
        raise RuntimeError("SGLang could not clear its cache")


def seed(stage, pid, side, phase, rep):
    if stage == "negative":
        return pilot.seed_for(2026121603, stage, pid, side, phase, rep)
    if stage == "validation" and phase == "reason":
        side = "paired"
    return pilot.seed_for(SEED, stage, pid, side, phase, rep)


def batch(phase, rep, inputs, limit, sample=False, *, stage="screen"):
    if not inputs:
        return {}
    params = [
        dict(max_new_tokens=limit, sampling_seed=seed(stage, pid, side, phase, rep),
             temperature=0.6 if sample else 0.0, top_p=0.95, top_k=20, min_p=0,
             stop_token_ids=[STOP] if sample else [], ignore_eos=False, no_stop_trim=True,
             skip_special_tokens=False)
        for pid, side in inputs
    ]
    payload = dict(input_ids=list(inputs.values()), sampling_params=params, stream=False)
    results = json.loads(post("/generate", payload))
    if isinstance(results, dict):
        results = [results]

    outputs = {}
    for (key, tokens), result in zip(inputs.items(), results, strict=True):
        meta, ids = result["meta_info"], result["output_ids"]
        if meta["finish_reason"]["type"] not in ("length", "stop") or not 0 < len(ids) <= limit:
            raise ValueError(f"Incomplete generation for {key} in {phase}")
        if meta["prompt_tokens"] != len(tokens) or meta["completion_tokens"] != len(ids):
            raise ValueError(f"Token count mismatch for {key} in {phase}")
        cached = meta["cached_tokens"]
        if not 0 <= cached < len(tokens) or (sample and cached != len(tokens) - 1):
            raise ValueError(f"Unexpected cache hit for {key} in {phase}")
        if phase.endswith("_answer"):
            cue = CUE if tokens[-len(CUE):] == CUE else SHORT
            if cached < len(tokens) - len(cue):
                raise ValueError(f"Uncached reasoning tokens for {key}")
        outputs[key] = ids
    return outputs


def keys(ids, rep, stage="screen"):
    for pid in ids:
        start = pilot.seed_for(SEED, "order", stage, pid) & 1
        for side in ("AB" if start == rep % 2 else "BA"):
            yield pid, side


def draw(tok, states, rep, send, *, restart=False):
    # Rebuild the cache from the same tokens for every draw. The answer never enters the prefix.
    flush()
    if restart:
        send("prime", rep, {(pid, "-"): ids for (pid, _), ids in states.items()}, 1)
    else:
        send("warm", rep, {key: ids + CUE for key, ids in states.items()}, 1)
    phase = "restart" if restart else "reason"
    tails = send(phase, rep, states, 512, sample=True)
    prompts = {}
    for key, tail in tails.items():
        if tail[-1] not in EOS:
            prompts[key] = states[key] + tail + (SHORT if tail[-1] == STOP else CUE)
    answers = send(phase + "_answer", rep, prompts, 64)

    for key, tail in tails.items():
        if key in answers:
            text = "FINAL:" + tok.decode(answers[key], skip_special_tokens=True)
        else:
            text = tok.decode(tail if restart else states[key][-256:] + tail, skip_special_tokens=True)
        yield key, pilot.extract_answer(text)


def sample_prefixes(tok, questions):
    prompts = {pid: prompt(tok, text) for pid, text, _ in questions}
    flush()
    batch("prime", 0, {(pid, "-"): ids for pid, ids in prompts.items()}, 1)
    inputs = {key: prompts[key[0]] for key in keys(prompts, 0)}
    prefixes = batch("prefix", 0, inputs, 256, sample=True)
    for pid in prompts:
        a, b = (prefixes[pid, side] for side in "AB")
        if a == b or any(len(x) != 256 or x[-1] in EOS + (STOP,) for x in (a, b)):
            raise ValueError(f"Expected two distinct, unfinished prefixes for {pid}")
    return {key: inputs[key] + ids for key, ids in prefixes.items()}


def sample_block(tok, questions):
    states = sample_prefixes(tok, questions)
    ids = [pid for pid, _, _ in questions]
    flush()
    now = batch("now", 0, {key: ids + CUE for key, ids in states.items()}, 64)
    answers = [{key: pilot.extract_answer("FINAL:" + tok.decode(ids, skip_special_tokens=True))
                for key, ids in now.items()}]
    for rep in range(2):
        ordered = {key: states[key] for key in keys(ids, rep)}
        answers.append(dict(draw(tok, ordered, rep, batch)))

    for pid, _, target in questions:
        gold = pilot.number(target)
        for side in "AB":
            yield pid, side, *(int(result[pid, side] == gold) for result in answers)


def paired_prefixes(tok, items, order):
    # Rebuild each prefix with the same neighbors in the batch.
    wanted = set(order)
    states = {}
    for block in batched(items, 8):
        if any(pid in wanted for pid, _, _ in block):
            for key, ids in sample_prefixes(tok, block).items():
                if key[0] in wanted:
                    states[key] = ids
    inputs = [states[pid, side] for pid in order for side in "AB"]
    digest = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
    if digest != "b54f52e1cfdd7bda2ef6b5fda071d4eb8ff728fa8ab39b37415c05d00a7bec95":
        raise ValueError("Selected prefixes differ from the original run")
    return states


def repeat_pairs(tok, items):
    winners = selected(read_scores(RESULTS))
    order = list(winners)
    random.Random(SEED + 1).shuffle(order)
    states = paired_prefixes(tok, items, order)
    gold = {pid: pilot.number(target) for pid, _, target in items if pid in winners}
    counts = Counter()
    for stage in ("validation", "negative"):
        restart = stage == "negative"
        send = partial(batch, stage=stage)
        for group in batched(order, 8):
            prompts = {pid: states[pid, "A"][:-256] for pid in group} if restart else {}
            for rep in range(DRAWS):
                ordered = {k: prompts[k[0]] if restart else states[k]
                           for k in keys(group, rep, "validation")}
                for (pid, side), answer in draw(tok, ordered, rep, send, restart=restart):
                    counts[stage, pid, side] += int(answer == gold[pid])

    for pid in winners:
        yield pid, *(counts[stage, pid, side] for stage in ("validation", "negative") for side in "AB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New CSV file, e.g. runs/continuation.csv")
    parser.add_argument("--paired", action="store_true", help="Retest pairs selected from results.csv")
    args = parser.parse_args()
    output = args.output
    if output.exists():
        parser.error(f"{output} already exists")
    tok = tokenizer()
    items = problems()
    if args.paired:
        scores = list(repeat_pairs(tok, items))
    else:
        scores = []
        for block in batched(items, 8):
            scores.extend(sample_block(tok, block))
            print(f"{len(scores)} of {2 * len(items)} prefixes scored", flush=True)

    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(PAIRED_COLUMNS if args.paired else COLUMNS)
        writer.writerows(scores)


if __name__ == "__main__":
    main()
