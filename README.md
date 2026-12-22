# Reasoning Allocation

## Two continuations from the same prefix

I ran Qwen3-8B on 480 problems from the MATH training set and saved two
256-token prefixes per problem. I asked for an answer at that point, then
went back to each prefix and sampled two continuations with different seeds.
Each got up to 512 more reasoning tokens. Neither saw the initial answer.

The two runs scored 517 and 513 out of 960. On 84 prefixes, only one run
got the answer right.

| Answer at 256 tokens | Neither continuation correct | One correct | Both correct | Total |
| --- | ---: | ---: | ---: | ---: |
| Wrong | 393 | 63 | 232 | 688 |
| Correct | 10 | 21 | 241 | 272 |

In [results.csv](experiments/continuation/results.csv), A and B mark the
two prefixes for each problem. A score of 1 means an exact numeric match.
Missing or malformed answers count as 0.

Rebuild the table with Python 3.12, no extra packages needed.

```bash
python experiments/continuation/analyze.py
```

<details>
<summary>Run the sampling experiment</summary>

[run.py](experiments/continuation/run.py) uses the IDs in the CSV to fetch
160 problems each from levels 3, 4 and 5. I ran eight problems per batch.
For unfinished attempts, I asked for the final answer with greedy decoding
and a 64-token limit.

```bash
# SGLang 0.5.16
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --dtype bfloat16 --attention-backend triton --sampling-backend pytorch \
  --enable-deterministic-inference --random-seed 20261122 \
  --context-length 4096 --max-running-requests 16 --port 30000
```

```bash
# run.py calls /flush_cache on localhost:30000
uv run --with pyarrow==21.0.0 --with jinja2 python -m experiments.continuation.run runs/continuation.csv
python experiments/continuation/analyze.py runs/continuation.csv
```

</details>

## Does the same prefix win again?

After two continuations per prefix, A and B were tied on 404 of 480 problems.
I took the other 76 and tried eight new seeds, using the same seed for A and B
in each round.

The original winner won again on 44 problems. The other prefix won on 16,
and the remaining 16 were ties. It got 370/608 answers right, compared with
280/608 for the other prefix. Swapping sides by problem, with all eight
draws kept together, gave a one-sided exact p-value of 0.000046.

When I dropped both prefixes and restarted from the question with independent
seeds, both sides scored 176/608. Of course, I already knew the answers when
I picked these 76 pairs. I still don't know how to pick the better prefix
without them.

![Difference in correct answers per problem for continuations and restarts](experiments/continuation/paired.png)

[paired.csv](experiments/continuation/paired.csv) gives the counts out of
eight for A and B. The script gets the initial ranking from `results.csv`.

```bash
python -m experiments.continuation.paired
uv run --with matplotlib python -m experiments.continuation.paired --plot paired.png
```

<details>
<summary>Repeat the sampling with the SGLang server above</summary>

The script rebuilds the selected prefixes in their original batches and
checks their token IDs before sampling.

```bash
# run.py calls /flush_cache on localhost:30000
uv run --with pyarrow==21.0.0 --with jinja2 python -m experiments.continuation.run --paired runs/paired.csv
python -m experiments.continuation.paired runs/paired.csv
```

</details>

## Earlier pilot

[pilot.py](pilot.py) compares answering immediately, continuing and starting
over. It defaults to six [smoke tests](smoke.jsonl). The [40 MATH-500 examples](data/dev.jsonl)
were [sampled separately](scripts/build_dev_set.py) for this pilot.

## Tests

```bash
uv run --group dev python -m pytest -q
```
