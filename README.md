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

With only two tries per prefix, one side could easily get lucky. A and B
tied on 404 of the 480 problems. I took the other 76 and tried eight new
seeds, using the same seed for A and B in each round.

I also ran a control. I kept the A/B labels but dropped both prefixes and
started from the question alone, with eight independent draws per side.

| 76 problems × 8 draws per side | Initial winner | Other side | Gap |
| --- | ---: | ---: | ---: |
| Continue from 256 tokens | 370/608 | 280/608 | +14.80 pp |
| Restart from the question | 176/608 | 176/608 | 0.00 pp |

The original winner won again on 44 problems, lost on 16 and tied on 16.
For the permutation test I swapped the two sides of a problem together
across all eight draws (one-sided exact p = 0.000046).

I used the answer key to pick those 76 pairs and label the winners.
The 14.80-point gap only describes those pairs.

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

## Which prefix gets another 512 tokens?

On [train-algebra-1348](experiments/continuation/results.csv#L726-L727),
A got the answer right at 256 tokens and B got it wrong. All four
continuations were correct. So if I could only continue one prefix, I'd
pick B. A already had the answer.

Could I have picked B without seeing either answer? I tried using just
the first 256 tokens of each prefix, looking at how often the model
repeated itself.

For each of the 480 development problems, I measured the gain from
continuing each prefix as the average of its two continuation scores
minus its immediate score. A ridge regression with seven repetition
features predicted the difference in gain between A and B. I used
five-fold cross-validation, keeping both prefixes of each problem in
the same fold.

Only one prefix got up to 512 more tokens. The other had to answer
immediately. Both answers counted, with the continuation score averaged
over the two draws. For the random baseline, I averaged the scores from
both possible assignments.

| Which prefix to continue | Correct after continuing | Correct at 256 | Total out of 960 |
| --- | ---: | ---: | ---: |
| Flip a coin | 257.5 | 136 | 393.5 |
| Less likely to be right at 256 | 259 | 132 | 391 |
| More likely to be right after continuing | 263 | 135 | 398 |
| Larger predicted gain | 264 | 135 | 399 |

The model [picked B](experiments/continuation/predictions.csv#L21) on that
algebra problem. Across all 480 problems, predicting gain beat a coin flip
by 5.5 correct answers (+0.57 percentage points). It did better in three
folds and worse in two. Predicting continuation accuracy alone came within
one answer.

```bash
python -m experiments.continuation.ridge
```

<details>
<summary>Features and predictions</summary>

[features.csv](experiments/continuation/features.csv) stores A minus B for
each feature. I counted repeated 1- through 4-grams, how often the last 64
tokens appeared in the first 192, repetition within those last 64 tokens,
and the longest run of a single token.

[ridge.py](experiments/continuation/ridge.py) scales each column by its
training-fold RMS and fits without an intercept (λ = 0.1). In
[predictions.csv](experiments/continuation/predictions.csv), a positive
score favors continuing A. A zero gets the coin-flip average.

```bash
python -m experiments.continuation.ridge --output runs/predictions.csv
```

To rebuild the features, [features.py](experiments/continuation/features.py)
checks the sampled token IDs against the original run before writing the CSV.

```bash
# Uses the SGLang server above and calls /flush_cache
uv run --with pyarrow==21.0.0 --with jinja2 python -m experiments.continuation.features runs/features.csv
python -m experiments.continuation.ridge --features runs/features.csv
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
