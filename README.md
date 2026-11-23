# Reasoning Allocation

An independent research pilot on reasoning compute allocation, targeting SGLang-based evaluation.

The research question is: **given a partially completed reasoning attempt, should a model answer now, continue that attempt, or start a fresh one?** The longer-term objective is to improve the number of correct answers delivered within an actual compute or latency budget.

## Relationship to SGLang

[SGLang](https://github.com/sgl-project/sglang) is the intended serving backend for experiments with frozen language models. This repository owns the experimental protocol, action comparisons, answer scoring, and cost accounting.

The native HTTP adapter in [backends.py](backends.py) sends exact token IDs to `/generate` and checks the returned token counts. Before a run, it also checks that the server's reported model, tokenizer, and model revision match the client configuration. See the [SGLang native API documentation](https://docs.sglang.io/docs/basic_usage/native_api).

## Current status

| Component | Status |
| --- | --- |
| Answer-now / continue / restart protocol | Implemented |
| Exact numeric-answer scoring and per-call logging | Implemented |
| Regression tests | 31 passing tests, including local HTTP contract tests |
| Local Transformers CUDA smoke | Completed on two handwritten problems using Qwen3-0.6B-Base |
| Evaluation against a live SGLang server | Pending |
| Learned action-value model and allocation policy | Planned |

The local smoke checks execution and accounting. All six action outcomes in that run were incorrect. It does not establish a reasoning improvement or an inference speedup. The SGLang HTTP tests use a local test server; they do not launch the SGLang engine.

## Experimental protocol

Each problem first produces a reasoning prefix. At an eligible checkpoint, the pilot compares:

| Action | Starting state | Additional reasoning |
| --- | --- | --- |
| `answer_now` | The original prompt and frozen prefix token IDs | None |
| `continue` | The same original prompt and frozen prefix token IDs | Up to the future-token cap |
| `restart` | The original prompt, without the previous attempt | Up to the same future-token cap |

Endpoints that have not reached EOS receive a controlled answer-extraction cue and the same answer-token cap. EOS-completed branches use their natural answer. Scoring accepts one explicit `FINAL: <number>` line and compares integers, decimals, and fractions exactly. Gold answers enter scoring, not generation prompts.

Accounting details:

- Continue and restart share **future token caps**, not necessarily actual token consumption or elapsed time.
- The original prefix is a sunk cost for the next decision and is recorded separately. The run summary counts each executed generation once.
- Prefixes that finish naturally or reach the thinking delimiter before the checkpoint are logged as ineligible for the three-action comparison.
- Generation failures are logged and fail the run. Parse failures remain in the action results.
- Action order varies across repetitions. The default two repetitions do not form a fully balanced timing experiment.
- Local Transformers calls re-prefill the complete prefix. SGLang timing includes HTTP, queueing, and server-managed cache behavior.

The default [smoke.jsonl](smoke.jsonl) contains six handwritten protocol fixtures. It is not a research benchmark.

## Run the tests

Use Git, Python 3.12, and [uv](https://docs.astral.sh/uv/guides/projects/):

```bash
git clone https://github.com/Mrch1io/reasoning-allocation.git
cd reasoning-allocation
uv sync --python 3.12 --group dev
uv run python -m pytest -q
```

These tests require neither a GPU nor model weights. They cover exact prefix branching, EOS handling, token accounting, numeric parsing, failure logging, and the native HTTP contract.

## Local CUDA protocol smoke

This path requires a CUDA-enabled PyTorch 2.11.0 build and an NVIDIA GPU. The local implementation was exercised with PyTorch `2.11.0+cu130` and Transformers `5.9.0`. Install the `local` extra with a PyTorch build compatible with your platform and driver.

In a prepared Python environment, download the pinned model snapshot and run the small protocol check:

```bash
MODEL_DIR=$(python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "Qwen/Qwen3-0.6B-Base",
    revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
))
PY
)

python pilot.py \
  --backend transformers \
  --model "$MODEL_DIR" \
  --plain --local-files-only \
  --prefix-tokens 16 --future-tokens 16 --answer-tokens 16 \
  --repeats 1 --limit 2
```

The snapshot download is approximately 1.2 GB. The local backend loads a complete local snapshot; it does not download missing weights during generation. `--plain` selects a base-model prompt for this smoke check. The default thinking protocol expects a chat template supporting `enable_thinking=True` and a single-token `</think>` delimiter.

## Connect to SGLang

Live-engine validation is the next stage. Start from the [official SGLang setup guide](https://docs.sglang.io/docs/get-started/quickstart) in a separate serving environment.

For an existing compatible server, set `MODEL_ID` to its exact model identifier and `MODEL_REVISION` to the same 40-character model commit used at server launch. The client expects that revision to be reported by `/server_info` and rejects mismatches. If the server requires authentication, set `SGLANG_API_KEY` in the client environment.

```bash
: "${MODEL_ID:?Set MODEL_ID to the server model identifier}"
: "${MODEL_REVISION:?Set MODEL_REVISION to the server model commit}"

uv run python pilot.py \
  --backend sglang \
  --endpoint http://127.0.0.1:30000 \
  --model "$MODEL_ID" --revision "$MODEL_REVISION" \
  --prefix-tokens 128 --future-tokens 256 --answer-tokens 64 \
  --repeats 2 --limit 6
```

Use `uv run python pilot.py --help` for all options.

## Run artifacts

Each run creates a new directory under `runs/`:

- `manifest.json`: configuration, backend metadata, code and dataset hashes, status, and setup-inclusive wall time.
- `generations.jsonl`: request token IDs, sampling seeds, output token IDs, stop reasons, timings, and failure events.
- `results.jsonl`: completed per-action answers, scores, and future versus sunk costs.
- `summary.json`: aggregate counts for a completed run, excluding warmup generations.

Run artifacts, environments, and caches stay outside Git. Existing run directories are preserved.

## Research next steps

1. Validate the protocol on a live, revision-pinned SGLang deployment and a reasoning model.
2. Estimate action-value headroom using independent repeated branches, with problem-level splits and difficulty-only baselines.
3. Train an action-value predictor and compare it with fixed budgets and existing stopping policies.
4. Evaluate actual end-to-end time, cache costs, and serving load alongside answer correctness.

Relevant prior work includes [Dynasor / Certaindex](https://arxiv.org/abs/2412.20993), [BELT](https://arxiv.org/abs/2610.30450), and [FLCVA](https://arxiv.org/abs/2611.22778). These inform the baselines and experimental controls for the planned study.
