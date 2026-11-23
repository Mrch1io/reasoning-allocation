from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import re
import subprocess
import time
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from backends import SGLangBackend, TransformersBackend


def seed_for(base: int, *parts: object) -> int:
    value = json.dumps([base, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.blake2s(value, digest_size=4).digest(), "big") & 0x7FFFFFFF


def number(value: str) -> Fraction:
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?", value):
        raise ValueError(f"Not an exact numeric answer: {value!r}")
    numerator, separator, denominator = value.partition("/")
    return Fraction(numerator) / Fraction(denominator) if separator else Fraction(numerator)


def extract_answer(text: str) -> Fraction | None:
    answers = re.findall(r"(?:^|\n)FINAL:\s*([^\r\n]*)", text)
    if len(answers) != 1:
        return None
    try:
        return number(answers[0].strip())
    except (ValueError, ZeroDivisionError):
        return None


def load_problems(path: Path) -> list[dict]:
    problems = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row["id"] for row in problems]
    if not problems or len(ids) != len(set(ids)):
        raise ValueError("Dataset must contain distinct problem IDs.")
    for row in problems:
        if not isinstance(row["question"], str) or not row["question"].strip():
            raise ValueError(f"Empty question: {row['id']}")
        number(row["answer"])
    return problems


class Journal:
    def __init__(self, run_dir: Path, backend, tokenizer, base_seed: int,
                 eos_token_ids: tuple[int, ...] = ()):
        self.backend = backend
        self.tokenizer = tokenizer
        self.base_seed = base_seed
        self.eos_token_ids = eos_token_ids
        self.seeds: dict[int, str] = {}
        self.calls = []
        self.events = (run_dir / "generations.jsonl").open("x", encoding="utf-8")

    def write(self, event: dict) -> None:
        self.events.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        self.events.flush()

    def generate(self, call_id: str, input_ids: tuple[int, ...], limit: int,
                 stop_ids: tuple[int, ...] = (), temperature: float = 0.6):
        seed = seed_for(self.base_seed, call_id)
        if seed in self.seeds:
            raise ValueError(f"Sampling seed collision: {call_id} and {self.seeds[seed]}")
        self.seeds[seed] = call_id
        request = {"call_id": call_id, "input_ids": input_ids, "max_new_tokens": limit,
                   "sampling_seed": seed, "stop_token_ids": stop_ids, "temperature": temperature}
        self.write({"event": "started", **request})
        started = time.perf_counter()
        try:
            result = self.backend.generate(input_ids, limit, seed, stop_ids, temperature)
            if result.prompt_tokens != len(input_ids) or len(result.token_ids) > limit:
                raise ValueError("Backend violated token accounting contract.")
            if result.token_ids and result.token_ids[-1] in self.eos_token_ids:
                result = replace(result, finish_reason="eos")
        except Exception as error:
            # Persist failed attempts, then fail the run; failures never become dropped samples.
            self.write({"event": "failed", **request, "elapsed_s": time.perf_counter() - started,
                        "error_type": type(error).__name__, "error": str(error)})
            raise
        self.calls.append((call_id, result))
        self.write({"event": "finished", "call_id": call_id, **asdict(result),
                    "text": self.tokenizer.decode(result.token_ids, skip_special_tokens=False)})
        return result


def run_problem(problem: dict, prompt_ids: tuple[int, ...], answer_cue: tuple[int, ...],
                reasoning_end_ids: tuple[int, ...], journal: Journal, config: dict,
                finished_answer_cue: tuple[int, ...] | None = None) -> tuple[dict, list[dict]]:
    problem_id = problem["id"]
    prefix = journal.generate(f"{problem_id}/prefix", prompt_ids, config["prefix_tokens"], reasoning_end_ids)
    state_ids = prompt_ids + prefix.token_ids
    terminal = prefix.finish_reason != "length" or any(token in reasoning_end_ids for token in prefix.token_ids)
    checkpoint = {"problem_id": problem_id, "event": "checkpoint", "input_ids": prompt_ids,
                  "prefix_ids": prefix.token_ids, "eligible": not terminal,
                  "finish_reason": prefix.finish_reason, "prefix_elapsed_s": prefix.elapsed_s}
    if terminal:
        checkpoint["terminal_text"] = journal.tokenizer.decode(prefix.token_ids, skip_special_tokens=True)
        checkpoint["terminal_parsed_answer"] = str(parsed) if (
            parsed := extract_answer(checkpoint["terminal_text"])) is not None else None
    journal.write(checkpoint)
    if terminal:
        return checkpoint, []

    results = []
    orders = tuple(itertools.permutations(("answer_now", "continue", "restart")))
    offset = seed_for(config["seed"], problem_id, "order") % len(orders)
    for repeat in range(config["repeats"]):
        for action in orders[(offset + repeat) % len(orders)]:
            started = time.perf_counter()
            label = f"{problem_id}/{repeat}/{action}"
            reasoning = None
            endpoint = state_ids if action != "restart" else prompt_ids
            if action != "answer_now":
                reasoning = journal.generate(f"{label}/reason", endpoint, config["future_tokens"], reasoning_end_ids)
                endpoint += reasoning.token_ids

            # Never append a new instruction after EOS. Natural completion is already an answer.
            if reasoning is not None and reasoning.finish_reason == "eos":
                prior_output = prefix.token_ids if action == "continue" else ()
                completion = journal.tokenizer.decode(prior_output + reasoning.token_ids, skip_special_tokens=True)
                parsed = extract_answer(completion)
                calls = [reasoning]
                answer_source = "natural_completion"
            else:
                # This is a controlled forced-answer intervention, shared across all three actions.
                cue = answer_cue
                if reasoning is not None and any(token in reasoning_end_ids for token in reasoning.token_ids):
                    cue = finished_answer_cue if finished_answer_cue is not None else answer_cue
                answer = journal.generate(f"{label}/answer", endpoint + cue,
                                          config["answer_tokens"], temperature=0.0)
                completion = "FINAL:" + journal.tokenizer.decode(answer.token_ids, skip_special_tokens=True)
                parsed = extract_answer(completion)
                calls = [answer] if reasoning is None else [reasoning, answer]
                answer_source = "forced_answer"
            result = {"problem_id": problem_id, "repeat": repeat, "action": action,
                      "correct": parsed == number(problem["answer"]),
                      "parsed_answer": None if parsed is None else str(parsed), "gold_answer": problem["answer"],
                      "parse_failed": parsed is None, "answer_source": answer_source, "answer_text": completion,
                      "future_generated_tokens": sum(len(call.token_ids) for call in calls),
                      "future_generation_elapsed_s": sum(call.elapsed_s for call in calls),
                      "action_wall_s": time.perf_counter() - started,
                      "sunk_prefix_tokens": len(prefix.token_ids), "sunk_prefix_elapsed_s": prefix.elapsed_s}
            journal.write({"event": "action_result", **result})
            results.append(result)
    return checkpoint, results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("transformers", "sglang"), required=True)
    parser.add_argument("--model", required=True, help="Tokenizer/model ID or local snapshot directory")
    parser.add_argument("--revision", help="Exact model revision for remote tokenizer loading")
    parser.add_argument("--endpoint", default="http://127.0.0.1:30000")
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("smoke.jsonl"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plain", action="store_true", help="Plain base-model prompt, for protocol smoke only")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prefix-tokens", type=int, default=128)
    parser.add_argument("--future-tokens", type=int, default=256)
    parser.add_argument("--answer-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261122)
    args = parser.parse_args()
    config = vars(args).copy()
    if min(args.prefix_tokens, args.future_tokens, args.answer_tokens, args.repeats, args.limit) < 1:
        parser.error("Token limits, repeats and problem limit must be positive.")
    if args.backend == "sglang" and not re.fullmatch(r"[0-9a-f]{40}", args.revision or ""):
        parser.error("SGLang runs require --revision with the same 40-character commit used by the server.")
    problems = load_problems(args.data)[:args.limit]
    run_dir = args.output or Path(__file__).parent / "runs" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "initializing", "experiment_kind": "protocol_pilot", "config": config,
                "python": platform.python_version(), "platform": platform.platform(),
                "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
                "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ("pilot.py", "backends.py")},
                "problem_ids": [problem["id"] for problem in problems],
                "budget_matching": "future reasoning-token cap plus answer-token cap; NOT matched wall time",
                "cache_policy": "backend-managed; varied action order; not a cold-cache benchmark",
                "statistics": "smoke fixtures and small samples do not establish research headroom"}
    manifest_path = run_dir / "manifest.json"
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str, allow_nan=False), encoding="utf-8")
    save_manifest()
    started = time.perf_counter()
    journal = None
    try:
        from transformers import AutoTokenizer, GenerationConfig

        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                                  local_files_only=args.local_files_only)
        generation_config = GenerationConfig.from_pretrained(
            args.model, revision=args.revision, local_files_only=args.local_files_only)
        eos = generation_config.eos_token_id
        eos_ids = (eos,) if isinstance(eos, int) else tuple(eos)
        if args.backend == "transformers":
            backend = TransformersBackend(args.model, eos_ids)
        else:
            backend = SGLangBackend(args.endpoint)
            backend.verify_identity(args.model, args.revision)
        journal = Journal(run_dir, backend, tokenizer, args.seed, eos_ids)
        manifest["backend"] = backend.info
        manifest["tokenizer_revision"] = tokenizer.init_kwargs.get("_commit_hash")
        manifest["eos_token_ids"] = eos_ids
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                             text=True, capture_output=True, check=False)
        manifest["code_commit"] = git.stdout.strip() or None
        manifest["code_dirty"] = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=Path(__file__).parent,
            text=True, capture_output=True, check=True).stdout.strip())
        if args.plain:
            cue = tokenizer.encode("\nFinal answer:\nFINAL:", add_special_tokens=False)
            end_ids = ()
            finished_cue = cue
        else:
            end_ids = tuple(tokenizer.encode("</think>", add_special_tokens=False))
            if len(end_ids) != 1:
                raise ValueError("This pilot's thinking protocol requires a single-token </think> delimiter.")
            cue = tokenizer.encode("\n</think>\nFINAL:", add_special_tokens=False)
            finished_cue = tokenizer.encode("\nFINAL:", add_special_tokens=False)
        manifest["answer_cue_ids"] = cue
        manifest["finished_answer_cue_ids"] = finished_cue
        manifest["reasoning_end_ids"] = end_ids
        def prompt(question: str) -> tuple[int, ...]:
            instruction = question + "\nSolve step by step. End your answer with one line: FINAL: <number>."
            if args.plain:
                return tuple(tokenizer.encode("Question: " + instruction + "\nSolution:", add_special_tokens=False))
            return tuple(tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}], tokenize=True,
                add_generation_prompt=True, enable_thinking=True))
        warmup = journal.generate("warmup", prompt("What is 1 plus 1?"), 4)
        manifest["warmup_elapsed_s"] = warmup.elapsed_s
        manifest["status"] = "running"
        save_manifest()
        checkpoints, rows = [], []
        with (run_dir / "results.jsonl").open("x", encoding="utf-8") as output:
            for problem in problems:
                checkpoint, results = run_problem(problem, prompt(problem["question"]), tuple(cue),
                                                  end_ids, journal, config, tuple(finished_cue))
                checkpoints.append(checkpoint)
                for row in results:
                    output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                output.flush()
                rows.extend(results)
                print(json.dumps({"problem_id": problem["id"], "eligible": checkpoint["eligible"],
                                  "action_results": len(results)}), flush=True)
        completed = [(name, result) for name, result in journal.calls if name != "warmup"]
        summary = {"experiment_kind": "protocol_pilot", "problems": len(checkpoints),
                   "eligible_checkpoints": sum(row["eligible"] for row in checkpoints),
                   "completed_generations_excluding_warmup": len(completed),
                   "executed_generated_tokens": sum(len(result.token_ids) for _, result in completed),
                   "generation_elapsed_s": sum(result.elapsed_s for _, result in completed),
                   "actions": {action: {"attempts": sum(row["action"] == action for row in rows),
                                          "correct": sum(row["action"] == action and row["correct"] for row in rows),
                                          "parse_failures": sum(row["action"] == action and row["parse_failed"] for row in rows)}
                               for action in ("answer_now", "continue", "restart")}}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        manifest["status"] = "complete"
        print(json.dumps({"run_dir": str(run_dir), **summary}), flush=True)
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if journal is not None:
            journal.events.close()
        if manifest["status"] in {"initializing", "running"}:
            manifest["status"] = "interrupted"
        manifest["total_wall_s_including_setup"] = time.perf_counter() - started
        save_manifest()


if __name__ == "__main__":
    main()
