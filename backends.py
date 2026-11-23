from dataclasses import dataclass
import json
import os
from time import perf_counter
from urllib.request import Request, urlopen


@dataclass(frozen=True, slots=True)
class Generation:
    token_ids: tuple[int, ...]
    elapsed_s: float
    finish_reason: str
    prompt_tokens: int
    metadata: dict


class SGLangBackend:
    def __init__(self, base_url: str, timeout: float = 120):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        model_info = self._request("/get_model_info")
        server_info = self._request("/server_info")
        server_args = server_info
        self.info = {
            "backend": "sglang",
            "model": {key: model_info[key] for key in (
                "model_path", "tokenizer_path", "is_generation", "context_length",
                "architectures", "weight_version"
            ) if key in model_info},
            "server": {key: server_info[key] for key in (
                "version", "sglang_version"
            ) if key in server_info},
            "server_args": {key: server_args[key] for key in (
                "dtype", "quantization", "kv_cache_dtype", "tp_size", "dp_size",
                "attention_backend", "disable_cuda_graph", "random_seed", "revision", "model_path"
            ) if key in server_args},
            "timing": "HTTP wall time, including queueing and response transfer",
        }

    def verify_identity(self, model_id: str, revision: str) -> None:
        model_info = self.info["model"]
        if (model_info.get("model_path") != model_id
                or model_info.get("tokenizer_path") not in (None, model_id)
                or self.info["server_args"].get("revision") != revision):
            raise ValueError(
                "SGLang model/tokenizer identity mismatch; launch the server with "
                f"--model-path {model_id} --revision {revision} and the same tokenizer."
            )

    def _request(self, path: str, payload: dict | None = None) -> dict:
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("SGLANG_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(self.base_url + path, data=body, headers=headers)
        with urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        if not isinstance(result, dict):
            raise ValueError("Expected one non-streaming SGLang response")
        if result.get("error"):
            raise RuntimeError("SGLang returned an error response")
        return result

    def generate(self, input_ids: tuple[int, ...], max_new_tokens: int, seed: int,
                 stop_token_ids: tuple[int, ...] = (), temperature: float = 0.6) -> Generation:
        if not input_ids or max_new_tokens < 1 or temperature < 0:
            raise ValueError("Require input tokens, a positive budget, and nonnegative temperature")
        started = perf_counter()
        result = self._request("/generate", {
            "input_ids": list(input_ids),
            "stream": False,
            "sampling_params": {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0,
                "sampling_seed": seed,
                "stop_token_ids": list(stop_token_ids),
                "ignore_eos": False,
                "no_stop_trim": True,
                "skip_special_tokens": False,
            },
        })
        elapsed = perf_counter() - started
        metadata = result["meta_info"]
        finish_reason = metadata["finish_reason"]["type"]
        if finish_reason in {"abort", "error"}:
            raise RuntimeError(f"SGLang generation terminated with {finish_reason}")
        token_ids = tuple(result["output_ids"])
        if len(token_ids) != metadata["completion_tokens"]:
            raise ValueError("SGLang output_ids disagree with completion_tokens")
        if metadata["prompt_tokens"] != len(input_ids) or len(token_ids) > max_new_tokens:
            raise ValueError("SGLang violated the prompt or generation-token budget")
        return Generation(token_ids, elapsed, finish_reason, metadata["prompt_tokens"], {
            key: metadata[key] for key in (
                "completion_tokens", "cached_tokens", "finish_reason", "e2e_latency"
            ) if key in metadata
        })


class TransformersBackend:
    def __init__(self, model_path: str, eos_token_ids: tuple[int, ...]):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, GenerationConfig

        self.torch = torch
        self.eos_token_ids = eos_token_ids
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        ).to("cuda").eval()
        self._generation_config_type = GenerationConfig
        self.info = {
            "backend": "transformers",
            "model_path": model_path,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "device": torch.cuda.get_device_name(),
            "dtype": "bfloat16",
            "timing": "Input transfer through output transfer; every call re-prefills the complete prefix",
            "seed_semantics": "Global torch.manual_seed; sequential calls only",
        }

    def generate(self, input_ids: tuple[int, ...], max_new_tokens: int, seed: int,
                 stop_token_ids: tuple[int, ...] = (), temperature: float = 0.6) -> Generation:
        if not input_ids or max_new_tokens < 1 or temperature < 0:
            raise ValueError("Require input tokens, a positive budget, and nonnegative temperature")
        torch = self.torch
        stop_ids = tuple(dict.fromkeys(self.eos_token_ids + stop_token_ids))
        sampling = {"do_sample": temperature > 0}
        if temperature > 0:
            sampling.update(temperature=temperature, top_p=0.95, top_k=20, min_p=0.0)
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        started = perf_counter()
        # Use clean defaults, without inheriting checkpoint logits processors.
        generation_config = self._generation_config_type(
            max_new_tokens=max_new_tokens, eos_token_id=list(stop_ids) or None,
            pad_token_id=stop_ids[0] if stop_ids else None, use_cache=True, **sampling,
        )
        inputs = torch.tensor([input_ids], dtype=torch.long, device="cuda")
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                generation_config=generation_config,
            )
        torch.cuda.synchronize()
        token_ids = tuple(outputs[0, len(input_ids):].tolist())
        elapsed = perf_counter() - started
        if len(token_ids) > max_new_tokens:
            raise ValueError("Transformers exceeded the generation-token budget")
        if token_ids and token_ids[-1] in self.eos_token_ids:
            finish_reason = "eos"
        else:
            finish_reason = "stop" if token_ids and token_ids[-1] in stop_ids else "length"
        return Generation(token_ids, elapsed, finish_reason, len(input_ids), {
            "completion_tokens": len(token_ids), "seed": seed,
        })
