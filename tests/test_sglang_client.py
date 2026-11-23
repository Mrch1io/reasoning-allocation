import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from backends import SGLangBackend


@pytest.fixture
def server():
    state = {"requests": [], "mode": "normal"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/get_model_info":
                self.respond({"model_path": "test-model", "tokenizer_path": "test-model",
                              "weight_version": "pinned-weight", "api_key": "must-not-leak"})
            elif self.path == "/server_info":
                self.respond({"version": "test-version", "dtype": "bfloat16", "tp_size": 1,
                              "revision": "a" * 40, "model_path": "test-model",
                              "api_key": "must-not-leak"})
            else:
                self.send_error(404)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append((self.path, payload, self.headers.get("Authorization")))
            count = 3 if state["mode"] == "bad-count" else 2
            prompt_count = len(payload["input_ids"]) + (state["mode"] == "bad-prompt")
            finish = "abort" if state["mode"] == "abort" else "stop"
            self.respond({"output_ids": [73, 99], "text": "ignored; IDs are authoritative",
                          "meta_info": {"prompt_tokens": prompt_count, "completion_tokens": count,
                                        "finish_reason": {"type": finish, "matched": 99},
                                        "api_key": "must-not-leak"}})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def test_native_round_trip_preserves_ids_budget_seed_and_stops(server, monkeypatch):
    base_url, state = server
    monkeypatch.setenv("SGLANG_API_KEY", "test-secret")
    backend = SGLangBackend(base_url)
    result = backend.generate((5, 6, 7), 4, 12345, (99,))
    assert result.token_ids == (73, 99)
    assert result.prompt_tokens == 3
    assert result.finish_reason == "stop"
    assert result.elapsed_s > 0
    path, payload, authorization = state["requests"][0]
    assert path == "/generate"
    assert payload["input_ids"] == [5, 6, 7]
    assert payload["stream"] is False
    sampling = payload["sampling_params"]
    assert sampling["max_new_tokens"] == 4
    assert sampling["sampling_seed"] == 12345
    assert sampling["stop_token_ids"] == [99]
    assert sampling["ignore_eos"] is False
    assert sampling["no_stop_trim"] is True
    assert authorization == "Bearer test-secret"
    recorded = json.dumps({"backend": backend.info, "metadata": result.metadata})
    assert "test-secret" not in recorded
    assert "must-not-leak" not in recorded
    assert backend.info["server_args"]["dtype"] == "bfloat16"
    assert backend.info["server_args"]["tp_size"] == 1
    assert backend.info["server_args"]["revision"] == "a" * 40


def test_server_identity_accepts_matching_model_tokenizer_and_revision(server):
    base_url, _ = server
    backend = SGLangBackend(base_url)
    backend.verify_identity("test-model", "a" * 40)


@pytest.mark.parametrize(("model", "revision"), [
    ("another-model", "a" * 40), ("test-model", "b" * 40),
])
def test_server_identity_rejects_wrong_model_or_revision(server, model, revision):
    base_url, _ = server
    backend = SGLangBackend(base_url)
    with pytest.raises(ValueError):
        backend.verify_identity(model, revision)


def test_server_identity_rejects_different_tokenizer(server):
    base_url, _ = server
    backend = SGLangBackend(base_url)
    backend.info["model"]["tokenizer_path"] = "different-tokenizer"
    with pytest.raises(ValueError):
        backend.verify_identity("test-model", "a" * 40)


@pytest.mark.parametrize("mode", ["bad-count", "bad-prompt", "abort"])
def test_malformed_or_aborted_generation_is_not_scored(server, mode):
    base_url, state = server
    backend = SGLangBackend(base_url)
    state["mode"] = mode
    with pytest.raises((ValueError, RuntimeError)):
        backend.generate((5, 6), 4, 123)


def test_output_must_fit_requested_budget(server):
    base_url, _ = server
    backend = SGLangBackend(base_url)
    with pytest.raises(ValueError):
        backend.generate((5, 6), 1, 123)
