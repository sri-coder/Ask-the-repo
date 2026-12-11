"""Concrete providers (all use plain `requests`, no vendor SDKs).

ollama         free, local. https://ollama.com  (`ollama pull qwen2.5:3b`)
gemini         free tier via Google AI Studio key (GEMINI_API_KEY)
openai_compat  any OpenAI-style /chat/completions endpoint: OpenAI itself, or
               free-tier hosts such as Groq (check their docs for base_url)
anthropic      Claude via the Messages API (ANTHROPIC_API_KEY, paid)
debug          offline stub for tests

`openai_compat` and `anthropic` are not exercised in the test-suite (they need
paid/real keys), so treat them as untested until you run them once.
"""
import os
import time

import requests

from llm.base import LLMProvider, LLMResponse


def _post_with_retry(url, headers, body, timeout=300, retries=6):
    """POST with backoff on rate limits / transient errors (free tiers 429 a lot)."""
    for attempt in range(retries):
        resp = requests.post(url, headers=headers, json=body, timeout=timeout)
        if resp.status_code in (429, 500, 502, 503, 529):
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Gave up after {retries} attempts: {url}")


class OllamaProvider(LLMProvider):
    def __init__(self, model: str, host: str | None = None):
        self.model = model
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.name = f"ollama:{model}"

    def generate(self, prompt, system=None, max_tokens=700, temperature=0.0):
        t0 = time.time()
        body = {"model": self.model, "prompt": prompt, "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens}}
        if system:
            body["system"] = system
        try:
            data = _post_with_retry(f"{self.host}/api/generate", {}, body)
        except requests.ConnectionError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.host}. Install it, run `ollama serve`, "
                f"and `ollama pull {self.model}`."
            ) from exc
        return LLMResponse(data.get("response", ""), data.get("prompt_eval_count", 0),
                           data.get("eval_count", 0), time.time() - t0)


class GeminiProvider(LLMProvider):
    def __init__(self, model: str, api_key: str | None = None):
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set GEMINI_API_KEY (free key from https://aistudio.google.com)")
        self.name = f"gemini:{model}"

    def generate(self, prompt, system=None, max_tokens=700, temperature=0.0):
        t0 = time.time()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        data = _post_with_retry(url, {"x-goog-api-key": self.api_key}, body)
        cands = data.get("candidates") or []
        if not cands or "content" not in cands[0]:
            raise RuntimeError(f"Gemini returned no content (blocked?): {str(data)[:300]}")
        text = "".join(p.get("text", "") for p in cands[0]["content"].get("parts", []))
        usage = data.get("usageMetadata", {})
        return LLMResponse(text, usage.get("promptTokenCount", 0),
                           usage.get("candidatesTokenCount", 0), time.time() - t0)


class OpenAICompatProvider(LLMProvider):
    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY"):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key = os.getenv(api_key_env)
        if not self.api_key:
            raise RuntimeError(f"Set {api_key_env}")
        self.name = f"openai_compat:{model}"

    def generate(self, prompt, system=None, max_tokens=700, temperature=0.0):
        t0 = time.time()
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        data = _post_with_retry(
            f"{self.base_url}/chat/completions", {"Authorization": f"Bearer {self.api_key}"},
            {"model": self.model, "messages": messages, "max_tokens": max_tokens,
             "temperature": temperature})
        usage = data.get("usage", {})
        return LLMResponse(data["choices"][0]["message"]["content"] or "",
                           usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                           time.time() - t0)


class AnthropicProvider(LLMProvider):
    def __init__(self, model: str):
        self.model = model
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY")
        self.name = f"anthropic:{model}"

    def generate(self, prompt, system=None, max_tokens=700, temperature=0.0):
        t0 = time.time()
        body = {"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}]}
        if system:
            body["system"] = system
        data = _post_with_retry(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}, body)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage", {})
        return LLMResponse(text, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                           time.time() - t0)


class DebugProvider(LLMProvider):
    name = "debug:echo"

    def generate(self, prompt, system=None, max_tokens=700, temperature=0.0):
        if "Return JSON only" in prompt:  # the judge prompt
            text = '{"faithfulness": 4, "relevance": 5, "reason": "debug stub"}'
        else:
            text = "Debug answer based on the retrieved context [1]."
        return LLMResponse(text, len(prompt) // 4, len(text) // 4, 0.0)
