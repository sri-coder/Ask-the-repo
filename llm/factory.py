"""Build a provider from the `llm:` block of a config.

    llm: {provider: ollama, model: qwen2.5:3b}
    llm: {provider: gemini, model: gemini-flash-latest}
    llm: {provider: openai_compat, model: <id>, base_url: <url>, api_key_env: <ENV_VAR>}
"""
from dotenv import load_dotenv

from llm.base import CachedProvider, LLMProvider
from llm.providers import (AnthropicProvider, DebugProvider, GeminiProvider,
                           OllamaProvider, OpenAICompatProvider)
from rag.common import data_dir


def get_provider(spec: dict | None, cache: bool = True) -> LLMProvider | None:
    if not spec:
        return None
    load_dotenv()
    kind, model = spec["provider"], spec.get("model")
    if kind == "ollama":
        prov = OllamaProvider(model, spec.get("host"))
    elif kind == "gemini":
        prov = GeminiProvider(model)
    elif kind == "openai_compat":
        prov = OpenAICompatProvider(model, spec.get("base_url", "https://api.openai.com/v1"),
                                    spec.get("api_key_env", "OPENAI_API_KEY"))
    elif kind == "anthropic":
        prov = AnthropicProvider(model)
    elif kind == "debug":
        prov = DebugProvider()
    else:
        raise ValueError(f"Unknown provider: {kind}")
    return CachedProvider(prov, data_dir() / "cache" / "llm") if cache else prov
