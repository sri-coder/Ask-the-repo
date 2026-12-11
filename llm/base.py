"""Provider-agnostic LLM interface. Adding a new vendor = one small file that
subclasses LLMProvider and implements generate()."""
import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False


class LLMProvider(ABC):
    name = "base"

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None,
                 max_tokens: int = 700, temperature: float = 0.0) -> LLMResponse: ...


class CachedProvider(LLMProvider):
    """Disk cache keyed by (provider, system, prompt, params). Re-running an
    experiment costs nothing and is deterministic. Only used at temperature 0."""

    def __init__(self, inner: LLMProvider, cache_dir):
        self.inner = inner
        self.name = inner.name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def generate(self, prompt, system=None, max_tokens=700, temperature=0.0):
        if temperature != 0.0:
            return self.inner.generate(prompt, system, max_tokens, temperature)
        key = hashlib.sha256(
            json.dumps([self.inner.name, system, prompt, max_tokens]).encode()
        ).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text())
            data["cached"], data["latency_s"] = True, 0.0
            return LLMResponse(**data)
        resp = self.inner.generate(prompt, system, max_tokens, temperature)
        path.write_text(json.dumps(asdict(resp)))
        return resp
