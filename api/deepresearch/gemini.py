import os
import random
import threading
import time

from google import genai
from google.genai import types

from . import net  # noqa: F401  (OS trust store for TLS-inspecting proxies)

DEFAULT_MODELS = "gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3.1-flash-lite"
# Errors where trying another model can help (quota, overload, retired model).
SWITCH = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "404", "NOT_FOUND")


class Gemini:
    """Callable (system, prompt) -> str, the LLM interface DeepResearch expects.

    GEMINI_MODEL may be a comma-separated fallback chain; a model that hits quota or is
    unavailable is benched for `cooldown` seconds and the next one is used.
    """

    def __init__(self, api_key=None, models=None, temperature=0.2, rounds=3, max_concurrency=4, cooldown=60, timeout_ms=45_000):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout_ms))
        chain = models or os.environ.get("GEMINI_MODEL") or DEFAULT_MODELS
        self.models = [m.strip() for m in (chain.split(",") if isinstance(chain, str) else chain) if m.strip()]
        self.temperature, self.rounds, self.cooldown = temperature, rounds, cooldown
        self.gate, self.lock = threading.Semaphore(max_concurrency), threading.Lock()
        self.benched, self.last_error = {}, None

    @property
    def model(self):
        return self.models[0]

    def _available(self):
        now = time.time()
        with self.lock:
            ok = [m for m in self.models if self.benched.get(m, 0) <= now]
        return ok or self.models

    def text(self, system, prompt, json_mode=True):
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=self.temperature, response_mime_type="application/json" if json_mode else None)
        for attempt in range(self.rounds):
            for m in self._available():
                try:
                    with self.gate:
                        r = self.client.models.generate_content(model=m, contents=prompt, config=cfg)
                    return r.text or ""
                except Exception as e:
                    msg = f"{m}: {type(e).__name__}: {e}"
                    self.last_error = msg[:400]
                    if not any(s in msg for s in SWITCH):
                        break
                    with self.lock:
                        self.benched[m] = time.time() + self.cooldown
            if attempt + 1 < self.rounds:
                time.sleep(min(30, 4 * 2**attempt + random.random()))
        # Empty reply lets core.LLM.json fall back to {} instead of killing the whole run.
        return ""

    def __call__(self, system, prompt):
        return self.text(system, prompt)
