"""Step 4 of the LLM interface: the Claude call, with a replay log so graders need no API key.

AI-assisted: Drafted and reviewed by Suhani Ingle and Claude (Claude Code).
Original work for SmartOps-Health.

Two modes, chosen by the environment variable SMARTOPS_LLM_MODE
---------------------------------------------------------------
- replay (DEFAULT, what graders use): no network, no key. Each request is turned into a key
  (a SHA-256 hash of model + system prompt + user prompt + effort) and looked up in
  `llm/calls.jsonl`. A missing key raises ReplayMissError with instructions to run live.
- live: calls the Claude API once per request and APPENDS one JSON line to `llm/calls.jsonl`,
  even if that key is already there, so every call (including retries) is visible.

Replay order. If the same request was made twice in the live run (e.g. a retry after a
refusal resends the identical prompt), replay returns the logged answers in the same order
(1st, then 2nd, ...), and repeats the last one after that. So a replay reproduces the run.

Credentials. The API key is never written in code, printed or logged. `anthropic.Anthropic()`
finds it itself (ANTHROPIC_API_KEY, or a profile from `ant auth login`). The `anthropic`
package is imported only in live mode, so replay and tests work without it installed.

The request (from the spec, checked against the Claude API docs for claude-opus-5-5)
------------------------------------------------------------------------------------
- client.beta.messages.create(model, max_tokens=2000, system, messages=[user prompt]).
- output_config={"effort": "low"}: a short explanation does not need deep reasoning.
- No `thinking` parameter: on Claude Opus 5.5 thinking is always on, and sending
  {"type": "disabled"} is rejected with HTTP 400. Effort is the only control.
- betas=["server-side-fallback-2026-07-01"] + fallbacks="default": if a safety classifier
  declines, the API reruns the request on a fallback model inside the same call. If the
  whole chain declines, stop_reason is "refusal" and explain.py treats it as a failed attempt.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

from smartops.config import PROJECT_ROOT

# The one place the model is named. Changing it is a team decision (spec section 6).
PROVIDER = "anthropic"
LLM_MODEL = "claude-opus-5-5"
EFFORT = "low"
MAX_TOKENS = 2000  # thinking tokens count toward this too; ample for 3-5 sentences
FALLBACK_BETA = "server-side-fallback-2026-07-01"

DEFAULT_LOG_PATH = PROJECT_ROOT / "llm" / "calls.jsonl"
DEFAULT_DOTENV_PATH = PROJECT_ROOT / ".env"
MODE_ENV_VAR = "SMARTOPS_LLM_MODE"


def _load_dotenv(path: Path | None = None) -> None:
    """Read `.env` lines of the form KEY=VALUE into os.environ (never overwrite).

    Tiny on purpose: no python-dotenv dependency, no interpolation, no multi-line values.
    `.env` is in `.gitignore`, so a filled-in copy stays on the user's machine. The default
    path is looked up at call time, so tests can monkeypatch DEFAULT_DOTENV_PATH.
    """
    path = path if path is not None else DEFAULT_DOTENV_PATH
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        # Strip optional surrounding quotes so KEY="value" works too.
        value = value.strip().strip('"').strip("'")
        if name and name not in os.environ:
            os.environ[name] = value


MODES = ("replay", "live")


class ReplayMissError(RuntimeError):
    """Replay mode found no logged answer for this request. Never silently replaced."""


class LLMCallError(RuntimeError):
    """The API call failed.

    transient=True  : rate limit, server error (5xx) or network problem. The SDK has already
                      retried twice; explain.py falls back to the template for this case.
    transient=False : a request the API rejects (400 bad parameter, 401 bad key, 404 model).
                      That is a configuration bug, so explain.py lets it raise loudly instead
                      of hiding it behind template explanations.
    """

    def __init__(self, message: str, *, transient: bool) -> None:
        super().__init__(message)
        self.transient = transient


@dataclass(frozen=True)
class LLMResponse:
    """One answer, live or replayed. `text` is the concatenated text blocks only."""

    text: str
    stop_reason: str | None
    key: str
    model: str | None = None  # the model that actually answered (differs after a fallback)
    request_id: str | None = None


def request_key(system: str, user: str, model: str = LLM_MODEL, effort: str = EFFORT) -> str:
    """SHA-256 of the request, exactly as the spec defines it.

    sort_keys=True makes the JSON (and so the hash) identical on every machine and run.
    Any change to the model, the prompts or the effort gives a new key, so an old logged
    answer can never be replayed for a different question.
    """
    payload = {"model": model, "system": system, "user": user, "effort": effort}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _raw(response) -> dict | None:
    """The SDK response as a plain dict (SDK models have .to_dict()); None for test fakes."""
    to_dict = getattr(response, "to_dict", None)
    return to_dict() if callable(to_dict) else None


def mode_from_env() -> str:
    # Read `.env` once before looking the mode up, so a teammate who filled in `.env` sees it
    # without having to `source` anything first. os.environ always wins over `.env`.
    _load_dotenv()
    mode = os.environ.get(MODE_ENV_VAR, "replay").strip().lower()
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV_VAR} must be one of {MODES}, got {mode!r}")
    return mode


class LLMClient:
    """`complete(system, user) -> LLMResponse`, in replay or live mode.

    explain.py only depends on this one method, so tests pass a fake client with the same
    method and never touch the network.
    """

    def __init__(
        self,
        mode: str | None = None,
        log_path: Path = DEFAULT_LOG_PATH,
        sdk_client=None,
    ) -> None:
        """
        Args:
            mode: "replay" or "live"; default from SMARTOPS_LLM_MODE, else "replay".
            log_path: the JSONL log (read in replay, appended to in live).
            sdk_client: an already-built anthropic client (tests inject a fake); live mode
                builds anthropic.Anthropic() itself when this is None.
        """
        self.mode = mode or mode_from_env()
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        self.log_path = Path(log_path)
        self._sdk = sdk_client
        self._replay: dict[str, list[dict]] | None = None  # loaded on first use
        self._cursor: dict[str, int] = {}  # how many times each key has been replayed

    # ------------------------------------------------------------------ public
    def complete(self, system: str, user: str) -> LLMResponse:
        key = request_key(system, user)
        if self.mode == "replay":
            return self._replay_call(key)
        return self._live_call(key, system, user)

    # ------------------------------------------------------------------ replay
    def _load_log(self) -> dict[str, list[dict]]:
        entries: dict[str, list[dict]] = {}
        if self.log_path.exists():
            with self.log_path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        entry = json.loads(line)
                        entries.setdefault(entry["key"], []).append(entry)
        return entries

    def _replay_call(self, key: str) -> LLMResponse:
        if self._replay is None:
            self._replay = self._load_log()
        logged = self._replay.get(key)
        if not logged:
            raise ReplayMissError(
                f"No logged answer for request {key[:12]}... in {self.log_path}. Replay mode "
                "(the default) only re-uses calls recorded in that file. To make new calls, set "
                f"{MODE_ENV_VAR}=live and provide credentials (ANTHROPIC_API_KEY or "
                "`ant auth login`). Prompts, model or effort may have changed since the log "
                "was recorded."
            )
        # Same order as the live run; after the last logged answer, keep returning it.
        index = min(self._cursor.get(key, 0), len(logged) - 1)
        self._cursor[key] = index + 1
        entry = logged[index]
        if entry.get("error"):
            # The live run hit an API error here; replay it so the outcome is identical.
            raise LLMCallError(entry["error"], transient=entry.get("transient", True))
        return LLMResponse(
            text=entry["response_text"],
            stop_reason=entry["stop_reason"],
            key=key,
            model=entry.get("response_model", entry.get("model")),
            request_id=entry.get("request_id"),
        )

    # ------------------------------------------------------------------ live
    def _live_call(self, key: str, system: str, user: str) -> LLMResponse:
        import anthropic  # only needed live; graders replaying need no package and no key

        if self._sdk is None:
            self._sdk = anthropic.Anthropic()  # credentials from env/profile, never hard-coded
        # The course requires every logged call to record the prompt, the PROVIDER, the exact
        # model version, the date and the raw response, so a reported number can be traced.
        base = {
            "key": key,
            "provider": PROVIDER,
            "model": LLM_MODEL,
            "system": system,
            "user": user,
        }
        try:
            response = self._sdk.beta.messages.create(
                model=LLM_MODEL,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": EFFORT},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        # Most specific first: RateLimitError is a subclass of APIStatusError.
        except anthropic.RateLimitError as exc:
            self._log_error(base, f"rate limited (HTTP 429): {exc.message}", transient=True)
        except anthropic.APIStatusError as exc:
            transient = exc.status_code >= 500
            self._log_error(base, f"API error HTTP {exc.status_code}: {exc.message}", transient)
        except anthropic.APIConnectionError as exc:
            self._log_error(base, f"network error: {exc}", transient=True)

        # (_log_error always raises, so from here on `response` exists.)
        # Read stop_reason before content: a refusal has no usable text.
        stop_reason = response.stop_reason
        # Keep only text blocks. Thinking blocks (empty by default on this model) and
        # fallback marker blocks are not part of the explanation.
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = response.usage
        entry = {
            **base,
            "response_text": text,
            "stop_reason": stop_reason,
            "response_model": getattr(response, "model", None),
            "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
            "request_id": getattr(response, "_request_id", None),
            "timestamp": datetime.now(UTC).isoformat(),
            # The full API response as returned (all content blocks, stop details, usage), so
            # the log holds the raw response, not only the text we extracted from it.
            "raw_response": _raw(response),
        }
        self._append(entry)
        return LLMResponse(
            text=text,
            stop_reason=stop_reason,
            key=key,
            model=entry["response_model"],
            request_id=entry["request_id"],
        )

    def _log_error(self, base: dict, message: str, transient: bool) -> NoReturn:
        """Log a failed live call (so replay reproduces it), then raise LLMCallError."""
        self._append(
            {
                **base,
                "response_text": None,
                "stop_reason": None,
                "error": message,
                "transient": transient,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )
        raise LLMCallError(message, transient=transient)

    def _append(self, entry: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        # Keep an in-memory replay index in sync, in case the same client later replays.
        if self._replay is not None:
            self._replay.setdefault(entry["key"], []).append(entry)
