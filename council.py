"""
council.py — the shared three-stage "LLM Council" pipeline.

Imported by BOTH app.py (Streamlit UI) and eval.py (benchmark harness). There is exactly
one implementation of the core loop here; nothing downstream re-implements it.

Pipeline
--------
Stage 1  Independent answers  : every council model answers the question in parallel, each
                                blind to the others (optionally with shared web-search context).
Stage 2  Anonymized peer review: Stage-1 answers are relabeled "Response A/B/C..." with all
                                identity stripped, shown to every model, and each model ranks
                                them. Rankings are parsed and aggregated with a Borda count.
Stage 3  Chairman synthesis    : a chairman model gets the question, all Stage-1 answers and
                                the peer rankings/critiques, and writes one final answer.

Design notes
------------
* Provider-agnostic: every model is reached through the OpenAI-compatible `openai` SDK with a
  per-provider base_url (Groq only). The per-provider design keeps adding another OpenAI-
  compatible provider a config-only change. The Groq SDK is itself OpenAI-compatible; using the OpenAI
  client uniformly is the simplest way to honor "same OpenAI-compatible interface" for all.
* Every network call is wrapped in retry-with-exponential-backoff that respects HTTP 429 and
  the Retry-After header (Groq's free tier WILL rate-limit you during eval).
* The ranking parser is deliberately forgiving; a parse failure is recorded (not hidden) and
  counts toward each model's Stage-2 parse-failure metric.
"""

from __future__ import annotations

import os
import re
import json
import time
import random
import logging
import datetime
from dataclasses import dataclass, field, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, List, Dict, Any, Tuple, Iterator

log = logging.getLogger("council")

# The OpenAI SDK is optional at import time so this module's pure-logic helpers (parser, Borda,
# self-test) can be imported and tested without the dependency installed or any API key present.
try:
    from openai import OpenAI
    from openai import (
        RateLimitError,
        APITimeoutError,
        APIConnectionError,
        InternalServerError,
    )
    _OPENAI_IMPORT_ERROR = None
except Exception as _e:  # pragma: no cover - exercised only when openai isn't installed
    OpenAI = None
    RateLimitError = APITimeoutError = APIConnectionError = InternalServerError = ()
    _OPENAI_IMPORT_ERROR = _e


# =============================================================================================
# CONFIG  —  EDIT ME.  *** RE-VERIFY EVERY MODEL ID BEFORE RUNNING ***
# =============================================================================================
# Groq deprecates model IDs frequently. Verify the catalog at:
#   https://console.groq.com/docs/models   and   https://console.groq.com/docs/deprecations
#
# Verified on 2026-06-16:
#   ACTIVE on Groq : llama-3.3-70b-versatile, llama-3.1-8b-instant, openai/gpt-oss-120b,
#                    openai/gpt-oss-20b, qwen/qwen3-32b, meta-llama/llama-4-scout-17b-16e-instruct,
#                    groq/compound, groq/compound-mini
#   DEAD on Groq   : moonshotai/kimi-k2-instruct (10/10/25), moonshotai/kimi-k2-instruct-0905
#                    (04/15/26), deepseek-r1-distill-llama-70b (10/02/25), qwen-qwq-32b,
#                    gemma2-9b-it, llama-3.1-70b-versatile, llama-4-maverick  -> these now ERROR.
#
# Consequence: Groq currently hosts only THREE clean chat lineages (OpenAI gpt-oss, Alibaba
# Qwen, Meta Llama) — which is exactly what the diverse council uses. This app is Groq-only; to
# add another lineage later, add an entry to PROVIDERS and a model below (the design allows it).

# ---- Providers (OpenAI-compatible endpoints). Keys come from env vars (or Streamlit secrets
#      bridged into the env by app.py). NEVER hardcode a key here. ----
PROVIDERS: Dict[str, Dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
    },
}

# ---- Model registry. `key` is the short id used in presets/DB/UI. `family` is the LINEAGE,
#      which is what the diversity thesis is about (distinct lineages -> decorrelated errors). ----
MODELS: Dict[str, Dict[str, str]] = {
    # --- Groq-hosted, distinct lineages (no extra key needed) ---
    "gpt-oss-120b": {"provider": "groq", "model": "openai/gpt-oss-120b",
                     "label": "GPT-OSS 120B", "family": "OpenAI"},
    "gpt-oss-20b":  {"provider": "groq", "model": "openai/gpt-oss-20b",
                     "label": "GPT-OSS 20B", "family": "OpenAI"},
    "qwen3-32b":    {"provider": "groq", "model": "qwen/qwen3-32b",
                     "label": "Qwen3 32B", "family": "Alibaba Qwen"},
    "llama-3.3-70b": {"provider": "groq", "model": "llama-3.3-70b-versatile",
                      "label": "Llama 3.3 70B", "family": "Meta Llama"},
    "llama-3.1-8b": {"provider": "groq", "model": "llama-3.1-8b-instant",
                     "label": "Llama 3.1 8B", "family": "Meta Llama"},
    "llama-4-scout": {"provider": "groq", "model": "meta-llama/llama-4-scout-17b-16e-instruct",
                      "label": "Llama 4 Scout 17B", "family": "Meta Llama"},
}

# ---- Council presets ----
# `diverse` and `homogeneous` are the SAME SIZE and both Groq-only, so the only variable that
# differs between them is lineage diversity — that is precisely the experiment.
PRESETS: Dict[str, List[str]] = {
    # Default. 3 distinct lineages, runs with only GROQ_API_KEY.
    "diverse": ["gpt-oss-120b", "qwen3-32b", "llama-3.3-70b"],

    # Control for the diversity experiment: 3 Meta-Llama variants (one lineage), Groq-only.
    "homogeneous": ["llama-3.3-70b", "llama-3.1-8b", "llama-4-scout"],
}

DEFAULT_PRESET = "diverse"
CHAIRMAN_KEY = "llama-3.3-70b"   # capability anchor; configurable in the UI / eval.

# ---- Generation + reliability knobs (all configurable) ----
MAX_CONCURRENCY = 4        # concurrent API calls; keep small for Groq free tier
MAX_RETRIES = 6            # per call, on 429 / 5xx / timeout
BACKOFF_BASE = 1.5         # seconds; sleep = BACKOFF_BASE * 2**attempt (capped), + jitter
BACKOFF_CAP = 45.0
REQUEST_TIMEOUT = 120      # seconds per request
TEMPERATURE = 0.3
ANSWER_MAX_TOKENS = 2048   # Stage 1 / single-model answers (room for reasoning models)
REVIEW_MAX_TOKENS = 2048   # Stage 2 reviews
CHAIR_MAX_TOKENS = 2048    # Stage 3 synthesis
SEARCH_RESULTS = 5         # web-search results to inject as shared context

# =============================================================================================
# Prompts
# =============================================================================================
STAGE1_SYSTEM = (
    "You are an expert member of an advisory council. Answer the user's question as accurately, "
    "completely, and clearly as you can. Show the key reasoning steps that lead to your answer. "
    "Do NOT mention your own name, model, version, or developer/lab. "
    "End your response with a final line of the exact form 'Final answer: <answer>'."
)

STAGE2_SYSTEM = (
    "You are an impartial judge on an advisory council. You will see several anonymized responses "
    "to a question. Judge them ONLY on accuracy, quality of reasoning, and completeness. You do "
    "not know which response is whose and must not try to guess. Keep your reasoning concise."
)

CHAIRMAN_SYSTEM = (
    "You are the Chairman of an advisory council. Using the members' independent answers and their "
    "anonymous peer rankings, synthesize a single, definitive, well-reasoned final answer to the "
    "user's question. Resolve disagreements with your own judgment and prefer better-supported "
    "claims. Produce ONE coherent answer — do not merely list the responses. If the question is "
    "mathematical, end with a clear 'Final answer: <answer>' line."
)


# =============================================================================================
# Data classes
# =============================================================================================
@dataclass
class CallResult:
    text: str
    ok: bool
    latency: float
    prompt_tokens: int
    completion_tokens: int
    attempts: int = 1
    error: Optional[str] = None


@dataclass
class Stage1Answer:
    model_key: str
    label: str
    family: str
    answer: str
    ok: bool
    latency: float
    prompt_tokens: int
    completion_tokens: int
    error: Optional[str] = None


@dataclass
class Stage2Review:
    model_key: str                  # the reviewer
    label: str
    raw: str                        # full review text
    ranking: Optional[List[str]]    # ordered anon labels, best-first; None on parse failure
    parse_ok: bool
    latency: float
    prompt_tokens: int
    completion_tokens: int
    error: Optional[str] = None


@dataclass
class CouncilResult:
    question: str
    preset: str
    council_keys: List[str]
    chairman_key: str
    search_enabled: bool
    search_results: List[Dict[str, str]]
    stage1: List[Stage1Answer]
    stage2: List[Stage2Review]
    anon_map: Dict[str, str]                 # anon label -> model_key (de-anonymization; not shown to models)
    combined_ranking: List[Tuple[str, float]]  # (model_key, borda_score), best-first
    final_answer: str
    chairman_ok: bool
    chairman_latency: float
    chairman_prompt_tokens: int
    chairman_completion_tokens: int
    chairman_error: Optional[str]
    started_at: str
    finished_at: str

    # ---- convenience ----
    def parse_failure_rate(self) -> float:
        if not self.stage2:
            return 0.0
        fails = sum(1 for r in self.stage2 if not r.parse_ok)
        return fails / len(self.stage2)

    def label_of(self, model_key: str) -> str:
        return MODELS.get(model_key, {}).get("label", model_key)


# =============================================================================================
# Provider clients
# =============================================================================================
_clients: Dict[str, Any] = {}


def _client_for(provider_key: str):
    """Lazily build & cache an OpenAI-compatible client for a provider. Raises a clear error
    if the SDK is missing or the provider's API key env var is unset."""
    if OpenAI is None:
        raise RuntimeError(
            "The 'openai' package is not installed (pip install -r requirements.txt). "
            "Original import error: %s" % (_OPENAI_IMPORT_ERROR,)
        )
    if provider_key in _clients:
        return _clients[provider_key]
    if provider_key not in PROVIDERS:
        raise RuntimeError("Unknown provider '%s'" % provider_key)
    p = PROVIDERS[provider_key]
    api_key = os.environ.get(p["api_key_env"])
    if not api_key:
        raise RuntimeError(
            "Missing API key: set the %s environment variable (or Streamlit secret) for "
            "provider '%s'." % (p["api_key_env"], provider_key)
        )
    client = OpenAI(
        base_url=p["base_url"],
        api_key=api_key,
        timeout=REQUEST_TIMEOUT,
        max_retries=0,   # we do our own retry/backoff below
    )
    _clients[provider_key] = client
    return client


def reset_clients() -> None:
    """Drop cached provider clients so newly-set API keys (e.g. entered in the UI) take effect."""
    _clients.clear()


def key_available(model_key: str) -> bool:
    """True if the env var for this model's provider is set."""
    cfg = MODELS.get(model_key)
    if not cfg:
        return False
    env = PROVIDERS[cfg["provider"]]["api_key_env"]
    return bool(os.environ.get(env))


def missing_keys(council_keys: List[str]) -> List[Tuple[str, str]]:
    """Return [(model_key, env_var), ...] for members whose provider key is missing."""
    out = []
    for k in council_keys:
        cfg = MODELS.get(k)
        if not cfg:
            continue
        env = PROVIDERS[cfg["provider"]]["api_key_env"]
        if not os.environ.get(env):
            out.append((k, env))
    return out


def is_rate_limit_error(text: Optional[str]) -> bool:
    """Heuristic: does this error string indicate HTTP 429 / rate limiting / quota exhaustion?
    Used by the UI to show a friendly 'contact for more usage' message instead of a raw error."""
    if not text:
        return False
    t = text.lower()
    return ("ratelimit" in t or "rate limit" in t or "429" in t
            or "too many requests" in t or "quota" in t)


# =============================================================================================
# Low-level model call with retry/backoff
# =============================================================================================
def _is_retryable(e: Exception) -> bool:
    if isinstance(e, (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)):
        return True
    status = getattr(e, "status_code", None)
    if status is None:
        status = getattr(getattr(e, "response", None), "status_code", None)
    return status in (408, 409, 425, 429, 500, 502, 503, 504)


def _retry_after_seconds(e: Exception) -> Optional[float]:
    resp = getattr(e, "response", None)
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    val = None
    try:
        val = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:
        return None
    if not val:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _strip_reasoning(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models (Qwen3, gpt-oss, ...).
    If a closing tag exists, keep only what follows the last one (handles truncated openings)."""
    if not text:
        return ""
    low = text.lower()
    if "</think>" in low:
        idx = low.rfind("</think>")
        text = text[idx + len("</think>"):]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
    return text.strip()


def call_model(model_key: str, messages: List[Dict[str, str]],
               temperature: float = TEMPERATURE,
               max_tokens: int = ANSWER_MAX_TOKENS) -> CallResult:
    """Single chat completion with retry/backoff. Never raises for an API failure — returns a
    CallResult with ok=False and the error string so the pipeline can record it and move on."""
    cfg = MODELS[model_key]
    try:
        client = _client_for(cfg["provider"])
    except Exception as e:
        return CallResult("", False, 0.0, 0, 0, attempts=0, error=str(e))

    last_err: Optional[str] = None
    for attempt in range(MAX_RETRIES):
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=cfg["model"],
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            dt = time.time() - t0
            choice = resp.choices[0]
            text = _strip_reasoning(choice.message.content or "")
            usage = getattr(resp, "usage", None)
            pt = int(getattr(usage, "prompt_tokens", 0) or 0)
            ct = int(getattr(usage, "completion_tokens", 0) or 0)
            return CallResult(text, True, dt, pt, ct, attempts=attempt + 1)
        except Exception as e:  # noqa: BLE001 - we deliberately treat all API errors uniformly
            dt = time.time() - t0
            last_err = "%s: %s" % (type(e).__name__, e)
            if not _is_retryable(e) or attempt == MAX_RETRIES - 1:
                return CallResult("", False, dt, 0, 0, attempts=attempt + 1, error=last_err)
            ra = _retry_after_seconds(e)
            sleep = ra if ra is not None else min(BACKOFF_CAP, BACKOFF_BASE * (2 ** attempt))
            sleep += random.uniform(0, 0.4 * max(sleep, 0.1))  # full-ish jitter
            log.warning("[%s] %s -> retry %d/%d in %.1fs", model_key, last_err,
                        attempt + 1, MAX_RETRIES, sleep)
            time.sleep(sleep)
    return CallResult("", False, 0.0, 0, 0, attempts=MAX_RETRIES, error=last_err)


# =============================================================================================
# Web search (free, no API key) — shared context injected identically into every member
# =============================================================================================
def web_search(query: str, max_results: int = SEARCH_RESULTS) -> List[Dict[str, str]]:
    """Run a DuckDuckGo search via ddgs. Returns a list of {title, snippet, url}. Returns [] on
    any failure (no results / network error / missing package) — the caller proceeds ungrounded."""
    try:
        try:
            from ddgs import DDGS            # new package name
        except Exception:
            from duckduckgo_search import DDGS  # legacy fallback
    except Exception as e:
        log.warning("ddgs not available (%s); proceeding without search.", e)
        return []

    q = (query or "").strip()
    if not q:
        return []
    try:
        rows = list(DDGS().text(q, max_results=max_results))
    except Exception as e:
        log.warning("web search failed (%s); proceeding without context.", e)
        return []

    out: List[Dict[str, str]] = []
    for r in rows[:max_results]:
        out.append({
            "title": (r.get("title") or "").strip(),
            "snippet": (r.get("body") or r.get("snippet") or "").strip(),
            "url": (r.get("href") or r.get("url") or r.get("link") or "").strip(),
        })
    return out


def _format_search_context(results: List[Dict[str, str]]) -> str:
    if not results:
        return ""
    lines = ["Web search results you MAY use as context (they may or may not be relevant):"]
    for i, r in enumerate(results, 1):
        lines.append("[%d] %s\n%s\n(%s)" % (i, r.get("title", ""), r.get("snippet", ""), r.get("url", "")))
    return "\n".join(lines)


# =============================================================================================
# Stage 1 — independent answers
# =============================================================================================
def _stage1_messages(question: str, search_results: Optional[List[Dict[str, str]]]) -> List[Dict[str, str]]:
    user = ""
    ctx = _format_search_context(search_results or [])
    if ctx:
        user += ctx + "\n\n"
    user += "Question: " + question
    return [{"role": "system", "content": STAGE1_SYSTEM}, {"role": "user", "content": user}]


def independent_answer(model_key: str, question: str,
                       search_results: Optional[List[Dict[str, str]]] = None,
                       max_tokens: int = ANSWER_MAX_TOKENS) -> Stage1Answer:
    """One model's independent answer. Reused by Stage 1 AND by eval conditions (a)/(c)."""
    cfg = MODELS[model_key]
    r = call_model(model_key, _stage1_messages(question, search_results), max_tokens=max_tokens)
    return Stage1Answer(
        model_key=model_key, label=cfg["label"], family=cfg["family"],
        answer=r.text, ok=r.ok, latency=r.latency,
        prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens, error=r.error,
    )


# =============================================================================================
# Stage 2 — anonymized peer review + ranking parser + Borda aggregation
# =============================================================================================
def _format_anon_blocks(answers: List[Stage1Answer], labels: List[str]) -> str:
    blocks = []
    for lab, a in zip(labels, answers):
        blocks.append("Response %s:\n%s" % (lab, a.answer.strip()))
    return "\n\n".join(blocks)


def _stage2_messages(question: str, blocks: str, labels: List[str]) -> List[Dict[str, str]]:
    example = " > ".join(labels) if labels else "A > B"
    user = (
        "Question:\n%s\n\n"
        "Here are the anonymized responses:\n\n%s\n\n"
        "Rank ALL responses from best to worst on accuracy, reasoning, and completeness, with a "
        "brief justification (2-5 sentences total). Then, on the FINAL line, output EXACTLY this "
        "format and nothing after it:\n"
        "FINAL RANKING: %s"
    ) % (question, blocks, example)
    return [{"role": "system", "content": STAGE2_SYSTEM}, {"role": "user", "content": user}]


# Match "FINAL RANKING: A > B > C" (tolerant of case, spacing, ., ), -, , or > separators).
_FINAL_RANKING_RE = re.compile(r"final\s*ranking\s*[:\-]?\s*(.+)", re.IGNORECASE)


def parse_ranking(text: str, valid_labels: List[str]) -> Optional[List[str]]:
    """Extract an ordered best-first list of anon labels from a review.

    Returns the ordered list of distinct valid labels, or None on parse failure. A result is
    considered a successful parse when at least 2 distinct valid labels are recovered. Robust
    to: a 'FINAL RANKING:' line anywhere, or — as a fallback — the last line that looks like an
    'A > B > C' ordering.
    """
    if not text:
        return None
    valid = set(valid_labels)

    def _extract(segment: str) -> List[str]:
        found: List[str] = []
        # Single-letter tokens like A, B, C (word-bounded) preserve order and ignore prose.
        for tok in re.findall(r"\b([A-Z])\b", segment.upper()):
            if tok in valid and tok not in found:
                found.append(tok)
        return found

    # Primary: an explicit FINAL RANKING marker (take the LAST such occurrence).
    matches = list(_FINAL_RANKING_RE.finditer(text))
    if matches:
        seq = _extract(matches[-1].group(1))
        if len(seq) >= 2:
            return seq

    # Fallback: scan lines bottom-up for an 'X > Y > Z' style ordering.
    for line in reversed([ln.strip() for ln in text.splitlines() if ln.strip()]):
        if ">" in line:
            seq = _extract(line)
            if len(seq) >= 2:
                return seq
    return None


def _review(reviewer_key: str, question: str, blocks: str, labels: List[str]) -> Stage2Review:
    cfg = MODELS[reviewer_key]
    r = call_model(reviewer_key, _stage2_messages(question, blocks, labels),
                   max_tokens=REVIEW_MAX_TOKENS)
    ranking = parse_ranking(r.text, labels) if r.ok else None
    parse_ok = ranking is not None
    return Stage2Review(
        model_key=reviewer_key, label=cfg["label"], raw=r.text, ranking=ranking,
        parse_ok=parse_ok, latency=r.latency,
        prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens, error=r.error,
    )


def borda(reviews: List[Stage2Review], anon_map: Dict[str, str],
          candidate_keys: List[str]) -> List[Tuple[str, float]]:
    """Aggregate parsed rankings into a combined ordering via Borda count.

    For each reviewer that produced a valid ranking of m items, the i-th (0-based) item gets
    (m-1-i) points. Parse failures contribute nothing (a no-vote). Returns (model_key, score)
    best-first; ties broken by model_key for determinism.
    """
    scores: Dict[str, float] = {k: 0.0 for k in candidate_keys}
    for rev in reviews:
        if not rev.parse_ok or not rev.ranking:
            continue
        ranked = [lab for lab in rev.ranking if lab in anon_map]
        m = len(ranked)
        for i, lab in enumerate(ranked):
            mk = anon_map[lab]
            if mk in scores:
                scores[mk] += (m - 1 - i)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


# =============================================================================================
# Stage 3 — chairman synthesis
# =============================================================================================
def _chairman_messages(question: str, answers: List[Stage1Answer], labels: List[str],
                       reviews: List[Stage2Review], combined: List[Tuple[str, float]],
                       anon_map: Dict[str, str]) -> List[Dict[str, str]]:
    parts = ["Question:\n%s\n" % question, "Independent answers from the council (anonymized):"]
    for lab, a in zip(labels, answers):
        parts.append("\n[%s]\n%s" % (lab, a.answer.strip()))

    model_to_label = {v: k for k, v in anon_map.items()}
    if combined:
        order = [model_to_label.get(mk, "?") for mk, _ in combined if mk in model_to_label]
        if order:
            parts.append("\nCombined peer ranking (best to worst): " + " > ".join(order))

    crits = [r for r in reviews if r.raw.strip()]
    if crits:
        parts.append("\nPeer reviews / critiques:")
        for i, r in enumerate(crits, 1):
            parts.append("- Reviewer %d: %s" % (i, r.raw.strip()))

    parts.append(
        "\nNow synthesize the single best final answer to the question. Weigh the answers using "
        "the peer ranking and your own judgment."
    )
    return [{"role": "system", "content": CHAIRMAN_SYSTEM},
            {"role": "user", "content": "\n".join(parts)}]


# =============================================================================================
# Orchestration
# =============================================================================================
def _now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def resolve_council(preset_or_keys) -> List[str]:
    """Accept a preset name or an explicit list of model keys; return a validated list of keys."""
    if isinstance(preset_or_keys, str):
        keys = PRESETS.get(preset_or_keys)
        if keys is None:
            raise ValueError("Unknown preset '%s'. Known: %s" % (preset_or_keys, list(PRESETS)))
        keys = list(keys)
    else:
        keys = list(preset_or_keys)
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        raise ValueError("Unknown model keys: %s" % unknown)
    return keys


def run_council_stream(question: str, council_keys: List[str], chairman_key: str = CHAIRMAN_KEY,
                       use_search: bool = True, preset: str = "custom") -> Iterator[Dict[str, Any]]:
    """Run the full pipeline, yielding event dicts as each piece completes so a UI can reveal
    stages progressively. The final event is {"type": "result", "result": CouncilResult}.

    Event types: search_start, search_done, stage1_start, stage1_answer, stage1_done,
    stage2_start, stage2_review, stage2_done, stage2_skipped, stage3_start, stage3_done, result.
    """
    started = _now_iso()
    council_keys = list(council_keys)

    # ---- optional shared web-search grounding (identical context for everyone) ----
    search_results: List[Dict[str, str]] = []
    if use_search:
        yield {"type": "search_start", "query": question}
        search_results = web_search(question, SEARCH_RESULTS)
        yield {"type": "search_done", "results": search_results}

    # ---- Stage 1: independent answers, in parallel ----
    yield {"type": "stage1_start", "models": council_keys}
    stage1_by_key: Dict[str, Stage1Answer] = {}
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as ex:
        futs = {ex.submit(independent_answer, k, question, search_results): k for k in council_keys}
        for fut in as_completed(futs):
            k = futs[fut]
            try:
                ans = fut.result()
            except Exception as e:  # pragma: no cover - independent_answer already catches
                cfg = MODELS[k]
                ans = Stage1Answer(k, cfg["label"], cfg["family"], "", False, 0.0, 0, 0, str(e))
            stage1_by_key[k] = ans
            yield {"type": "stage1_answer", "answer": ans}
    stage1 = [stage1_by_key[k] for k in council_keys]
    yield {"type": "stage1_done", "stage1": stage1}

    # ---- anonymize successful answers (shuffle once; identical labels for all reviewers) ----
    ok_answers = [a for a in stage1 if a.ok and a.answer.strip()]
    shuffled = ok_answers[:]
    random.shuffle(shuffled)
    labels = [chr(ord("A") + i) for i in range(len(shuffled))]
    anon_map = {labels[i]: shuffled[i].model_key for i in range(len(shuffled))}

    # ---- Stage 2: anonymized peer review ----
    stage2: List[Stage2Review] = []
    combined: List[Tuple[str, float]] = [(a.model_key, 0.0) for a in ok_answers]
    if len(ok_answers) >= 2:
        yield {"type": "stage2_start", "labels": labels}
        blocks = _format_anon_blocks(shuffled, labels)
        with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as ex:
            futs = {ex.submit(_review, rk, question, blocks, labels): rk for rk in council_keys}
            for fut in as_completed(futs):
                rev = fut.result()
                stage2.append(rev)
                yield {"type": "stage2_review", "review": rev}
        order = {k: i for i, k in enumerate(council_keys)}
        stage2.sort(key=lambda r: order.get(r.model_key, 1_000))
        combined = borda(stage2, anon_map, [a.model_key for a in ok_answers])
        yield {"type": "stage2_done", "combined": combined, "anon_map": anon_map}
    else:
        yield {"type": "stage2_skipped",
               "reason": "fewer than 2 successful Stage-1 answers; nothing to rank"}

    # ---- Stage 3: chairman synthesis ----
    yield {"type": "stage3_start", "chairman": chairman_key}
    if ok_answers:
        cr = call_model(chairman_key,
                        _chairman_messages(question, shuffled, labels, stage2, combined, anon_map),
                        max_tokens=CHAIR_MAX_TOKENS)
    else:
        cr = CallResult("", False, 0.0, 0, 0, error="No successful Stage-1 answers to synthesize.")
    yield {"type": "stage3_done", "final": cr}

    result = CouncilResult(
        question=question, preset=preset, council_keys=council_keys, chairman_key=chairman_key,
        search_enabled=use_search, search_results=search_results,
        stage1=stage1, stage2=stage2, anon_map=anon_map, combined_ranking=combined,
        final_answer=cr.text, chairman_ok=cr.ok, chairman_latency=cr.latency,
        chairman_prompt_tokens=cr.prompt_tokens, chairman_completion_tokens=cr.completion_tokens,
        chairman_error=cr.error, started_at=started, finished_at=_now_iso(),
    )
    yield {"type": "result", "result": result}


def run_council(question: str, council_keys: List[str], chairman_key: str = CHAIRMAN_KEY,
                use_search: bool = True, preset: str = "custom") -> CouncilResult:
    """Blocking convenience wrapper used by eval.py and the console demo."""
    result: Optional[CouncilResult] = None
    for ev in run_council_stream(question, council_keys, chairman_key, use_search, preset):
        if ev["type"] == "result":
            result = ev["result"]
    assert result is not None
    return result


# =============================================================================================
# Self-test (offline; no API key, no openai package needed) + live console demo
# =============================================================================================
def _selftest() -> bool:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("  PASS " if cond else "  FAIL ") + name)
        ok = ok and cond

    print("Ranking parser:")
    check("clean 'FINAL RANKING: B > A > C'",
          parse_ranking("blah\nFINAL RANKING: B > A > C", ["A", "B", "C"]) == ["B", "A", "C"])
    check("lowercase + dotted 'final ranking - c. a. b'",
          parse_ranking("final ranking - C. A. B", ["A", "B", "C"]) == ["C", "A", "B"])
    check("prose with letters, marker present",
          parse_ranking("I think A is best.\nFINAL RANKING: A > C > B > D", ["A", "B", "C", "D"])
          == ["A", "C", "B", "D"])
    check("fallback to last 'A > B' line (no marker)",
          parse_ranking("Ranking:\nC > A > B", ["A", "B", "C"]) == ["C", "A", "B"])
    check("garbage -> None",
          parse_ranking("I cannot rank these responses.", ["A", "B", "C"]) is None)
    check("single label -> None (need >=2)",
          parse_ranking("FINAL RANKING: A", ["A", "B", "C"]) is None)
    check("ignores invalid letters",
          parse_ranking("FINAL RANKING: Z > B > A", ["A", "B"]) == ["B", "A"])

    print("Borda aggregation:")
    anon = {"A": "m1", "B": "m2", "C": "m3"}
    revs = [
        Stage2Review("m1", "M1", "", ["A", "B", "C"], True, 0, 0, 0),  # A=2 B=1 C=0
        Stage2Review("m2", "M2", "", ["B", "A", "C"], True, 0, 0, 0),  # B=2 A=1 C=0
        Stage2Review("m3", "M3", "", None, False, 0, 0, 0),            # no-vote
    ]
    res = borda(revs, anon, ["m1", "m2", "m3"])
    # m1: 2+1=3, m2: 1+2=3 (tie -> m1 first by key), m3: 0
    check("borda totals + tie-break", res == [("m1", 3.0), ("m2", 3.0), ("m3", 0.0)])

    print("Reasoning stripper:")
    check("<think> removed",
          _strip_reasoning("<think>secret</think>Final answer: 42") == "Final answer: 42")
    check("keeps text after last </think>",
          _strip_reasoning("a</think>b").endswith("b"))

    print("\n%s" % ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
    return ok


def _demo(question: str, use_search: bool = False) -> None:
    """Live end-to-end demo printed to the console (build step 2). Needs GROQ_API_KEY."""
    keys = resolve_council(DEFAULT_PRESET)
    miss = missing_keys(keys + [CHAIRMAN_KEY])
    if miss:
        print("Missing keys for: %s" % miss)
        print("Set GROQ_API_KEY and re-run. (Showing config only.)")
        return
    print("Council (%s): %s" % (DEFAULT_PRESET, [MODELS[k]["label"] for k in keys]))
    print("Chairman: %s" % MODELS[CHAIRMAN_KEY]["label"])
    print("Web-search grounding: %s\nQuestion: %s\n" % ("ON" if use_search else "off", question))
    print("=" * 80)
    for ev in run_council_stream(question, keys, CHAIRMAN_KEY, use_search=use_search, preset=DEFAULT_PRESET):
        t = ev["type"]
        if t == "search_done":
            res = ev["results"]
            print("\n[SEARCH] %d shared results injected identically into every member's prompt:" % len(res))
            for i, r in enumerate(res, 1):
                print("   [%d] %s (%s)" % (i, r.get("title", ""), r.get("url", "")))
            if not res:
                print("   (no results / search failed -> council proceeds ungrounded)")
        elif t == "stage1_answer":
            a = ev["answer"]
            status = "ok" if a.ok else ("ERROR: %s" % a.error)
            print("\n[STAGE 1] %s (%.1fs, %d+%d tok) %s" %
                  (a.label, a.latency, a.prompt_tokens, a.completion_tokens, status))
            print((a.answer[:600] + " ...") if len(a.answer) > 600 else a.answer)
        elif t == "stage2_review":
            r = ev["review"]
            print("\n[STAGE 2] %s ranked: %s (parse_ok=%s)" %
                  (r.label, r.ranking, r.parse_ok))
        elif t == "stage2_done":
            print("\n[STAGE 2] Combined ranking (Borda):")
            for mk, sc in ev["combined"]:
                print("   %-18s %.1f" % (MODELS[mk]["label"], sc))
        elif t == "stage3_done":
            cr = ev["final"]
            print("\n" + "=" * 80)
            print("[STAGE 3] CHAIRMAN FINAL ANSWER (%.1fs):\n" % cr.latency)
            print(cr.text if cr.ok else ("ERROR: %s" % cr.error))
            print("=" * 80)


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    ap = argparse.ArgumentParser(description="LLM Council pipeline")
    ap.add_argument("--selftest", action="store_true", help="run offline parser/Borda tests")
    ap.add_argument("--question", default="If a train travels 60 mph for 2.5 hours, how far does it go?",
                    help="question for the live console demo")
    ap.add_argument("--search", action="store_true",
                    help="enable web-search grounding (shared context injected into every member)")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(0 if _selftest() else 1)
    _demo(args.question, use_search=args.search)
