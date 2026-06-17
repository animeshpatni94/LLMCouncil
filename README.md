# 🏛️ LLM Council

A local **and** deployable web app where a council of **diverse, open-weight LLMs** answers a
question, **peer-reviews each other anonymously**, and a **chairman** model synthesizes a final
answer. Inspired by Andrej Karpathy's [`llm-council`](https://github.com/karpathy/llm-council),
but using **only open-weight models** (primarily via [Groq](https://groq.com)), with optional
free web-search grounding and persistent run history.

The whole process is made **visible** (you watch each stage stream in) and **measurable** (an
eval harness scores the council against single models and against a same-size homogeneous
council).

---

## Research thesis

> A council of diverse, smaller open-weight models can — through retrieval + peer review +
> synthesis — approach the quality of a single frontier model on **some** question types, and
> **lineage diversity (not just model count)** is what makes peer review work.

We do **not** assume or claim the council matches a frontier model. The explicit goal is to
**measure where it does and does not.** The eval reports the result honestly whichever way it
falls.

**Why diversity matters:** four Llama variants share a lineage and therefore share blind spots —
they tend to make *correlated* errors and to agree with each other in peer review, which
invalidates the review signal. Models from distinct labs/lineages fail differently, so their
peer review carries more information. The app ships a **diverse** council and a same-size
**homogeneous** (all-Llama) council so you can test exactly this.

---

## ⚠️ Important: the Groq catalog shifted — read this before running

Groq deprecates model IDs **frequently**. Verified against
[console.groq.com/docs/models](https://console.groq.com/docs/models) and
[/docs/deprecations](https://console.groq.com/docs/deprecations) on **2026-06-16**:

| Model | Status on Groq (2026-06-16) |
|---|---|
| `llama-3.3-70b-versatile`, `llama-3.1-8b-instant` | ✅ active |
| `openai/gpt-oss-120b`, `openai/gpt-oss-20b` | ✅ active |
| `qwen/qwen3.6-27b` | ✅ active (**newest Qwen — used by `diverse`**) |
| `qwen/qwen3-32b` | ✅ active (older Qwen; kept for back-compat) |
| `meta-llama/llama-4-scout-17b-16e-instruct` | ✅ active |
| `moonshotai/kimi-k2-instruct` / `…-0905` | ❌ **deprecated** (10/10/25, 04/15/26) |
| `deepseek-r1-distill-llama-70b` | ❌ **deprecated** (10/02/25) |
| `qwen-qwq-32b`, `gemma2-9b-it`, `llama-3.1-70b-versatile`, `llama-4-maverick` | ❌ **deprecated** |

**Consequence:** Groq now hosts only **three clean chat lineages** — OpenAI (gpt-oss), Alibaba
(Qwen), Meta (Llama) — and **that is exactly what the diverse council uses.** (Kimi K2 and
DeepSeek were dropped from Groq; this app is intentionally **Groq-only**, so they aren't used.)

**You must re-verify these IDs before you run** — the table above will drift. The single source
of truth is the `MODELS` dict at the top of `council.py`; edit it there.

### Council presets

| Preset | Members | Lineages | Keys needed |
|---|---|---|---|
| **`diverse`** (default) | GPT-OSS 120B · Qwen3.6 27B · Llama 3.3 70B | 3 distinct | `GROQ_API_KEY` only |
| **`homogeneous`** (control) | Llama 3.3 70B · Llama 3.1 8B · Llama 4 Scout | 1 (all Meta) | `GROQ_API_KEY` only |

`diverse` and `homogeneous` are deliberately the **same size and both Groq-only**, so the only
variable that differs between them is **lineage diversity** — that is the experiment.

---

## The three-stage pipeline

```mermaid
flowchart TD
    Q(["User question"]) --> WS{"Web search<br/>enabled?"}
    WS -- yes --> SR[("Web search<br/>+ page fetch")]
    WS -- no --> CTX
    SR --> CTX["Shared context<br/>(same results for every member)"]

    CTX --> S1
    subgraph S1 ["Stage 1 · Independent answers — parallel, no model sees another's"]
        direction LR
        M1["Model A"]
        M2["Model B"]
        M3["Model C"]
    end

    S1 --> ANON["Anonymize → Response A / B / C…<br/>(all identity stripped)"]
    ANON --> S2
    subgraph S2 ["Stage 2 · Anonymized peer review — parallel"]
        direction LR
        R1["Reviewer A ranks"]
        R2["Reviewer B ranks"]
        R3["Reviewer C ranks"]
    end

    S2 --> BORDA["parse_ranking + Borda count<br/>(parse failures recorded, not hidden)"]
    BORDA --> CHAIR["Stage 3 · Chairman synthesis<br/>(sees answers + rankings + critiques)"]
    CHAIR --> FINAL(["Final answer"])
    FINAL --> DB[("SQLite run history")]
```

1. **Stage 1 — Independent answers.** Every council model answers in parallel; no model sees
   another's answer. If web search is on, the *same* grounding context (top-5 results plus the
   fetched page excerpts) is injected into every member's prompt (fair: we test the council
   mechanism, not who searched better).
2. **Stage 2 — Anonymized peer review.** Stage-1 answers are relabeled `Response A/B/C…` with
   all identity stripped (a model can't tell which response is its own). Each model ranks them on
   accuracy, reasoning, and completeness and must end with `FINAL RANKING: B > A > C`. Rankings
   are parsed robustly and aggregated with a **Borda count**. A parse failure is **recorded, not
   hidden** — weak models failing to produce a valid ranking is an expected, interesting result.
3. **Stage 3 — Chairman synthesis.** The chairman gets the question, all Stage-1 answers, and the
   Stage-2 rankings + critiques, and writes one final answer.

---

## Quickstart

```bash
# 1. install (Python 3.10+ recommended; the code also runs on 3.9)
pip install -r requirements.txt          # streamlit, openai, ddgs, matplotlib

# 2. set your free Groq key (see "Getting a Groq key" below)
export GROQ_API_KEY="gsk_...";            # macOS/Linux
#  setx GROQ_API_KEY "gsk_..."            # Windows (new shell after)

# 3a. sanity-check the pipeline logic offline (no key, no network)
python council.py --selftest

# 3b. one-question console demo (uses GROQ_API_KEY)
python council.py --question "If a train goes 60 mph for 2.5 hours, how far is that?"

# 4. launch the web app
streamlit run app.py

# 5. run the eval (downloads GSM8K automatically; be patient on the free tier)
python eval.py --n 20
```

### Getting a free Groq key

1. Go to **[console.groq.com](https://console.groq.com)** and sign in (free).
2. Open **API Keys → Create API Key**, copy the `gsk_...` value.
3. Set it as `GROQ_API_KEY` (see below). Groq's free tier is generous but **rate-limited** —
   every API call here retries with exponential backoff and respects `Retry-After`.

### Setting `GROQ_API_KEY`

The app reads keys from **environment variables** *or* **Streamlit secrets** — never hardcode a
key. Three options:

- **Env var (local):** `export GROQ_API_KEY="gsk_..."`
- **`.env` / shell profile:** add the `export` line to `~/.zshrc` / `~/.bashrc`.
- **Streamlit secrets (local or cloud):** copy `.streamlit/secrets.toml.example` to
  `.streamlit/secrets.toml` (git-ignored) and fill in the key. `app.py` bridges secrets into the
  environment automatically.

### `ddgs` (free web search)

`ddgs` (the renamed DuckDuckGo search package) is installed by `requirements.txt`. It needs **no
API key**. If a search fails (no results / network error), the council proceeds **ungrounded** and
logs it — searching never blocks a run.

The grounding pipeline is more than a raw snippet dump:

1. **Query rewrite** — a small fast model (`llama-3.1-8b`) distills the question into a keyword
   search query (full sentences make scraped engines return junk, e.g. "Country - Wikipedia").
2. **Multi-backend search** — tries Google → Bing → DuckDuckGo and takes the first that returns
   results, so one rate-limited backend doesn't zero out the run.
3. **Page-content fetch** — the top `FETCH_TOP_N` results are fetched (`requests` + `lxml`) and the
   query-relevant paragraphs are extracted, because *snippets often omit the actual fact*. Failures
   (timeouts, non-HTML) fall back to the snippet.
4. **Dated, authoritative context** — the context block states today's date and instructs the
   council (and the chairman, which also receives it) to treat the results as current and **not**
   refuse on the basis of a training cutoff.

All of this is tunable via the `SEARCH_RESULTS` / `FETCH_*` constants in `council.py`.

---

## Using the web app

- **Sidebar:** pick a **preset** (`diverse` / `homogeneous` / `custom`), adjust
  **council members**, choose the **chairman**, and toggle **web-search grounding**. A live
  panel shows which provider keys are set and the council's **lineage diversity**.
- **Council tab:** type a question. Stages stream in **progressively** — Stage-1 answers appear
  per-model as they finish (expandable, with latency + token counts); the Stage-2 ranking table
  and combined Borda ranking build up; the **parse-failure rate per model** is surfaced; and the
  chairman's final answer is **pinned at the top** once ready.
- **Multi-turn conversation:** the Council tab is a **thread** — follow-up questions ("why?",
  "compare that to X") are answered with the prior turns as context (each prior question + the
  council's final answer is fed back into Stage 1 and the chairman). Click **New chat** to clear
  the context and start fresh. Answers are written to be **detailed and well-structured** (direct
  answer first, then reasoning, nuances and examples).
- **History tab:** every run is saved to SQLite; click any past run to see full detail.

> The detailed answers + multi-turn context use more tokens per run, so on Groq's free tier you
> may hit the per-minute token limit sooner (the app retries automatically). Lower
> `ANSWER_MAX_TOKENS` / `CHAIR_MAX_TOKENS` / `HISTORY_MAX_TURNS` in `council.py` if you hit it often.

---

## Running the eval + reading the charts

```bash
python eval.py --n 20                      # 20 GSM8K questions, default conditions
python eval.py --n 50 --search-experiment  # also run diverse council + web search
python eval.py --dataset data/mydata.jsonl # swap dataset (JSONL: {"question":..,"answer":".. #### 42"})
python eval.py --concurrency 2             # gentler on the rate limit
```

For each question the harness scores: **(a)** each single model alone, **(b)** the diverse
council, **(c)** the chairman alone (= the single-model row for the chairman — the
"does the council beat just its chairman?" test), **(d)** the homogeneous council (the diversity
experiment), and **(e)** optionally diverse + search. GSM8K answers are extracted numerically
(the value after `####` for gold; a `Final answer:` line or the last number for predictions).

Outputs land in `eval_results/<timestamp>/`:

- **`accuracy_by_condition.png`** — one bar per condition. **Blue** = single models, **green** =
  the diverse council, **red** = the homogeneous council. Read it like this:
  - green **above the tallest blue** → the council beat every individual model.
  - green **above** the chairman's own blue bar → synthesis added value beyond the chairman.
  - **green vs red is the headline:** if green > red at equal council size, **lineage diversity**
    (not model count) is doing the work — the thesis holds. If they're equal, diversity didn't
    help *on this dataset*; report that honestly.
- **`parse_failure_by_model.png`** — each model's Stage-2 ranking parse-failure rate. Weaker
  models that can't reliably emit a parseable `FINAL RANKING` show up here; this is an expected,
  surfaced result, not a bug.
- **`results.json`** — every row, plus the accuracy and parse-failure summaries. All rows are
  also written to the SQLite `eval_runs` / `eval_results` tables.

> GSM8K is arithmetic reasoning — a case where a strong single reasoning model is hard to beat,
> so it's a deliberately tough test for the council. Swap in other datasets via `--dataset` to
> probe question types where diversity should help more (open-ended factual, multi-perspective).

---

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub (the `.gitignore` already excludes secrets and the DB).
2. On [share.streamlit.io](https://share.streamlit.io), create an app pointing at `app.py`.
3. In **App → Settings → Secrets**, paste your keys in TOML form:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
   `app.py` bridges `st.secrets` into the environment, so no code changes are needed.
4. **Note on persistence:** Community Cloud's filesystem is **ephemeral** — the SQLite history
   resets when the app sleeps/redeploys. For durable history, point `COUNCIL_DB` at a mounted
   volume, or swap to SQL Server (below).

---

## Architecture

```mermaid
flowchart LR
    subgraph ENTRY ["Entry points"]
        APP["app.py<br/>Streamlit UI<br/>(progressive stage reveal)"]
        EVAL["eval.py<br/>benchmark harness<br/>(GSM8K + charts)"]
    end

    CORE["council.py — core<br/>3-stage pipeline · CONFIG<br/>retry/backoff · ranking parser<br/>Borda count · web search"]

    STORE["storage.py<br/>Storage interface"]
    DB[("SQLite · council.db")]

    subgraph EXT ["External services"]
        GROQ[("Groq<br/>OpenAI-compatible API")]
        DDG[("DuckDuckGo<br/>ddgs — no key")]
    end

    APP --> CORE
    EVAL --> CORE
    APP --> STORE
    EVAL --> STORE
    CORE -. "CouncilResult dataclass" .-> STORE
    CORE --> GROQ
    CORE --> DDG
    STORE --> DB
```

*Both entry points import the **one** core pipeline (no duplication); all persistence is behind the
`Storage` interface; every model is reached through the OpenAI-compatible client, so the provider is
a config-only concern.*

| File | Responsibility |
|---|---|
| [`council.py`](council.py) | The shared 3-stage pipeline + `CONFIG`, retry/backoff, ranking parser, Borda, web search. Imported by **both** the app and the eval — one core loop, no duplication. |
| [`app.py`](app.py) | Streamlit UI: progressive stage reveal, toggles, metrics, History tab. |
| [`eval.py`](eval.py) | Benchmark harness, GSM8K extraction, the diversity experiment, matplotlib charts. |
| [`storage.py`](storage.py) | `Storage` interface + `SQLiteStorage`. All persistence lives behind the interface. |
| `requirements.txt` | `openai`, `streamlit`, `ddgs`, `matplotlib`. |
| `data/gsm8k_sample.jsonl` | Tiny offline fallback so eval runs without network. |

**Provider abstraction:** every model is reached through the OpenAI-compatible `openai` SDK with a
per-provider `base_url` (Groq's OpenAI-compatible endpoint by default). The Groq SDK is itself
OpenAI-compatible; using the OpenAI client uniformly keeps adding another OpenAI-compatible
provider a config-only change, even though this build ships **Groq-only**.

---

## Swapping SQLite → SQL Server (no pipeline rewrite)

All DB access goes through the `Storage` interface in `storage.py`; the pipeline never touches
SQL directly. To migrate:

1. Implement `SQLServerStorage(Storage)` (a documented skeleton is already in `storage.py`)
   against `pyodbc`, reusing the **same method signatures** as `SQLiteStorage`.
2. Port the DDL using the type map in the skeleton's docstring
   (`INTEGER PRIMARY KEY → INT IDENTITY(1,1)`, `TEXT → NVARCHAR(MAX)`, `REAL → FLOAT`,
   boolean `INTEGER → BIT`, `cur.lastrowid → SCOPE_IDENTITY()`). Parameter placeholders stay `?`.
3. Change **one line** — the body of `get_storage()` — to return the SQL Server backend.

The schema was kept portable on purpose: surrogate integer keys, ISO-8601 text timestamps, 0/1
booleans, JSON-as-text for sub-objects, parameterized queries, and no SQLite-only features.

---

## Reliability notes

- **Rate limits:** every model call retries up to `MAX_RETRIES` with exponential backoff + jitter
  and honors HTTP 429 / `Retry-After`. Concurrency is capped at `MAX_CONCURRENCY` (default 4).
  During eval you *will* hit limits — keep `--n` modest and `--concurrency` low.
- **Parse failures** are first-class data: a failed Stage-2 ranking counts as a no-vote and is
  tallied in the per-model parse-failure metric (UI + eval chart).
- **Reasoning models** (Qwen3, gpt-oss) wrap thinking in `<think>…</think>`; it's stripped
  from stored answers before parsing.

---

## What is verified vs. what needs your key

Verified in this environment (no API key): the ranking parser + Borda aggregation
(`python council.py --selftest`), free web search end-to-end, the SQLite round-trip, the eval's
GSM8K extraction + chart rendering, and that the Streamlit app loads and its controls work. The
**live model calls** (Stages 1–3 against Groq) require your `GROQ_API_KEY` — run
`python council.py` once after setting it to confirm end-to-end before relying on the eval.

---

## Configuration

Everything you'd want to change lives in the **`CONFIG` block at the top of `council.py`**:
`PROVIDERS`, `MODELS`, `PRESETS`, `CHAIRMAN_KEY`, concurrency/retry/token knobs. **Re-verify every
model ID at [console.groq.com/docs/models](https://console.groq.com/docs/models) before each
run** — the comment at the top of that block says so too.
