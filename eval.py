"""
eval.py — benchmark harness for the LLM Council. Shares council.py (no duplicated core loop).

Hypothesis under test:
    Lineage DIVERSITY — not raw model count — is what makes a council's peer review work.
    The `diverse` and `homogeneous` presets are the SAME SIZE and both Groq-only, so comparing
    them isolates lineage diversity as the only variable.

Conditions scored per question (GSM8K by default):
    (a) each single model alone
    (b) the full DIVERSE council                     (chairman's synthesized answer)
    (c) the chairman model alone                     (= the single-model row for the chairman;
                                                       printed explicitly as the council-vs-chairman test)
    (d) the HOMOGENEOUS (all-Llama) council          (the diversity experiment)
    (e) optionally  diverse council + web search     (--search-experiment)

Outputs: a console table, raw JSON, rows persisted to SQLite (eval tables), and two PNG charts:
    accuracy_by_condition.png   and   parse_failure_by_model.png

Usage:
    python eval.py --n 20                       # 20 GSM8K questions, default conditions
    python eval.py --n 50 --search-experiment   # also run diverse+search
    python eval.py --dataset data/mydata.jsonl  # swap dataset (JSONL with question/answer fields)

Be patient: Groq's free tier WILL rate-limit. Calls retry with backoff (see council.py); keep
--n modest and --concurrency small.
"""

from __future__ import annotations

import os
import re
import json
import time
import argparse
import datetime
import urllib.request
from collections import defaultdict, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

import council
from council import MODELS, PRESETS, CHAIRMAN_KEY, independent_answer, run_council, missing_keys
from storage import get_storage

GSM8K_TEST_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/master/"
                  "grade_school_math/data/test.jsonl")
BUNDLED_SAMPLE = os.path.join(os.path.dirname(__file__), "data", "gsm8k_sample.jsonl")
DOWNLOAD_TARGET = os.path.join(os.path.dirname(__file__), "data", "gsm8k_test.jsonl")


# =============================================================================================
# Dataset loading + GSM8K answer extraction
# =============================================================================================
def load_dataset(path: Optional[str], n: int) -> Tuple[str, List[Dict[str, Any]]]:
    """Return (dataset_name, items). Each item: {question, gold(float), answer(raw)}.
    Resolution order: explicit --dataset path -> downloaded GSM8K test -> bundled sample."""
    source = path
    if source and os.path.exists(source):
        name = os.path.basename(source)
    else:
        if not os.path.exists(DOWNLOAD_TARGET):
            try:
                print("Downloading GSM8K test set …")
                os.makedirs(os.path.dirname(DOWNLOAD_TARGET), exist_ok=True)
                urllib.request.urlretrieve(GSM8K_TEST_URL, DOWNLOAD_TARGET)
            except Exception as e:
                print("  download failed (%s) — falling back to bundled sample." % e)
        source = DOWNLOAD_TARGET if os.path.exists(DOWNLOAD_TARGET) else BUNDLED_SAMPLE
        name = "gsm8k(test)" if source == DOWNLOAD_TARGET else "gsm8k(sample)"

    items: List[Dict[str, Any]] = []
    with open(source, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            q = obj.get("question") or obj.get("prompt") or ""
            raw = obj.get("answer", obj.get("gold", ""))
            gold = extract_gold(str(raw))
            if q and gold is not None:
                items.append({"question": q, "gold": gold, "answer": raw})
            if len(items) >= n:
                break
    return name, items


_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _to_float(s: str) -> Optional[float]:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def extract_gold(answer_field: str) -> Optional[float]:
    tail = answer_field.split("####")[-1] if "####" in answer_field else answer_field
    nums = _NUM_RE.findall(tail)
    return _to_float(nums[-1]) if nums else None


def extract_pred(text: str) -> Optional[float]:
    """Pull the predicted number: prefer a 'Final answer:' line, else the last number present."""
    if not text:
        return None
    m = re.search(r"final\s*answer\s*[:\-]?\s*(.+)", text, re.IGNORECASE)
    if m:
        nums = _NUM_RE.findall(m.group(1))
        if nums:
            return _to_float(nums[-1])
    nums = _NUM_RE.findall(text)
    return _to_float(nums[-1]) if nums else None


def is_correct(pred: Optional[float], gold: Optional[float]) -> bool:
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= 1e-4 * max(1.0, abs(gold))


# =============================================================================================
# Conditions
# =============================================================================================
def single_models() -> List[str]:
    """Unique union of diverse + homogeneous members + chairman (Groq-only by default)."""
    seen = OrderedDict()
    for k in PRESETS["diverse"] + PRESETS["homogeneous"] + [CHAIRMAN_KEY]:
        seen[k] = True
    return list(seen.keys())


def run_eval(n: int, dataset: Optional[str], search_experiment: bool,
             concurrency: int, out_dir: str, db_path: str) -> Dict[str, Any]:
    council.MAX_CONCURRENCY = concurrency
    name, items = load_dataset(dataset, n)
    print("Dataset: %s  (%d questions)\n" % (name, len(items)))

    singles = single_models()
    council_conditions = [("council:diverse", "diverse"), ("council:homogeneous", "homogeneous")]

    # warn (don't fail) about any condition needing absent keys
    all_keys = set(singles)
    for _, preset in council_conditions:
        all_keys.update(PRESETS[preset])
    miss = missing_keys(list(all_keys))
    if miss:
        print("WARNING — missing API keys for: %s" % miss)
        print("  Affected conditions will record failures. Set the key(s) or drop those models.\n")

    storage = get_storage(db_path)
    eval_run_id = storage.create_eval_run(
        name, len(items), notes="search_exp=%s" % (search_experiment,))

    rows: List[Dict[str, Any]] = []
    # accuracy accumulators: condition -> [correct, total]
    acc = defaultdict(lambda: [0, 0])
    # per-model Stage-2 parse outcomes from council runs: model_key -> [fails, total]
    parse_stats = defaultdict(lambda: [0, 0])

    def record(qi, q, condition, subject, pred, gold, latency, raw, parse_fail_rate=None):
        ok = is_correct(pred, gold)
        acc[condition][0] += 1 if ok else 0
        acc[condition][1] += 1
        row = {"question_id": qi, "question": q, "condition": condition, "subject": subject,
               "predicted": None if pred is None else _fmt(pred), "gold": _fmt(gold),
               "correct": ok, "latency": latency, "parse_fail_rate": parse_fail_rate, "raw": raw}
        rows.append(row)
        try:
            storage.save_eval_result(eval_run_id, row)
        except Exception as e:
            print("  (db save failed: %s)" % e)

    for qi, item in enumerate(items):
        q, gold = item["question"], item["gold"]
        print("[Q%d/%d] gold=%s  %s" % (qi + 1, len(items), _fmt(gold), q[:70].replace("\n", " ")))

        # ---- (a)/(c) single models, parallel across models ----
        def _one(mk):
            a = independent_answer(mk, q)
            return mk, a
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            for fut in as_completed([ex.submit(_one, mk) for mk in singles]):
                mk, a = fut.result()
                pred = extract_pred(a.answer)
                cond = "model:%s" % MODELS[mk]["label"]
                record(qi, q, cond, MODELS[mk]["label"], pred, gold, a.latency, a.answer)
                tag = "  (chairman)" if mk == CHAIRMAN_KEY else ""
                print("    %-18s pred=%-8s %s%s" % (MODELS[mk]["label"], _fmt(pred),
                                                    "✓" if is_correct(pred, gold) else "·", tag))

        # ---- (b)/(d)/(e) council conditions ----
        conds = list(council_conditions)
        if search_experiment:
            conds.append(("council:diverse+search", "diverse"))
        for cond_name, preset in conds:
            use_search = cond_name.endswith("+search")
            try:
                res = run_council(q, PRESETS[preset], CHAIRMAN_KEY, use_search=use_search, preset=preset)
            except Exception as e:
                print("    %-22s ERROR %s" % (cond_name, e))
                record(qi, q, cond_name, preset, None, gold, 0.0, "ERROR: %s" % e)
                continue
            pred = extract_pred(res.final_answer)
            pfr = res.parse_failure_rate()
            record(qi, q, cond_name, preset, pred, gold,
                   res.chairman_latency, res.final_answer, parse_fail_rate=pfr)
            for rv in res.stage2:  # collect per-model parse outcomes
                parse_stats[rv.model_key][1] += 1
                if not rv.parse_ok:
                    parse_stats[rv.model_key][0] += 1
            print("    %-22s pred=%-8s %s  (stage2 parse-fail %.0f%%)" % (
                cond_name, _fmt(pred), "✓" if is_correct(pred, gold) else "·", pfr * 100))
        print()

    summary = _summarize(acc, parse_stats)
    _print_summary(summary, len(items))

    os.makedirs(out_dir, exist_ok=True)
    payload = {"dataset": name, "n": len(items), "eval_run_id": eval_run_id,
               "accuracy": summary["accuracy"], "parse_failure": summary["parse_failure"],
               "rows": rows}
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    chart_accuracy(summary["accuracy"], len(items), os.path.join(out_dir, "accuracy_by_condition.png"))
    chart_parse_failure(summary["parse_failure"], os.path.join(out_dir, "parse_failure_by_model.png"))
    print("Saved: %s/{results.json, accuracy_by_condition.png, parse_failure_by_model.png}" % out_dir)
    return payload


def _fmt(x: Optional[float]) -> str:
    if x is None:
        return "None"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return ("%.4f" % x).rstrip("0").rstrip(".")


def _summarize(acc, parse_stats) -> Dict[str, Any]:
    accuracy = OrderedDict()
    for cond, (c, t) in acc.items():
        accuracy[cond] = {"correct": c, "total": t, "accuracy": (c / t) if t else 0.0}
    # stable, readable order: single models first, then councils
    accuracy = OrderedDict(sorted(accuracy.items(),
                                  key=lambda kv: (not kv[0].startswith("model:"), kv[0])))
    parse_failure = OrderedDict()
    for mk, (fails, total) in parse_stats.items():
        parse_failure[MODELS.get(mk, {}).get("label", mk)] = {
            "fails": fails, "total": total, "rate": (fails / total) if total else 0.0}
    return {"accuracy": accuracy, "parse_failure": parse_failure}


def _print_summary(summary, n):
    print("=" * 64)
    print("ACCURACY BY CONDITION  (n=%d)" % n)
    print("=" * 64)
    acc = summary["accuracy"]
    for cond, d in acc.items():
        print("  %-26s %5.1f%%   (%d/%d)" % (cond, d["accuracy"] * 100, d["correct"], d["total"]))

    print("\nKEY COMPARISONS")
    chair_label = "model:%s" % MODELS[CHAIRMAN_KEY]["label"]
    best_single = max((c for c in acc if c.startswith("model:")),
                      key=lambda c: acc[c]["accuracy"], default=None)
    def a(c): return acc[c]["accuracy"] * 100 if c in acc else float("nan")
    if "council:diverse" in acc and best_single:
        print("  diverse council vs best single (%s): %.1f%% vs %.1f%%"
              % (best_single.replace("model:", ""), a("council:diverse"), a(best_single)))
    if "council:diverse" in acc and chair_label in acc:
        print("  diverse council vs chairman-alone:        %.1f%% vs %.1f%%"
              % (a("council:diverse"), a(chair_label)))
    if "council:diverse" in acc and "council:homogeneous" in acc:
        print("  >> DIVERSITY EXPERIMENT  diverse vs homogeneous: %.1f%% vs %.1f%%"
              % (a("council:diverse"), a("council:homogeneous")))
    if "council:diverse+search" in acc:
        print("  diverse vs diverse+search:                %.1f%% vs %.1f%%"
              % (a("council:diverse"), a("council:diverse+search")))

    if summary["parse_failure"]:
        print("\nSTAGE-2 PARSE-FAILURE RATE BY MODEL")
        for lbl, d in sorted(summary["parse_failure"].items(), key=lambda kv: -kv[1]["rate"]):
            print("  %-20s %5.1f%%   (%d/%d)" % (lbl, d["rate"] * 100, d["fails"], d["total"]))
    print("=" * 64 + "\n")


# =============================================================================================
# Charts
# =============================================================================================
def chart_accuracy(accuracy: Dict[str, Any], n: int, path: str):
    conds = list(accuracy.keys())
    vals = [accuracy[c]["accuracy"] * 100 for c in conds]
    colors = ["#4C78A8" if c.startswith("model:") else
              ("#E45756" if "homogeneous" in c else "#54A24B") for c in conds]
    plt.figure(figsize=(max(8, len(conds) * 0.9), 5))
    bars = plt.bar(range(len(conds)), vals, color=colors)
    plt.xticks(range(len(conds)), conds, rotation=40, ha="right", fontsize=8)
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy by condition (n=%d)\nblue=single model, green=diverse council, red=homogeneous council" % n)
    plt.ylim(0, 100)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 1, "%.0f" % v, ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def chart_parse_failure(parse_failure: Dict[str, Any], path: str):
    if not parse_failure:
        return
    labels = list(parse_failure.keys())
    vals = [parse_failure[l]["rate"] * 100 for l in labels]
    plt.figure(figsize=(max(6, len(labels) * 0.9), 5))
    bars = plt.bar(range(len(labels)), vals, color="#B279A2")
    plt.xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8)
    plt.ylabel("Stage-2 parse-failure rate (%)")
    plt.title("Stage-2 ranking parse-failure rate by model\n(higher = more often failed to produce a valid ranking)")
    plt.ylim(0, max(100, max(vals) + 5) if vals else 100)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 1, "%.0f" % v, ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


# =============================================================================================
# CLI
# =============================================================================================
def main():
    ap = argparse.ArgumentParser(description="LLM Council eval harness")
    ap.add_argument("--n", type=int, default=20, help="number of questions (default 20)")
    ap.add_argument("--dataset", default=None, help="JSONL with question/answer fields (default: GSM8K)")
    ap.add_argument("--search-experiment", action="store_true", help="also run diverse council + web search")
    ap.add_argument("--concurrency", type=int, default=council.MAX_CONCURRENCY, help="max concurrent API calls")
    ap.add_argument("--out", default=None, help="output dir (default eval_results/<timestamp>)")
    ap.add_argument("--db", default=os.environ.get("COUNCIL_DB", "council.db"), help="SQLite path")
    args = ap.parse_args()

    out = args.out or os.path.join("eval_results",
                                   datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_eval(args.n, args.dataset, args.search_experiment,
             args.concurrency, out, args.db)


if __name__ == "__main__":
    main()
