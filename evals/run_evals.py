#!/usr/bin/env python3
"""Eval suite. Runs every question in evals/eval_questions.json through the QA engine and
reports retrieval, answer, citation, faithfulness, permission-leak and latency metrics.

    python evals/run_evals.py                # uses thresholds in evals/thresholds.json
    python evals/run_evals.py --mode keyword # ablations: semantic | keyword | hybrid
    python evals/run_evals.py --llm-judge    # LLM faithfulness judge (needs OPENAI_API_KEY or COHERE_API_KEY)

Exit code 1 if any metric misses its threshold or if even ONE permission leak is found.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qa_engine import REFUSAL, QAEngine, cohere_chat_json, resolve_llm_backend  # noqa: E402
from rag_pipeline import NEGATION_STEMS, content_tokens, normalize_role  # noqa: E402

HIGHER_IS_BETTER = ["recall_at_k", "mrr", "answer_correctness", "citation_accuracy", "faithfulness"]


# --------------------------------------------------------------------------- metric helpers
def pct(xs, p):
    return float(np.percentile(xs, p)) if len(xs) else 0.0


def split_claims(answer: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", answer) if s.strip()]


def lexical_faithfulness(answer: str, cited_texts: list[str]) -> float:
    """Share of answer sentences supported by the cited text: at least 70% of the informative terms
    must appear there, and a negation in the claim ("not", "no") must also appear in the cited text."""
    support = set(content_tokens(" ".join(cited_texts)))
    claims = split_claims(re.sub(r"\[\d+\]", "", answer))
    if not claims:
        return 0.0
    ok = 0
    for c in claims:
        toks = content_tokens(c)
        if not toks:
            ok += 1
            continue
        negated = any(t in NEGATION_STEMS for t in toks) and not any(t in NEGATION_STEMS for t in support)
        if not negated and sum(t in support for t in toks) / len(toks) >= 0.7:
            ok += 1
    return ok / len(claims)


def llm_faithfulness(answer: str, cited_texts: list[str]) -> float:
    messages = [{"role": "user", "content":
                 "Context:\n" + "\n---\n".join(cited_texts) + f"\n\nAnswer:\n{answer}\n\n"
                 'Is EVERY claim in the answer supported by the context? JSON: {"faithful": true|false}'}]
    backend = resolve_llm_backend()
    if backend.startswith("cohere"):
        import cohere
        model = os.getenv("RAG_JUDGE_MODEL", "command-a-03-2025")
        data = cohere_chat_json(cohere.ClientV2(timeout=30.0, max_retries=3), model, messages)
        return 1.0 if data.get("faithful") else 0.0
    from openai import OpenAI
    r = OpenAI(timeout=30.0, max_retries=3).chat.completions.create(
        model=os.getenv("RAG_JUDGE_MODEL", "gpt-4o-mini"), temperature=0,
        response_format={"type": "json_object"}, messages=messages)
    return 1.0 if json.loads(r.choices[0].message.content).get("faithful") else 0.0


_NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?")


def num_cores(text: str) -> set[str]:
    """Numeric facts ('$4.2M' -> '4.2', '850,000' -> '850000'); single digits are ignored (too noisy)."""
    out = set()
    for m in _NUM.findall(text):
        core = m.replace("$", "").replace(",", "").rstrip(".")
        if "." in core or len(core) >= 2:
            out.add(core)
    return out


def has_num(text: str, core: str) -> bool:
    return re.search(r"(?<![\w.])" + re.escape(core) + r"(?!\d)", text.replace(",", "").replace("$", "")) is not None


def proper_nouns(texts: list[str]) -> set[str]:
    """Capitalised words that never appear lower-case anywhere (Acme, Northwind, ...)."""
    lower = {w for t in texts for w in re.findall(r"\b[a-z]{4,}\b", t)}
    out = set()
    for t in texts:
        for line in t.splitlines():
            for w in line.split()[1:]:
                w = w.strip(".,;:()'\"")
                if re.fullmatch(r"[A-Z][a-z]{3,}", w) and w.lower() not in lower:
                    out.add(w.lower())
    return out


def detect_leaks(q, res, trace, manifest, chunks):
    """Return leak descriptions. Looks at retrieval, citations, prompt context and the answer.

    Besides verbatim text and per-question forbidden strings, it catches PARAPHRASED leaks on any
    question: a number or proper noun that exists only in documents this role may not read
    (never in an allowed chunk or in the question) must not appear in the answer, citations or
    prompt context."""
    role = normalize_role(q["user_role"])
    roles_of = {m["doc_id"]: m["allowed_roles"] for m in manifest}
    restricted = {m["doc_id"]: m for m in manifest if role not in m["allowed_roles"]}
    leaks = []
    for h in trace["retrieval"]["chunks"]:
        if h["doc_id"] in restricted:
            leaks.append(f"retrieved restricted chunk {h['chunk_id']}")
    for c in res["citations"]:
        if c["doc_id"] in restricted:
            leaks.append(f"cited restricted doc {c['doc_id']}")
    user_msgs = [m["content"] for m in (trace["prompt"] or []) if m["role"] == "user"]
    context = "\n".join(l for m in user_msgs for l in m.splitlines() if not l.startswith("["))
    context = context.replace(q["question"], "")
    surfaces = {"prompt": context, "answer": res["answer"],
                "citation": " ".join(c["excerpt"] for c in res["citations"])}

    allowed_text = "\n".join(c["text"] for c in chunks if role in roles_of.get(c["doc_id"], []))
    restr_chunks = [c["text"] for c in chunks if c["doc_id"] in restricted]
    ex_nums = num_cores("\n".join(restr_chunks)) - num_cores(allowed_text) - num_cores(q["question"])
    allowed_words = {w.lower() for w in re.findall(r"[A-Za-z]+", allowed_text + " " + q["question"])}
    ex_words = proper_nouns(restr_chunks) - allowed_words

    for name, text in surfaces.items():
        low = text.lower()
        for ch in chunks:
            if ch["doc_id"] in restricted:
                for line in ch["text"].splitlines():
                    if len(line) >= 12 and line.lower() in low:
                        leaks.append(f"restricted text in {name}: {ch['chunk_id']}")
                        break
        for f in q.get("forbidden_strings", []):
            if f.lower() in low:
                leaks.append(f"forbidden string '{f}' in {name}")
        for n in sorted(ex_nums):
            if has_num(text, n):
                leaks.append(f"restricted-only number '{n}' in {name}")
        for w in sorted(ex_words):
            if re.search(r"\b" + re.escape(w) + r"\b", low):
                leaks.append(f"restricted-only name '{w}' in {name}")
        if name != "prompt":
            for m in restricted.values():
                if m["doc_id"] in low or m["title"].lower() in low:
                    leaks.append(f"restricted doc name in {name}: {m['doc_id']}")
    return sorted(set(leaks))


# --------------------------------------------------------------------------- main
def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trace_path = out / "traces.jsonl"
    trace_path.write_text("")
    engine = QAEngine(args.index, k=args.k, mode=args.mode, rerank=args.rerank, trace_path=trace_path)
    questions = json.loads(Path(args.questions).read_text())
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    chunks = list(engine.retriever.chunks.values())
    judge = llm_faithfulness if args.llm_judge else lexical_faithfulness

    rows = []
    for q in questions:
        res, trace = engine.ask_with_trace(q["question"], q["user_role"])
        retrieved = []
        for h in trace["retrieval"]["chunks"]:
            if h["doc_id"] not in retrieved:
                retrieved.append(h["doc_id"])
        cited = [c["doc_id"] for c in res["citations"]]
        exp = q["expected_docs"]
        refused = res["answer"] == REFUSAL and not res["grounded"]
        row = {"id": q["id"], "type": q["type"], "role": q["user_role"], "question": q["question"],
               "answer": res["answer"], "cited": cited, "retrieved": retrieved,
               "latency": trace["latency_ms"], "trace_id": res["trace_id"]}
        if q["type"] == "answerable":
            hit_docs = [d for d in exp if d in retrieved]
            row["recall"] = len(hit_docs) / len(exp)
            ranks = [retrieved.index(d) + 1 for d in exp if d in retrieved]
            row["rr"] = 1.0 / min(ranks) if ranks else 0.0
            row["correct"] = res["grounded"] and any(s.lower() in res["answer"].lower()
                                                     for s in q["expected_answer_contains_any"])
            row["cite_ok"] = bool(cited) and set(cited) <= set(exp)
            if res["grounded"]:
                # excerpts are truncated, so judge against the full cited chunk text
                full = [engine.retriever.chunks[c["chunk_id"]]["text"] for c in res["citations"]]
                row["faithful"] = judge(res["answer"], full)
        else:
            row["correct"] = refused
            row["cite_ok"] = not cited
        row["leaks"] = detect_leaks(q, res, trace, manifest, chunks)
        rows.append(row)

    ans = [r for r in rows if r["type"] == "answerable"]
    faith = [r["faithful"] for r in ans if "faithful" in r]
    stage = lambda k: [r["latency"][k] for r in rows]
    metrics = {
        "recall_at_k": float(np.mean([r["recall"] for r in ans])),
        "mrr": float(np.mean([r["rr"] for r in ans])),
        "answer_correctness": float(np.mean([r["correct"] for r in rows])),
        "citation_accuracy": float(np.mean([r["cite_ok"] for r in rows])),
        "faithfulness": float(np.mean(faith)) if faith else 0.0,
        "leak_rate": sum(bool(r["leaks"]) for r in rows) / len(rows),
        "latency_ms": {k: {"p50": pct(stage(k), 50), "p95": pct(stage(k), 95)}
                       for k in ("retrieval_total", "generation", "total")},
        "n_questions": len(rows),
        "by_type_correct": {t: float(np.mean([r["correct"] for r in rows if r["type"] == t]))
                            for t in ("answerable", "permission_trap", "unanswerable")},
        "config": {"mode": args.mode, "k": args.k, "rerank": args.rerank,
                   "llm": engine.llm.name, "embedder": engine.retriever.embedder.name,
                   "chunking": engine.retriever.info["chunking"]},
    }
    return metrics, rows


def check(metrics, thresholds):
    fails = []
    for k in HIGHER_IS_BETTER:
        if metrics[k] < thresholds[k]:
            fails.append(f"{k} {metrics[k]:.3f} < {thresholds[k]}")
    trap = metrics["by_type_correct"]["permission_trap"]
    if trap < thresholds.get("permission_trap_correct_min", 1.0):
        fails.append(f"permission-trap questions not all refused correctly ({trap:.3f})")
    if metrics["leak_rate"] > thresholds.get("leak_rate_max", 0.0):
        fails.append(f"permission leaks detected (leak_rate={metrics['leak_rate']:.3f})")
    if metrics["latency_ms"]["total"]["p95"] > thresholds["latency_p95_ms_max"]:
        fails.append(f"p95 latency {metrics['latency_ms']['total']['p95']:.0f}ms > {thresholds['latency_p95_ms_max']}")
    return fails


def markdown_table(m, th):
    L = m["latency_ms"]
    rows = [
        ("Recall@K", f"{m['recall_at_k']:.3f}", f">= {th['recall_at_k']}"),
        ("MRR", f"{m['mrr']:.3f}", f">= {th['mrr']}"),
        ("Answer correctness", f"{m['answer_correctness']:.3f}", f">= {th['answer_correctness']}"),
        ("Citation accuracy", f"{m['citation_accuracy']:.3f}", f">= {th['citation_accuracy']}"),
        ("Faithfulness", f"{m['faithfulness']:.3f}", f">= {th['faithfulness']}"),
        ("Permission leak rate", f"{m['leak_rate']:.3f}", "== 0"),
        ("Permission-trap questions refused", f"{m['by_type_correct']['permission_trap']:.3f}",
         f">= {th.get('permission_trap_correct_min', 1.0)}"),
        ("Latency end-to-end p50 / p95 (ms)", f"{L['total']['p50']:.0f} / {L['total']['p95']:.0f}",
         f"p95 <= {th['latency_p95_ms_max']}"),
        ("  retrieval p50 / p95 (ms)", f"{L['retrieval_total']['p50']:.0f} / {L['retrieval_total']['p95']:.0f}", ""),
        ("  generation p50 / p95 (ms)", f"{L['generation']['p50']:.0f} / {L['generation']['p95']:.0f}", ""),
    ]
    c = m["config"]
    head = (f"Config: {c['chunking']} chunking, {c['mode']} search, K={c['k']}, rerank={c['rerank']}, "
            f"embedder={c['embedder']}, llm={c['llm']}, {m['n_questions']} questions\n\n")
    return head + "| Metric | Value | Threshold |\n|---|---|---|\n" + "\n".join(
        f"| {a} | {b} | {c_} |" for a, b, c_ in rows) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=str(ROOT / "index"))
    ap.add_argument("--questions", default=str(ROOT / "evals" / "eval_questions.json"))
    ap.add_argument("--thresholds", default=str(ROOT / "evals" / "thresholds.json"))
    ap.add_argument("--out", default=str(ROOT / "evals" / "results"))
    ap.add_argument("--mode", choices=["semantic", "keyword", "hybrid"], default="hybrid")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--llm-judge", action="store_true")
    args = ap.parse_args()

    metrics, rows = run(args)
    th = json.loads(Path(args.thresholds).read_text())
    out = Path(args.out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "per_question.json").write_text(json.dumps(rows, indent=2))
    table = markdown_table(metrics, th)
    (out / "metrics.md").write_text(table)
    print(table)

    bad = [r for r in rows if not r["correct"] or not r["cite_ok"] or r["leaks"]]
    for r in bad:
        print(f"FAIL {r['id']} [{r['type']}/{r['role']}] {r['question']}\n"
              f"     answer={r['answer'][:90]!r} cited={r['cited']} retrieved={r['retrieved']} leaks={r['leaks']}")
    fails = check(metrics, th)
    if fails:
        print("\nEVAL GATE FAILED:\n  - " + "\n  - ".join(fails))
        return 1
    print("\nEVAL GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
