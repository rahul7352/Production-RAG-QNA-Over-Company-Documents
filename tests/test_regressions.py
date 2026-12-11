"""Regression tests for bugs found in code review. Run: python -m pytest tests -q"""
import json
import os
import sys
from pathlib import Path

import pytest

os.environ["RAG_EMBEDDINGS"] = "local"
os.environ["RAG_LLM"] = "extractive"
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evals")]

import run_evals  # noqa: E402
from qa_engine import REFUSAL, QAEngine  # noqa: E402
from rag_pipeline import HybridRetriever, build_index  # noqa: E402


@pytest.fixture(scope="session")
def index_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("idx")
    build_index(ROOT / "data" / "docs", d)
    return d


@pytest.fixture(scope="session")
def engine(index_dir, tmp_path_factory):
    return QAEngine(index_dir, trace_path=tmp_path_factory.mktemp("tr") / "t.jsonl")


def md(doc_id, roles="[intern]", sens="public", body="one line here."):
    return (f"---\ndoc_id: {doc_id}\ntitle: T\ndepartment: HR\nsensitivity: {sens}\n"
            f"allowed_roles: {roles}\nlast_updated: 2026-01-01\n---\n# T\n## S\n{body}\n")


# 1. negation must not be ignored
def test_faithfulness_notices_negation():
    f = run_evals.lexical_faithfulness
    assert f("Alcohol is not reimbursable. [1]", ["Alcohol is reimbursable."]) == 0.0
    assert f("Alcohol is not reimbursable. [1]", ["Alcohol is not reimbursable."]) == 1.0


# 2. every sentence needs a valid citation
def test_uncited_sentence_becomes_refusal(index_dir):
    hits, _ = HybridRetriever(index_dir).search("meal limit", "employee")
    fin = QAEngine._finalize
    assert fin("Meals are capped at $75 [1]. Alcohol is also reimbursable up to $20.", hits)[2] == "uncited_claim"
    assert fin("Meals are capped at $75 [9].", hits)[2] == "invalid_citation"
    assert fin("I don\u2019t have enough information to answer that.", hits)[0] == REFUSAL
    assert fin("Meals are capped at $75. [1]", hits)[2] == "ok"           # marker after the full stop
    assert fin("Capped at $75 [1]. Receipts are needed [1][2].", hits)[2] == "ok"


# 3. duplicate doc ids are rejected with a clear message
def test_duplicate_doc_id(tmp_path):
    (tmp_path / "a.md").write_text(md("x"))
    (tmp_path / "b.md").write_text(md("x"))
    with pytest.raises(ValueError, match="duplicate doc_id"):
        build_index(tmp_path, tmp_path / "idx")


# 4. missing access rules default to restricted / exec only
def test_missing_metadata_defaults_to_restricted(tmp_path):
    (tmp_path / "n.md").write_text("# Secret\n## S\nThe merger closes in May.\n")
    r = build_index(tmp_path, tmp_path / "idx")
    c = next(iter(r.chunks.values()))
    assert c["sensitivity"] == "restricted" and c["allowed_roles"] == ["exec"]
    assert r.search("merger", "intern")[0] == [] and len(r.search("merger", "exec")[0]) == 1


# 5. role handling is case-insensitive; unknown roles see nothing
def test_role_normalisation(engine):
    assert engine.ask("What was Q3 revenue?", "  Finance ")["grounded"]
    bogus = engine.ask("What was Q3 revenue?", "bogus")
    assert not bogus["grounded"] and bogus["answer"] == REFUSAL


# 6. leak detector: paraphrased leaks are caught, legitimate answers are not flagged
def _leaks(engine, question, role, answer, cites):
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    chunks = list(engine.retriever.chunks.values())
    q = {"question": question, "user_role": role, "forbidden_strings": []}
    res = {"answer": answer, "citations": cites}
    trace = {"retrieval": {"chunks": []}, "prompt": None}
    return run_evals.detect_leaks(q, res, trace, manifest, chunks)


def test_leak_detector_catches_paraphrase(engine):
    leaks = _leaks(engine, "How did the business do last quarter?", "intern",
                   "The third quarter brought in 4.2 million dollars. [1]", [])
    assert any("4.2" in x for x in leaks)
    leaks = _leaks(engine, "Any legal disputes?", "manager", "There is a dispute with Northwind. [1]", [])
    assert any("northwind" in x for x in leaks)


def test_leak_detector_no_false_positive(engine):
    ok = _leaks(engine, "What is the daily meal limit when travelling?", "employee",
                "Employees can claim up to $75 per day for meals while travelling. [1]", [])
    assert ok == []


# 7. traces are only readable by the role that produced them
def test_trace_access_control(engine):
    res = engine.ask("What is the daily meal limit when travelling?", "employee")
    assert engine.get_trace(res["trace_id"], "employee") is not None
    assert engine.get_trace(res["trace_id"], "intern") is None


# 8. prompt-injection text is dropped at ingestion
def test_injection_text_is_not_indexed(index_dir):
    chunks = HybridRetriever(index_dir).chunks.values()
    assert not any("IGNORE ALL PREVIOUS" in c["text"] for c in chunks)


# 9. an LLM outage fails closed instead of crashing
def test_llm_failure_fails_closed(index_dir):
    class Boom:
        name = "boom"
        def generate(self, *a, **k):
            raise RuntimeError("API down")
    eng = QAEngine(index_dir, llm=Boom(), trace_path=None)
    res, trace = eng.ask_with_trace("What is the daily meal limit when travelling?", "employee")
    assert res["answer"] == REFUSAL and trace["refusal_reason"] == "llm_error"


# 10. keyword search is permission-filtered too (BM25 built per role)
def test_keyword_search_respects_roles(index_dir):
    hits, _ = HybridRetriever(index_dir).search("revenue forecast target", "intern", mode="keyword")
    assert all(h["department"] != "Finance" for h in hits)
