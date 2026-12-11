"""Unit tests for Cohere integration (mocked SDK, no network calls required)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "evals")):
    if p not in sys.path:
        sys.path.insert(0, p)

import qa_engine  # noqa: E402
import rag_pipeline  # noqa: E402
import run_evals  # noqa: E402


class _FakeCohereClient:
    calls = []

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs

    def embed(self, *, model, texts, input_type, embedding_types):
        _FakeCohereClient.calls.append(("embed", model, list(texts), input_type, list(embedding_types)))
        vecs = [[float(i + 1), 0.0, 0.0, 0.0] for i in range(len(texts))]
        return SimpleNamespace(embeddings=SimpleNamespace(float_=vecs))

    def chat(self, *, model, messages, temperature, response_format):
        _FakeCohereClient.calls.append(("chat", model, messages, temperature, response_format))
        last = messages[-1]["content"]
        payload = '{"faithful": true}' if "Is EVERY claim" in last else '{"answer": "Meals are $75 [1]."}'
        return SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(text=payload)]))

    def rerank(self, *, model, query, documents, top_n):
        _FakeCohereClient.calls.append(("rerank", model, query, list(documents), top_n))
        return SimpleNamespace(results=[SimpleNamespace(index=i) for i in reversed(range(len(documents)))])


def _install_fake_cohere(monkeypatch):
    _FakeCohereClient.calls.clear()
    fake_mod = SimpleNamespace(ClientV2=_FakeCohereClient)
    monkeypatch.setitem(sys.modules, "cohere", fake_mod)


def test_cohere_embedder_selection_and_input_types(monkeypatch):
    _install_fake_cohere(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RAG_EMBEDDINGS", raising=False)
    monkeypatch.setenv("COHERE_API_KEY", "test-key")

    emb = rag_pipeline.get_embedder()
    assert emb.name == "cohere:embed-english-v3.0"

    doc_vecs = emb.embed(["doc one", "doc two"])
    q_vec = emb.embed(["query"], input_type="search_query")
    assert doc_vecs.shape == (2, 4)
    assert np.allclose(np.linalg.norm(doc_vecs, axis=1), 1.0)
    assert q_vec.shape == (1, 4)
    assert _FakeCohereClient.calls[0][3] == "search_document"
    assert _FakeCohereClient.calls[1][3] == "search_query"


def test_cohere_embedder_model_override_via_manifest_name(monkeypatch):
    _install_fake_cohere(monkeypatch)
    emb = rag_pipeline.get_embedder("cohere:embed-v4.0")
    assert emb.name == "cohere:embed-v4.0"


def test_cohere_llm_selection_and_generate(monkeypatch):
    _install_fake_cohere(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RAG_LLM", raising=False)
    monkeypatch.setenv("CO_API_KEY", "test-key")

    llm = qa_engine.get_llm()
    assert llm.name == "cohere:command-a-03-2025"
    ans = llm.generate([{"role": "user", "content": "hi"}], "hi", [], (0, {}))
    assert ans == "Meals are $75 [1]."


def test_cohere_eval_judge(monkeypatch):
    _install_fake_cohere(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RAG_LLM", raising=False)
    monkeypatch.setenv("COHERE_API_KEY", "test-key")

    assert run_evals.llm_faithfulness("Meals are $75 [1].", ["Up to $75 per day for meals."]) == 1.0
    assert _FakeCohereClient.calls[-1][0] == "chat"


def test_cohere_rerank_and_fallback(monkeypatch):
    _install_fake_cohere(monkeypatch)
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    monkeypatch.setenv("RAG_RERANK", "cohere")

    retriever = object.__new__(rag_pipeline.HybridRetriever)
    retriever.embedder = rag_pipeline.LocalHashEmbedder()
    retriever.chunks = {
        "a:0": {"heading_path": "H1", "text": "first"},
        "b:0": {"heading_path": "H2", "text": "second"},
    }
    rrf = {"a:0": 0.5, "b:0": 0.4}
    assert retriever._rerank("query", ["a:0", "b:0"], rrf) == ["b:0", "a:0"]

    class BrokenCohere:
        def __init__(self, **kwargs):
            pass
        def rerank(self, **kwargs):
            raise RuntimeError("rerank outage")

    monkeypatch.setitem(sys.modules, "cohere", SimpleNamespace(ClientV2=BrokenCohere))
    assert retriever._rerank("first", ["a:0", "b:0"], rrf) == ["a:0", "b:0"]
