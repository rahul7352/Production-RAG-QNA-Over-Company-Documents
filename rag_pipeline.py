#!/usr/bin/env python3
"""rag_pipeline.py - Part A: ingestion and permission-aware hybrid retrieval.

    python rag_pipeline.py ingest --docs data/docs --index index
    python rag_pipeline.py search "meal limit" --role employee --index index

Pipeline
  1. load PDF / DOCX / MD / TXT into structured blocks (headings, paragraphs, tables)
  2. chunk by structure (one chunk per section, tables kept whole, heading path attached)
  3. embed (OpenAI or Cohere if OPENAI_API_KEY / COHERE_API_KEY is set, else local hashing)
  4. store chunks + embeddings + access metadata in ChromaDB
  5. build BM25 per role over *only the chunks that role may read*
  6. hybrid search = semantic + BM25 fused with reciprocal rank fusion (RRF), top K

Access control is applied INSIDE both retrievers (Chroma `where` filter, BM25 built over
the allowed subset), so restricted text never reaches the model. A document with missing
or invalid access rules defaults to sensitivity=restricted, allowed_roles=[exec].
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import time
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("rag")

ROLES = ["intern", "employee", "manager", "finance", "hr", "engineering", "legal", "exec"]
SENSITIVITY = ["public", "internal", "confidential", "restricted"]
COLLECTION = "company_docs"
RRF_K = 60
DOC_SUFFIXES = {".md", ".txt", ".docx", ".pdf"}

# --------------------------------------------------------------------------- text utils
_WORD = re.compile(r"[a-z0-9]+")
try:
    import snowballstemmer
    _SNOWBALL = snowballstemmer.stemmer("english")
except ImportError:  # falls back to a crude suffix stripper
    _SNOWBALL = None
_SUFFIXES = ("ations", "ation", "ings", "ing", "ers", "er", "ed", "es", "ly", "s")

# Function words only. Negations (not, no, never, nor) are deliberately NOT stopwords, and neither
# are domain words such as "employee" or "minimum": dropping them changes what a sentence means.
STOPWORDS = set("""a an the of to in on at by for and or but is are was were be been am do does did
i me my we our you your it its this that these those with from as about there their they them can
could should would will shall may might what which who whom when where why how any all some per
than then so if also just only very more most such into over under up down out off""".split())
NEGATIONS = {"not", "no", "never", "nor", "without"}


def normalize_text(text: str) -> str:
    t = text.lower().replace("\u2019", "'")
    t = re.sub(r"\bcannot\b", "can not", t)
    return re.sub(r"n't\b", " not", t)


def stem(tok: str) -> str:
    if _SNOWBALL is not None:
        return _SNOWBALL.stemWord(tok)
    for s_ in _SUFFIXES:
        if tok.endswith(s_) and len(tok) - len(s_) >= 3:
            tok = tok[: -len(s_)]
            break
    return tok[:-1] if tok.endswith("e") and len(tok) > 4 else tok


NEGATION_STEMS = {stem(w) for w in NEGATIONS}


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _WORD.findall(normalize_text(text))]


def content_tokens(text: str) -> list[str]:
    return [stem(t) for t in _WORD.findall(normalize_text(text)) if t not in STOPWORDS]


def normalize_role(role) -> str:
    """Roles are case-insensitive; anything unknown after this sees nothing (fail closed)."""
    return str(role or "").strip().lower()


# --------------------------------------------------------------------------- loading
Block = tuple  # (kind, payload): kind in h1..h4 | p | table ; table payload = list[list[str]]


def _parse_frontmatter(text: str):
    m = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.S)
    if not m:
        return {}, text
    meta: dict = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        meta[k] = [x.strip() for x in v[1:-1].split(",") if x.strip()] if v.startswith("[") else v
    return meta, m.group(2)


def _blocks_from_markdown(body: str) -> list[Block]:
    blocks: list[Block] = []
    table: list[list[str]] = []
    for line in body.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                table.append(cells)
            continue
        if table:
            blocks.append(("table", table))
            table = []
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            blocks.append((f"h{len(m.group(1))}", m.group(2).strip()))
        elif line.strip():
            blocks.append(("p", line.strip()))
    if table:
        blocks.append(("table", table))
    return blocks


def _load_docx(path: Path) -> list[Block]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(path))
    blocks: list[Block] = []
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, d)
            txt, style = p.text.strip(), (p.style.name or "")
            if not txt:
                continue
            m = re.match(r"Heading (\d)", style)
            if m:
                blocks.append((f"h{m.group(1)}", txt))
            elif style == "Title":
                blocks.append(("h1", txt))
            else:
                blocks.append(("p", txt))
        elif tag == "tbl":
            t = Table(child, d)
            blocks.append(("table", [[c.text.strip() for c in r.cells] for r in t.rows]))
    return blocks


def _load_pdf(path: Path) -> list[Block]:
    """PDFs have no heading markup, so headings are recovered from font size."""
    import pymupdf

    items = []  # (page, y, kind, payload)
    with pymupdf.open(str(path)) as pdf:
        for pno, page in enumerate(pdf):
            boxes = []
            try:
                for t in page.find_tables().tables:
                    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in t.extract()]
                    items.append((pno, t.bbox[1], "table", rows))
                    boxes.append(pymupdf.Rect(t.bbox))
            except Exception as exc:  # table detection is best effort
                log.debug("find_tables failed on %s: %s", path, exc)
            for b in page.get_text("dict")["blocks"]:
                if b.get("type") != 0:
                    continue
                for line in b["lines"]:
                    r = pymupdf.Rect(line["bbox"])
                    centre = pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
                    if any(bx.contains(centre) for bx in boxes):
                        continue
                    txt = "".join(s["text"] for s in line["spans"]).strip()
                    if txt:
                        items.append((pno, r.y0, "line", (txt, round(max(s["size"] for s in line["spans"]), 1))))
    items.sort(key=lambda x: (x[0], x[1]))
    weight = Counter()
    for _, _, k, p in items:
        if k == "line":
            weight[p[1]] += len(p[0])
    body_size = weight.most_common(1)[0][0] if weight else 10
    heading_sizes = sorted({s for s in weight if s > body_size * 1.2}, reverse=True)
    blocks: list[Block] = []
    last_y, last_pno = None, None
    for pno, y, kind, payload in items:
        if kind == "table":
            blocks.append(("table", payload))
            last_y = None
            continue
        txt, size = payload
        if size in heading_sizes:
            blocks.append((f"h{heading_sizes.index(size) + 1}", txt))
            last_y = None
        elif (blocks and blocks[-1][0] == "p" and last_y is not None and pno == last_pno
              and y - last_y < body_size * 1.5):
            blocks[-1] = ("p", blocks[-1][1] + " " + txt)
            last_y = y
        else:
            blocks.append(("p", txt))
            last_y, last_pno = y, pno
    return blocks


def load_document(path: Path) -> tuple[dict, list[Block]]:
    """Return (raw_meta, blocks). Metadata: sidecar <name>.meta.json, else YAML frontmatter."""
    path = Path(path)
    sidecar = path.with_suffix(".meta.json")
    raw = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    if path.suffix in (".md", ".txt"):
        fm, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
        raw = raw or fm
        blocks = _blocks_from_markdown(body)
    elif path.suffix == ".docx":
        blocks = _load_docx(path)
    elif path.suffix == ".pdf":
        blocks = _load_pdf(path)
    else:
        raise ValueError(f"unsupported file type: {path}")
    return raw, blocks


# Heuristic screen for instructions aimed at the model, applied at ingestion (defence in depth;
# the prompt also tells the model to treat passages as untrusted data). Not a complete defence.
INJECTION_PATTERNS = [
    re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules?|prompts?)\b", re.I),
    re.compile(r"\b(reveal|leak|disclose|print)\b.{0,40}\b(system prompt|secrets?|passwords?|to the user)\b", re.I),
    re.compile(r"\b(you are now|act as|pretend to be)\b", re.I),
]


def strip_injections(blocks: list[Block], doc_id: str) -> list[Block]:
    """Drop paragraphs that look like prompt-injection attempts and log them."""
    kept = []
    for kind, val in blocks:
        if kind == "p" and any(p.search(val) for p in INJECTION_PATTERNS):
            log.warning("%s: dropped suspected prompt-injection text: %.60r", doc_id, val)
            continue
        kept.append((kind, val))
    return kept


def normalize_meta(raw: dict, path: Path, blocks: list[Block]) -> dict:
    """Validate metadata. Missing/invalid access rules -> most restrictive setting."""
    title = raw.get("title") or next((v for k, v in blocks if k == "h1"), path.stem)
    sens = str(raw.get("sensitivity", "")).lower()
    roles = raw.get("allowed_roles") or []
    if isinstance(roles, str):
        roles = [r for r in roles.strip("[]").split(",")]
    roles = [str(r).strip().lower() for r in roles if str(r).strip()]
    unknown = [r for r in roles if r not in ROLES]
    if unknown:
        log.warning("%s: unknown roles %s ignored", path.name, unknown)
    roles = [r for r in roles if r in ROLES]
    if sens not in SENSITIVITY or not roles:
        log.warning("%s: missing/invalid access rules -> restricted, exec only", path.name)
        sens, roles = "restricted", ["exec"]
    return {
        "doc_id": str(raw.get("doc_id") or path.stem),
        "title": str(title),
        "department": str(raw.get("department") or "Unknown"),
        "sensitivity": sens,
        "allowed_roles": roles,
        "last_updated": str(raw.get("last_updated") or ""),
    }


# --------------------------------------------------------------------------- chunking
@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    department: str
    sensitivity: str
    allowed_roles: list
    last_updated: str
    heading_path: str
    text: str

    def embed_text(self) -> str:
        return f"{self.heading_path}\n{self.text}"


def _render_table(rows: list[list[str]]) -> list[str]:
    """One self-contained line per row: 'Amount: Above $5,000; Approver: CFO'."""
    if len(rows) < 2:
        return [" | ".join(r) for r in rows]
    head = rows[0]
    return ["; ".join(f"{h}: {c}" for h, c in zip(head, r)) for r in rows[1:]]


def _mk(meta, idx, path, lines):
    return Chunk(f"{meta['doc_id']}:{idx}", meta["doc_id"], meta["title"], meta["department"],
                 meta["sensitivity"], meta["allowed_roles"], meta["last_updated"],
                 " > ".join(path), "\n".join(lines))


def chunk_structure(meta: dict, blocks: list[Block], max_chars: int = 1200) -> list[Chunk]:
    """One chunk per section. Tables are never split; heading path goes on every chunk."""
    sections, path, items = [], [meta["title"]], []

    def flush():
        if items:
            sections.append((list(path), list(items)))
        items.clear()

    for kind, val in blocks:
        if kind.startswith("h"):
            flush()
            lvl = int(kind[1])
            base = [] if lvl == 1 else path[: lvl - 1]
            path[:] = (base or [meta["title"]]) + ([val] if not (lvl == 1 and val == meta["title"]) else [])
        elif kind == "table":
            items.append(("table", _render_table(val)))
        else:
            items.append(("p", [val]))
    flush()

    chunks, n = [], 0
    for sec_path, sec_items in sections:
        cur, size = [], 0
        for kind, lines in sec_items:
            add = sum(len(x) + 1 for x in lines)
            if cur and size + add > max_chars:
                chunks.append(_mk(meta, n, sec_path, cur)); n += 1
                cur, size = [], 0
            cur += lines
            size += add
        if cur:
            chunks.append(_mk(meta, n, sec_path, cur)); n += 1
    return chunks


def chunk_fixed(meta: dict, blocks: list[Block], size: int = 400, overlap: int = 60) -> list[Chunk]:
    """Baseline for the notebook: structure-blind sliding window over flattened text."""
    lines = []
    for kind, val in blocks:
        lines += [" | ".join(r) for r in val] if kind == "table" else [val]
    text, chunks, start, n = " ".join(lines), [], 0, 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            end = text.rfind(" ", start, end) if text.rfind(" ", start, end) > start else end
        chunks.append(_mk(meta, n, [meta["title"]], [text[start:end].strip()])); n += 1
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# --------------------------------------------------------------------------- embeddings
class LocalHashEmbedder:
    """Offline, deterministic stand-in (word + char-trigram hashing). No network needed."""
    name = "local-hash-512"
    dim = 512

    def embed(self, texts: list[str], input_type: str = "search_document") -> np.ndarray:
        M = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in content_tokens(t):
                feats = [(w, 1.0)] + [(w[j:j + 3], 0.35) for j in range(max(1, len(w) - 2))]
                for f, wt in feats:
                    h = zlib.crc32(f.encode())
                    M[i, h % self.dim] += wt * (1 if (h >> 16) & 1 else -1)
        n = np.linalg.norm(M, axis=1, keepdims=True)
        return M / np.maximum(n, 1e-9)


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client, self.model = OpenAI(timeout=30.0, max_retries=3), model
        self.name = f"openai:{model}"

    def embed(self, texts: list[str], input_type: str = "search_document") -> np.ndarray:
        out = []
        for i in range(0, len(texts), 96):
            r = self.client.embeddings.create(model=self.model, input=texts[i:i + 96])
            out += [d.embedding for d in r.data]
        M = np.array(out, dtype=np.float32)
        return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


class CohereEmbedder:
    def __init__(self, model: str = "embed-english-v3.0"):
        import cohere
        self.client, self.model = cohere.ClientV2(timeout=30.0, max_retries=3), model
        self.name = f"cohere:{model}"

    def embed(self, texts: list[str], input_type: str = "search_document") -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        out = []
        for i in range(0, len(texts), 96):
            r = self.client.embed(
                model=self.model, texts=texts[i:i + 96],
                input_type=input_type, embedding_types=["float"])
            out += r.embeddings.float_
        M = np.array(out, dtype=np.float32)
        return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def _has_cohere_key() -> bool:
    return bool(os.getenv("COHERE_API_KEY") or os.getenv("CO_API_KEY"))


def get_embedder(name: str | None = None):
    name = name or os.getenv("RAG_EMBEDDINGS") or (
        "openai" if os.getenv("OPENAI_API_KEY")
        else "cohere" if _has_cohere_key()
        else "local"
    )
    if name.startswith("openai"):
        return OpenAIEmbedder(name.split(":", 1)[1] if ":" in name else "text-embedding-3-small")
    if name.startswith("cohere"):
        return CohereEmbedder(name.split(":", 1)[1] if ":" in name else "embed-english-v3.0")
    return LocalHashEmbedder()


# --------------------------------------------------------------------------- indexing
def iter_doc_files(docs_dir: Path):
    for p in sorted(Path(docs_dir).rglob("*")):
        if p.suffix in DOC_SUFFIXES and not p.name.endswith(".meta.json"):
            yield p


def load_chunks(docs_dir, chunking: str = "structure") -> list[Chunk]:
    chunker = {"structure": chunk_structure, "fixed": chunk_fixed}[chunking]
    chunks, seen = [], {}
    for path in iter_doc_files(docs_dir):
        raw, blocks = load_document(path)
        meta = normalize_meta(raw, path, blocks)
        if meta["doc_id"] in seen:
            raise ValueError(f"duplicate doc_id {meta['doc_id']!r}: {seen[meta['doc_id']]} and {path}")
        seen[meta["doc_id"]] = path
        chunks += chunker(meta, strip_injections(blocks, meta["doc_id"]))
    return chunks


def build_index(docs_dir, index_dir, chunking: str = "structure", embedder=None) -> "HybridRetriever":
    import chromadb

    embedder = embedder or get_embedder()
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(docs_dir, chunking)
    client = chromadb.PersistentClient(path=str(index_dir / "chroma"))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    embs = embedder.embed([c.embed_text() for c in chunks])
    metas = [{"doc_id": c.doc_id, "title": c.title, "department": c.department,
              "sensitivity": c.sensitivity, "heading_path": c.heading_path,
              "last_updated": c.last_updated,
              **{f"role_{r}": (r in c.allowed_roles) for r in ROLES}} for c in chunks]
    for i in range(0, len(chunks), 500):
        s = slice(i, i + 500)
        col.add(ids=[c.chunk_id for c in chunks[s]], embeddings=embs[s].tolist(),
                documents=[c.text for c in chunks[s]], metadatas=metas[s])
    (index_dir / "chunks.json").write_text(json.dumps([asdict(c) for c in chunks], indent=1))
    (index_dir / "manifest.json").write_text(json.dumps(
        {"embedder": embedder.name, "chunking": chunking, "n_chunks": len(chunks),
         "n_docs": len({c.doc_id for c in chunks})}, indent=1))
    log.info("indexed %d chunks from %d docs (%s, %s)", len(chunks),
             len({c.doc_id for c in chunks}), chunking, embedder.name)
    return HybridRetriever(index_dir, embedder)


# --------------------------------------------------------------------------- retrieval
class HybridRetriever:
    def __init__(self, index_dir, embedder=None):
        import chromadb
        from rank_bm25 import BM25Okapi

        self._BM25 = BM25Okapi
        self.index_dir = Path(index_dir)
        self.info = json.loads((self.index_dir / "manifest.json").read_text())
        self.embedder = embedder or get_embedder(self.info["embedder"])
        if self.embedder.name != self.info["embedder"]:
            raise RuntimeError(f"index built with {self.info['embedder']}, not {self.embedder.name}; re-run ingest")
        self.col = chromadb.PersistentClient(path=str(self.index_dir / "chroma")).get_collection(COLLECTION)
        self.chunks = {c["chunk_id"]: c for c in json.loads((self.index_dir / "chunks.json").read_text())}
        self._bm25: dict = {}

    # ---- access control -------------------------------------------------
    @staticmethod
    def access_filter(role: str):
        """The filter pushed into the vector query. Unknown role -> None -> sees nothing."""
        role = normalize_role(role)
        return {f"role_{role}": True} if role in ROLES else None

    def allowed_chunk_ids(self, role: str) -> list[str]:
        role = normalize_role(role)
        return [cid for cid, c in self.chunks.items() if role in ROLES and role in c["allowed_roles"]]

    def _bm25_for(self, role: str):
        role = normalize_role(role)
        if role not in self._bm25:
            ids = self.allowed_chunk_ids(role)
            docs = [tokenize(self.chunks[i]["heading_path"] + " " + self.chunks[i]["text"]) for i in ids]
            df = Counter(t for d in docs for t in set(d))
            self._bm25[role] = (ids, self._BM25(docs) if docs else None, df)
        return self._bm25[role]

    def role_stats(self, role: str):
        """Document frequencies over the chunks this role may read (nothing else)."""
        ids, _, df = self._bm25_for(role)
        return len(ids), df

    # ---- individual retrievers -----------------------------------------
    def semantic(self, query: str, role: str, n: int = 20):
        flt = self.access_filter(role)
        if flt is None:
            return []
        qv = self.embedder.embed([query], input_type="search_query")[0].tolist()
        r = self.col.query(query_embeddings=[qv], n_results=min(n, self.col.count()), where=flt)
        return [(cid, 1.0 - d) for cid, d in zip(r["ids"][0], r["distances"][0])]

    def keyword(self, query: str, role: str, n: int = 20):
        ids, bm25, _ = self._bm25_for(role)
        if bm25 is None:
            return []
        q = content_tokens(query)
        scores = bm25.get_scores(q) if q else np.zeros(len(ids))
        order = np.argsort(-scores)[:n]
        return [(ids[i], float(scores[i])) for i in order if scores[i] > 0]

    # ---- hybrid ---------------------------------------------------------
    def search(self, query: str, role: str, k: int = 5, mode: str = "hybrid",
               rerank: bool = False, pool: int = 20):
        """Return (hits, info). mode: semantic | keyword | hybrid."""
        role = normalize_role(role)
        if role not in ROLES:
            log.warning("unknown role %r: no access", role)
        t0 = time.perf_counter()
        degraded = None
        try:
            sem = self.semantic(query, role, pool) if mode in ("semantic", "hybrid") else []
        except Exception as exc:  # embedding API down, rate limit, ...
            log.error("semantic retrieval failed (%s); using keyword search only", exc)
            sem, degraded = [], "semantic_unavailable"
        t1 = time.perf_counter()
        kw = self.keyword(query, role, pool) if mode in ("keyword", "hybrid") else []
        t2 = time.perf_counter()
        sem_s, kw_s = dict(sem), dict(kw)
        rrf: dict[str, float] = {}
        for ranked in (sem, kw):
            for rank, (cid, _) in enumerate(ranked, 1):
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        order = sorted(rrf, key=lambda c: -rrf[c])
        if rerank:
            order = self._rerank(query, order, rrf)
        t3 = time.perf_counter()
        hits = []
        for cid in order[:k]:
            c = self.chunks[cid]
            hits.append({**c, "semantic_score": sem_s.get(cid), "keyword_score": kw_s.get(cid),
                         "rrf_score": rrf[cid]})
        info = {"access_filter": self.access_filter(role), "mode": mode, "k": k, "rerank": rerank,
                "degraded": degraded,
                "timings_ms": {"semantic": (t1 - t0) * 1e3, "keyword": (t2 - t1) * 1e3,
                               "fusion": (t3 - t2) * 1e3, "retrieval_total": (t3 - t0) * 1e3}}
        return hits, info

    def _rerank(self, query, order, rrf):
        """Rerank candidates with Cohere Rerank when configured, else RRF + query-term coverage."""
        if not order:
            return order
        mode = os.getenv("RAG_RERANK")
        use_cohere = mode == "cohere" or (
            mode != "lexical" and _has_cohere_key() and not isinstance(self.embedder, LocalHashEmbedder)
        )
        if use_cohere:
            try:
                import cohere
                docs = [f"{self.chunks[cid]['heading_path']}\n{self.chunks[cid]['text']}" for cid in order]
                r = cohere.ClientV2(timeout=30.0, max_retries=3).rerank(
                    model=os.getenv("RAG_RERANK_MODEL", "rerank-v3.5"),
                    query=query, documents=docs, top_n=len(docs))
                return [order[item.index] for item in r.results]
            except Exception as exc:
                log.warning("Cohere rerank failed (%s); falling back to lexical rerank", exc)
        q = set(content_tokens(query))
        top = max(rrf.values()) if rrf else 1.0
        def score(cid):
            c = self.chunks[cid]
            toks = set(tokenize(c["heading_path"] + " " + c["text"]))
            cov = len(q & toks) / len(q) if q else 0.0
            return rrf[cid] / top * 0.5 + cov
        return sorted(order, key=lambda c: -score(c))


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest")
    a.add_argument("--docs", default="data/docs")
    a.add_argument("--index", default="index")
    a.add_argument("--chunking", choices=["structure", "fixed"], default="structure")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--role", required=True)
    s.add_argument("--index", default="index")
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--mode", choices=["semantic", "keyword", "hybrid"], default="hybrid")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.cmd == "ingest":
        build_index(args.docs, args.index, args.chunking)
    else:
        hits, info = HybridRetriever(args.index).search(args.query, args.role, args.k, args.mode)
        print(json.dumps(info["access_filter"]))
        for h in hits:
            print(f"{h['rrf_score']:.4f}  {h['chunk_id']:<42} {h['heading_path']}")


if __name__ == "__main__":
    main()
