from huggingface_hub import hf_hub_download
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import re
import time
import json
import pickle
import torch
import numpy as np
import faiss
import scipy.sparse as sp
import streamlit as st
from pathlib import Path
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from FlagEmbedding import BGEM3FlagModel

# ── Config ──────────────────────────────────────────────────────────────────
INDEX_DIR = Path("lexsearch_faiss")
INDEX_DIR.mkdir(exist_ok=True)

@st.cache_resource(show_spinner="Downloading index files...")
def download_index():
    files = ["faiss_index.bin", "sparse_matrix.npz", "metadata.pkl"]
    for fname in files:
        dest = INDEX_DIR / fname
        if not dest.exists():
            hf_hub_download(
                repo_id="AkshatJupitice/lexsearch-faiss-index",
                filename=fname,
                repo_type="dataset",
                local_dir=str(INDEX_DIR),
                token=os.environ.get("HF_TOKEN"),
            )

download_index()

FIRST_PASS_K   = 100
RRF_K          = 60
RERANK_TOP_N   = 50
FINAL_DOCS     = 2
CHUNKS_PER_DOC = 5

RHETORICAL_WEIGHTS = {
    "RATIO":    1.5,
    "RULING":   1.3,
    "ARGUMENT": 1.0,
    "FACTS":    0.7,
    "GENERAL":  0.5,
}

STATUTE_PATTERN = re.compile(
    r'\b(Section|Art\.|Article|Order|Rule|Schedule)\s+[\dA-Z]+\b',
    re.IGNORECASE
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LexSearch v2 — Indian Supreme Court",
    page_icon="⚖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.lex-header { padding: 2rem 0 1.2rem 0; border-bottom: 2px solid #1a1a2e; margin-bottom: 1.5rem; }
.lex-title  { font-family: 'DM Serif Display', serif; font-size: 2.6rem; color: #1a1a2e; letter-spacing: -0.5px; margin: 0; line-height: 1.1; }
.lex-subtitle { font-size: 0.85rem; color: #666; margin-top: 0.3rem; font-weight: 400; }

.result-card { background:#ffffff; border:1px solid #e8e8e8; border-left:4px solid #1a1a2e; border-radius:4px; padding:1.2rem 1.4rem; margin-bottom:1rem; }
.result-rank  { font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#999; text-transform:uppercase; letter-spacing:1px; margin-bottom:0.3rem; }
.result-title { font-family:'DM Serif Display',serif; font-size:1.25rem; color:#1a1a2e; margin:0 0 0.3rem 0; line-height:1.3; }
.result-meta  { font-size:0.8rem; color:#666; margin-bottom:0.6rem; }
.result-meta span { margin-right:1rem; }

.tag     { display:inline-block; background:#f0f0f5; color:#1a1a2e; font-size:0.72rem; font-weight:500; padding:2px 8px; border-radius:2px; margin:2px 3px 2px 0; font-family:'JetBrains Mono',monospace; }
.tag-act { background:#e8f0fe; color:#1a56db; }

.label-RULING   { display:inline-block; font-size:0.68rem; font-weight:600; padding:2px 7px; border-radius:2px; margin-right:6px; letter-spacing:0.5px; text-transform:uppercase; background:#fef3c7; color:#92400e; }
.label-RATIO    { display:inline-block; font-size:0.68rem; font-weight:600; padding:2px 7px; border-radius:2px; margin-right:6px; letter-spacing:0.5px; text-transform:uppercase; background:#d1fae5; color:#065f46; }
.label-FACTS    { display:inline-block; font-size:0.68rem; font-weight:600; padding:2px 7px; border-radius:2px; margin-right:6px; letter-spacing:0.5px; text-transform:uppercase; background:#e0e7ff; color:#3730a3; }
.label-ARGUMENT { display:inline-block; font-size:0.68rem; font-weight:600; padding:2px 7px; border-radius:2px; margin-right:6px; letter-spacing:0.5px; text-transform:uppercase; background:#fce7f3; color:#9d174d; }
.label-GENERAL  { display:inline-block; font-size:0.68rem; font-weight:600; padding:2px 7px; border-radius:2px; margin-right:6px; letter-spacing:0.5px; text-transform:uppercase; background:#f3f4f6; color:#374151; }

.excerpt-box { background:#fafafa; border-left:3px solid #e0e0e0; padding:0.8rem 1rem; margin:0.5rem 0; font-size:0.875rem; line-height:1.75; color:#333; border-radius:0 3px 3px 0; }

.metrics-row { display:flex; gap:1.5rem; margin-bottom:1.2rem; flex-wrap:wrap; }
.metric-box  { background:#f8f8fc; border:1px solid #e8e8f0; border-radius:4px; padding:0.5rem 1rem; min-width:110px; }
.metric-label { font-size:0.7rem; color:#888; text-transform:uppercase; letter-spacing:0.8px; }
.metric-value { font-family:'JetBrains Mono',monospace; font-size:1.1rem; font-weight:600; color:#1a1a2e; }

div[data-testid="stTextInput"] input { font-size:1rem; border:2px solid #1a1a2e !important; border-radius:3px !important; padding:0.65rem 0.9rem !important; }
div[data-testid="stTextInput"] input:focus { border-color:#4f46e5 !important; box-shadow:0 0 0 3px rgba(79,70,229,0.08) !important; }
</style>
""", unsafe_allow_html=True)


# ── Loaders ──────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading BGE-M3 embedder...")
def load_embedder():
    emb = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)  # fp16 off for CPU
    emb.model = emb.model.to("cpu")
    return emb

@st.cache_resource(show_spinner="Loading reranker...")
def load_reranker():
    tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
    mdl = AutoModelForSequenceClassification.from_pretrained(
        "BAAI/bge-reranker-v2-m3", torch_dtype=torch.float32  # float32 for CPU
    ).to("cpu")
    mdl.eval()
    return tok, mdl, "cpu"

@st.cache_resource(show_spinner="Loading FAISS index...")
def load_faiss():
    return faiss.read_index(str(INDEX_DIR / "faiss_index.bin"))

@st.cache_resource(show_spinner="Loading sparse matrix...")
def load_sparse():
    return sp.load_npz(str(INDEX_DIR / "sparse_matrix.npz"))

@st.cache_resource(show_spinner="Loading metadata...")
def load_metadata():
    with open(INDEX_DIR / "metadata.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_resource(show_spinner="Building doc index...")
def build_doc_index(_metadata):
    mapping = defaultdict(list)
    for idx, m in enumerate(_metadata):
        mapping[m["doc_id"]].append(idx)
    return mapping


# ── Load everything ───────────────────────────────────────────────────────────
embedder                                    = load_embedder()
reranker_tokenizer, reranker_model, rr_dev  = load_reranker()
index                                       = load_faiss()
sparse_matrix                               = load_sparse()
metadata                                    = load_metadata()
DOC_ID_TO_CHUNK_INDICES                     = build_doc_index(metadata)


# ── Query helpers ─────────────────────────────────────────────────────────────
def is_valid_query(query: str) -> bool:
    words = query.strip().split()
    if len(words) < 3:
        return False
    if re.match(r'^\s*\d+\s*:|\(\d{4}\)\s+\d+\s+S\.C', query):
        return False
    proper_nouns = sum(1 for w in words if w[0].isupper() and len(w) > 2)
    if proper_nouns / len(words) > 0.75:
        return False
    return True

def parse_boolean_and_terms(query: str):
    quoted = re.findall(r'"([^"]+)"', query)
    if bool(re.search(r'\bAND\b', query)) and len(quoted) >= 2:
        return quoted
    return None

def find_chunks_matching_and_terms(required_terms: list) -> set:
    required_lower = [t.lower() for t in required_terms]
    allowed = set()
    for doc_id, chunk_indices in DOC_ID_TO_CHUNK_INDICES.items():
        doc_text = " ".join(metadata[i]["text"] for i in chunk_indices).lower()
        if all(term in doc_text for term in required_lower):
            allowed.update(chunk_indices)
    return allowed


# ── Retrieval helpers ─────────────────────────────────────────────────────────
def encode_query(text: str):
    out = embedder.encode(
        [text],
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
        max_length=512,
    )
    dense  = out["dense_vecs"][0].astype(np.float32)
    faiss.normalize_L2(dense.reshape(1, -1))
    sparse = {int(k): float(v) for k, v in out["lexical_weights"][0].items()}
    return dense, sparse


def sparse_search(query_sparse: dict, query: str = "", top_k: int = FIRST_PASS_K):
    vocab_size = sparse_matrix.shape[1]
    indices = np.array([k for k in query_sparse.keys() if k < vocab_size], dtype=np.int32)
    values  = np.array([query_sparse[k] for k in query_sparse.keys() if k < vocab_size], dtype=np.float32)

    q_vec = sp.csr_matrix(
        (values, (np.zeros(len(indices), dtype=np.int32), indices)),
        shape=(1, vocab_size), dtype=np.float32,
    )
    scores = (sparse_matrix @ q_vec.T).toarray().flatten()

    # Statute boost
    if STATUTE_PATTERN.search(query):
        query_terms = [t.lower() for t in query.split() if len(t) > 2]
        for chunk_idx in range(len(metadata)):
            chunk_text = metadata[chunk_idx]["text"].lower()
            matches = sum(1 for t in query_terms if t in chunk_text)
            if matches > 0:
                scores[chunk_idx] *= (1 + 0.1 * matches)

    top_indices = np.argpartition(scores, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    return [(int(idx), float(scores[idx])) for idx in top_indices]


def rrf_fuse(dense_indices, dense_scores, sparse_hits, k=RRF_K):
    scores, payloads = {}, {}
    for rank, (idx, score) in enumerate(zip(dense_indices, dense_scores)):
        scores[idx]   = scores.get(idx, 0) + 1 / (k + rank + 1)
        payloads[idx] = metadata[idx]
    for rank, (idx, score) in enumerate(sparse_hits):
        scores[idx]   = scores.get(idx, 0) + 1 / (k + rank + 1)
        payloads[idx] = metadata[idx]
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(idx, rrf_score, payloads[idx]) for idx, rrf_score in ranked]


def rerank(query: str, chunks: list) -> list:
    inputs = reranker_tokenizer(
        [query] * len(chunks), chunks,
        return_tensors="pt", truncation=True,
        max_length=512, padding=True,
    ).to(rr_dev)
    with torch.no_grad():
        scores = reranker_model(**inputs).logits.squeeze(-1).float().tolist()
    return scores


def aggregate_to_docs(reranked_chunks, final_docs=FINAL_DOCS):
    doc_chunks = {}
    for text, score, payload in reranked_chunks:
        doc_id = payload["doc_id"]
        if doc_id not in doc_chunks:
            doc_chunks[doc_id] = []
        doc_chunks[doc_id].append((score, payload))

    doc_scores = {}
    for doc_id, chunk_list in doc_chunks.items():
        chunk_list.sort(key=lambda x: x[0], reverse=True)
        max_score     = chunk_list[0][0]
        support_score = sum(
            RHETORICAL_WEIGHTS.get(p.get("rhetorical", "GENERAL"), 0.5) * s
            for s, p in chunk_list[1:6]
        )
        doc_scores[doc_id] = max_score + 0.3 * support_score

    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
    results = []
    for doc_id, doc_score in sorted_docs[:final_docs]:
        top_chunks = sorted(doc_chunks[doc_id], key=lambda x: x[0], reverse=True)
        # collect sections + acts from top chunks
        seen_s, seen_a = set(), set()
        sections, acts = [], []
        for _, p in top_chunks[:5]:
            for s in p.get("sections", []):
                if s not in seen_s: sections.append(s); seen_s.add(s)
            for a in p.get("acts", []):
                if a not in seen_a: acts.append(a); seen_a.add(a)
        results.append({
            "doc_id":   doc_id,
            "score":    doc_score,
            "chunks":   [p for _, p in top_chunks[:CHUNKS_PER_DOC]],
            "sections": sections[:5],
            "acts":     acts[:3],
            "year":     top_chunks[0][1].get("year"),
        })
    return results


def search(
    query: str,
    year_from=None, year_to=None,
    act_filter=None, section_filter=None,
    top_n=FINAL_DOCS,
):
    # Boolean AND
    required_terms = parse_boolean_and_terms(query)
    allowed_idx    = find_chunks_matching_and_terms(required_terms) if required_terms else None
    if required_terms and not allowed_idx:
        return []

    dense_vec, sparse_vec = encode_query(query)

    scores, indices  = index.search(dense_vec.reshape(1, -1), FIRST_PASS_K)
    dense_hits_idx   = indices[0].tolist()
    dense_hits_score = scores[0].tolist()

    # Filters on dense hits
    if year_from or year_to or act_filter or section_filter or allowed_idx:
        filtered_idx, filtered_scores = [], []
        for idx, s in zip(dense_hits_idx, dense_hits_score):
            m = metadata[idx]
            if allowed_idx and idx not in allowed_idx:
                continue
            if year_from and (not m.get("year") or m["year"] < year_from):
                continue
            if year_to and (not m.get("year") or m["year"] > year_to):
                continue
            if act_filter and not any(act_filter.lower() in a.lower() for a in m.get("acts", [])):
                continue
            if section_filter and not any(section_filter.lower() in s2.lower() for s2 in m.get("sections", [])):
                continue
            filtered_idx.append(idx)
            filtered_scores.append(s)
        dense_hits_idx, dense_hits_score = filtered_idx, filtered_scores

    sparse_hits = sparse_search(sparse_vec, query=query)

    # Filter sparse hits too
    if allowed_idx or act_filter or section_filter or year_from or year_to:
        sparse_hits = [
            (idx, s) for idx, s in sparse_hits
            if (not allowed_idx or idx in allowed_idx) and
               (not year_from or (metadata[idx].get("year") and metadata[idx]["year"] >= year_from)) and
               (not year_to   or (metadata[idx].get("year") and metadata[idx]["year"] <= year_to)) and
               (not act_filter or any(act_filter.lower() in a.lower() for a in metadata[idx].get("acts", []))) and
               (not section_filter or any(section_filter.lower() in s2.lower() for s2 in metadata[idx].get("sections", [])))
        ]

    fused = rrf_fuse(dense_hits_idx, dense_hits_score, sparse_hits)
    top50 = fused[:RERANK_TOP_N]

    if not top50:
        return []

    chunk_texts   = [item[2]["text"] for item in top50]
    rerank_scores = rerank(query, chunk_texts)

    reranked = sorted(
        zip(chunk_texts, rerank_scores, [item[2] for item in top50]),
        key=lambda x: x[1], reverse=True,
    )
    return aggregate_to_docs(reranked, final_docs=top_n)


def parse_doc_name(doc_id: str):
    parts = Path(doc_id).stem.split("_on_")
    name  = parts[0].replace("_", " ").strip()
    date  = parts[1].replace("_", " ") if len(parts) > 1 else ""
    year  = Path(doc_id).parent.name
    return name, date, year


# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="lex-header">
    <div class="lex-title">⚖ LexSearch</div>
    <div class="lex-subtitle">
        Semantic search over Indian Supreme Court judgments &nbsp;·&nbsp;
        1950–2025 &nbsp;·&nbsp; 26,688 cases &nbsp;·&nbsp; 589,085 indexed passages
    </div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙ Filters")

    all_years  = sorted(set(m["year"] for m in metadata if m.get("year")))
    year_range = st.slider(
        "Year range",
        min_value=int(all_years[0]),
        max_value=int(all_years[-1]),
        value=(1950, 2025),
    )
    year_from = year_range[0] if year_range[0] > int(all_years[0]) else None
    year_to   = year_range[1] if year_range[1] < int(all_years[-1]) else None

    act_filter     = st.text_input("Filter by Act",     placeholder="e.g. Indian Penal Code")
    section_filter = st.text_input("Filter by Section", placeholder="e.g. S.302")

    st.divider()
    show_chunks = st.toggle("Show relevant excerpts", value=True)
    n_excerpts  = st.slider("Excerpts per result", 1, 5, 3)
    top_n       = st.radio("Results to show", [2, 3, 5], index=0, horizontal=True)

    st.divider()
    st.caption("**Model:** BGE-M3")
    st.caption("**Reranker:** bge-reranker-v2-m3")
    st.caption("**Index:** FAISS + BGE-M3 Sparse")
    st.caption("**Fusion:** Reciprocal Rank Fusion (k=60)")
    st.caption("**Aggregation:** Section-Weighted MaxP")
    st.caption(f"**Chunks:** {len(metadata):,}")
    st.caption(
        "**Boolean AND:** wrap terms in quotes\n"
        'e.g. `"anticipatory bail" AND "Sessions Court"`'
    )

query = st.text_input(
    "Search",
    placeholder='e.g. Can a dying declaration alone be the basis of conviction?  '
                '·  Try: "Section 304B" AND "burden of proof"',
    label_visibility="collapsed",
)

if query:
    if not is_valid_query(query):
        st.warning(
            "Enter a meaningful legal query — at least 3 words. "
            "Avoid party names or citation numbers alone."
        )
    else:
        try:
            with st.spinner("Searching..."):
                t0      = time.perf_counter()
                results = search(
                    query,
                    year_from=year_from,
                    year_to=year_to,
                    act_filter=act_filter if act_filter else None,
                    section_filter=section_filter if section_filter else None,
                    top_n=top_n,
                )
                latency_ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            st.error(f"Retrieval error: {e}")
            st.stop()

        if not results:
            st.info("No results found. Try rephrasing your query or removing filters.")
        else:
            st.markdown(f"""
            <div class="metrics-row">
                <div class="metric-box">
                    <div class="metric-label">Results</div>
                    <div class="metric-value">{len(results)}</div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">Latency</div>
                    <div class="metric-value">{latency_ms:.0f}ms</div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">Fusion</div>
                    <div class="metric-value">RRF-60</div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">Passages</div>
                    <div class="metric-value">{sum(len(r['chunks']) for r in results)}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            for i, r in enumerate(results):
                name, date, year = parse_doc_name(r["doc_id"])

                section_tags = "".join(f'<span class="tag">{s}</span>' for s in r.get("sections", [])[:4])
                act_tags     = "".join(f'<span class="tag tag-act">{a}</span>' for a in r.get("acts", [])[:3])

                st.markdown(f"""
                <div class="result-card">
                    <div class="result-rank">Rank #{i+1} &nbsp;·&nbsp; Score {r['score']:.4f}</div>
                    <div class="result-title">{name}</div>
                    <div class="result-meta">
                        <span>📅 {date}</span>
                        <span>🗓 {year or r.get('year', '—')}</span>
                    </div>
                    <div>{section_tags}{act_tags}</div>
                </div>
                """, unsafe_allow_html=True)

                search_name = name.replace(" ", "+")
                st.link_button(
                    "View on Indian Kanoon ↗",
                    f"https://indiankanoon.org/search/?formInput={search_name}",
                )

                if show_chunks and r["chunks"]:
                    st.markdown("**Relevant excerpts:**")
                    for chunk in r["chunks"][:n_excerpts]:
                        label    = chunk.get("rhetorical", "GENERAL")
                        sections = ", ".join(chunk.get("sections", [])[:2])
                        header   = f"{label}"
                        if sections:
                            header += f" · {sections}"
                        with st.expander(header, expanded=True):
                            st.markdown(
                                f'<div class="excerpt-box">{chunk["text"]}</div>',
                                unsafe_allow_html=True,
                            )

                st.divider()

st.markdown(
    "<div style='text-align:center;color:#aaa;font-size:0.78rem;padding:1rem 0'>"
    "LexSearch v2 &nbsp;·&nbsp; BGE-M3 + FAISS + Learned Sparse + bge-reranker-v2-m3 &nbsp;·&nbsp; "
    "RRF Fusion + Section-Weighted MaxP &nbsp;·&nbsp; 26,688 SC Judgments 1950–2025"
    "</div>",
    unsafe_allow_html=True,
)