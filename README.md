# Hybrid RAG System — Dense + Sparse + Re-Ranking

A production-style Retrieval Augmented Generation (RAG) pipeline designed to overcome the core limitations of dense semantic search by combining:

- Dense Embeddings (FAISS)
- Sparse Retrieval (BM25)
- Reciprocal Rank Fusion (RRF)
- Re-Ranking Layer
- Optimized Chunking Strategy

Built as part of an advanced AI Engineering track.

---

## 🚨 Problem with Dense Retrieval

Dense semantic search is powerful for meaning, but fails badly when queries involve:

- Numbers
- Exact terminology
- Code snippets
- Proper nouns
- Short factual matches

Additionally:

> Long chunks cause embedding drift — the embedding becomes an average of many ideas, blurring important details.

This leads to retrieval failure even when relevant text exists.

---

## ✅ Why Hybrid Retrieval?

Sparse search (BM25) is excellent at:

- Exact word match
- Rare keywords
- Numeric tokens
- Technical identifiers

Dense search is excellent at:

- Semantic similarity
- Paraphrased queries
- Conceptual meaning

Hybrid = Best of both worlds.

---

## ⚙️ Architecture

            User Query
                 │
     ┌───────────▼───────────┐
     │     Query Expansion    │
     └───────────┬───────────┘
                 │
    ┌────────────▼────────────┐
    │  Dense Retrieval (FAISS)│
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │  Sparse Retrieval (BM25)│
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │  Fusion via RRF         │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │  Re-Ranking Layer       │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │ Context → LLM Generation│
    └─────────────────────────┘

---

## 🔁 Reciprocal Rank Fusion (RRF)

RRF merges rankings from dense and sparse retrieval without relying on score normalization.

Formula:

\[
RRF(d) = \sum \frac{1}{k + rank(d)}
\]

Where:
- `rank(d)` = position in each retrieval list
- `k` = constant (typically 60)

This ensures documents highly ranked in either system are preserved.

---

## 🎯 Re-Ranking

A cross-encoder model reorders top fused results by evaluating query-document relevance more precisely than embeddings.

This step dramatically boosts final context quality before passing to the LLM.

---

## 📂 Project Structure

Hybrid-RAG-System/
│── indexing/
│ ├── chunking.py
│ ├── embed_store.py
│
│── retrieval/
│ ├── dense.py
│ ├── sparse.py
│ ├── fusion.py
│ ├── reranker.py
│
│── pipeline.py
│── requirements.txt
│── README.md


---

## 🚀 Features

- Adaptive chunking to reduce embedding drift
- Dual retrieval engine
- Rank-based fusion (RRF)
- Re-ranking using cross-encoder
- Modular production-style pipeline

---

## 💼 Portfolio Value

This project demonstrates:

- Real-world RAG architecture
- Understanding of retrieval failure modes
- Hybrid search engineering
- Ranking theory (RRF)
- Production-oriented ML design

A strong showcase for AI Engineer / Applied ML roles.

---

## 📌 Future Extension

- Agent layer on top of RAG
- Tool-aware retrieval
- Memory-augmented agents
- Multi-query reasoning

---

**Author:** Omar Fadlallah  
AI Engineer | NLP & Retrieval Systems
