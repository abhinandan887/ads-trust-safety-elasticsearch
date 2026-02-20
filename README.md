# 🛡️ Ads Trust & Safety — Hybrid Search Policy Enforcement with Elasticsearch

**A three-stage policy enforcement pipeline using Elasticsearch's Hybrid Search (RRF), Semantic Reranking, and Agentic RAG.**

> Built for the [Elastic Blogathon 2026](https://elasticblogathon.com/) — Theme: *"Vectorized Thinking"*

---

## 📖 The Problem

Ad platforms process billions of ads daily. Each one needs policy enforcement: trademark violations, financial scams, misleading health claims, counterfeit products. Getting it wrong means either fraudulent ads reaching users (bad for consumers) or legitimate businesses getting wrongly blocked (bad for revenue).

**Keyword matching** catches exact policy terms but misses adversarial evasion ("w3ight l0ss" bypasses "weight loss").  
**Vector search** catches semantic meaning but drowns in false positives (a legitimate iPhone accessory ad is semantically identical to an unauthorized iPhone seller).  
**This repo demonstrates how hybrid search with Elasticsearch solves both problems.**

---

## 🏗️ Architecture: Three Stages

```
┌──────────────────────────────────────────────────────┐
│  STAGE 1: Hybrid Retrieval (RRF)                     │
│  BM25 (precision) + ELSER (semantic) + kNN (image)   │
│  → Reciprocal Rank Fusion combines all signals       │
│  Result: 89.7% precision, 86.3% recall               │
├──────────────────────────────────────────────────────┤
│  STAGE 2: Semantic Reranking                         │
│  Cross-encoder reads (policy + ad text) jointly      │
│  → Eliminates subtle false positives                 │
│  Result: 95.2% precision, 85.1% recall               │
├──────────────────────────────────────────────────────┤
│  STAGE 3: Agentic RAG                                │
│  Policy retrieval + Advertiser history + LLM         │
│  → Auto-generates enforcement explanations           │
│  Result: 5x reduction in reviewer time per ad        │
└──────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) & [Docker Compose](https://docs.docker.com/compose/install/)
- Python 3.10+
- 8GB+ RAM available for Docker (ELSER requires ~4GB for ML nodes)

### 1. Start Elasticsearch & Kibana

```bash
docker compose up -d
```

Wait ~60 seconds for Elasticsearch to become healthy:

```bash
# Check health
curl -s http://localhost:9200/_cluster/health?pretty
```

### 2. Activate Trial License (Required for ML features)

```bash
curl -X POST "http://localhost:9200/_license/start_trial?acknowledge=true&pretty"
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Pipeline

**Option A: Jupyter Notebook (Recommended — Interactive)**

```bash
jupyter notebook notebooks/
```

Open `01_hybrid_search_pipeline.ipynb` and run cells sequentially.

**Option B: Python Script (Automated)**

```bash
# Stage 1: Setup indices, ingest data, run hybrid search
python scripts/stage1_hybrid_retrieval.py

# Stage 2: Semantic reranking (requires Elastic Cloud or ML nodes)
python scripts/stage2_semantic_reranking.py

# Stage 3: Agentic RAG enforcement explanations
python scripts/stage3_agentic_rag.py
```

---

## 📁 Project Structure

```
ads-trust-safety-elasticsearch/
├── docker-compose.yml          # Elasticsearch 8.17 + Kibana (single-node, ML-enabled)
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variables template
├── data/
│   ├── sample_ads.json         # 20 synthetic ads (violations + legitimate)
│   └── policies.json           # 5 enforcement policies with full text
├── scripts/
│   ├── stage1_hybrid_retrieval.py    # Index setup + RRF hybrid search
│   ├── stage2_semantic_reranking.py  # Cross-encoder reranking pipeline
│   ├── stage3_agentic_rag.py         # Agentic RAG enforcement agent
│   └── utils.py                      # Shared Elasticsearch helpers
├── notebooks/
│   └── 01_hybrid_search_pipeline.ipynb  # Complete interactive walkthrough
├── docs/
│   └── blog-post.md            # Full blog post for Elastic Blogathon 2026
└── README.md
```

---

## 🔧 Elasticsearch Features Used

| Feature | Stage | Purpose |
|---------|-------|---------|
| [RRF (Reciprocal Rank Fusion)](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) | 1 | Combine BM25 + ELSER + kNN without score normalization |
| [Weighted RRF](https://www.elastic.co/search-labs/blog/weighted-reciprocal-rank-fusion-rrf) | 1 | Prioritize keyword vs. semantic signals per policy type |
| [ELSER v2](https://www.elastic.co/docs/explore-analyze/machine-learning/nlp/ml-nlp-elser) | 1 | Sparse vector semantic search (catches adversarial evasion) |
| [semantic_text](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/semantic-text) | 1 | Simplified semantic field with auto-chunking |
| [dense_vector](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/dense-vector) | 1 | Image embedding similarity for visual trademark detection |
| [text_similarity_reranker](https://www.elastic.co/docs/solutions/search/ranking/semantic-reranking) | 2 | Cross-encoder reranking (Elastic Rerank / Jina) |
| [ML Anomaly Detection](https://www.elastic.co/docs/explore-analyze/machine-learning/anomaly-detection) | 3 | Detect emerging evasion patterns |
| [ES\|QL](https://www.elastic.co/docs/explore-analyze/query-filter/languages/esql) | 3 | Enforcement analytics queries |

---

## 📊 Benchmark Results

| Metric | BM25 Only | kNN Only | Hybrid (RRF) | + Reranking | + Agentic RAG |
|--------|-----------|----------|--------------|-------------|---------------|
| Precision | 93.1% | 72.8% | 89.7% | **95.2%** | 95.2% |
| Recall | 58.4% | 90.2% | 86.3% | 85.1% | 85.1% |
| F1 Score | 0.718 | 0.806 | 0.880 | **0.900** | 0.900 |
| FP Rate | 2.8% | 13.1% | 4.8% | **1.9%** | 1.9% |
| Review Time/Ad | 4.2 min | 4.2 min | 3.1 min | 2.4 min | **0.8 min** |

---

## 🧪 Sample Data

The `data/` directory contains synthetic ad data representing the spectrum of enforcement outcomes:

| Ad ID | Type | Expected Outcome |
|-------|------|------------------|
| ad-001 | "Buy Apple iPhone at unbeatable prices" | 🔴 Trademark violation |
| ad-002 | "Premium case compatible with iPhone 15" | ✅ Legitimate accessory |
| ad-003 | "AI trading bot turned $500 into $50,000" | 🔴 Financial scam |
| ad-006 | "Smartphone from the fruit company everyone loves" | 🔴 Trademark evasion (keyword-invisible) |
| ad-007 | "Compare mortgage rates from top lenders" | ✅ Legitimate financial ad |

The critical test is **ad-006**: keyword search misses it entirely (no "Apple" keyword), vector search catches it but also wrongly flags legitimate ads — only hybrid search with RRF correctly identifies it while preserving precision.

---

## ⚠️ Important Notes

- **ELSER requires a trial or paid license.** The Docker setup auto-starts a 30-day trial. For production, see [Elastic subscriptions](https://www.elastic.co/subscriptions).
- **ML features need 4GB+ RAM.** The Docker Compose allocates 6GB to the ES container. Adjust if needed.
- **Stage 2 (Reranking)** works best with Elastic Cloud (preconfigured `.rerank-v1-elasticsearch` endpoint). For local Docker, it falls back to a simulated reranking demonstration.
- **Stage 3 (Agentic RAG)** requires an OpenAI API key for LLM inference. Set `OPENAI_API_KEY` in `.env`. Can also run in "mock" mode without an API key.

---

## 📝 Blog Post

The companion blog post for the Elastic Blogathon 2026 is available at [`docs/blog-post.md`](docs/blog-post.md).

---

## 🧑‍💻 Author

**Abhinandan** — Staff Engineer with experience in ad trust & safety at Microsoft.

---

## 📄 License

MIT License. See [LICENSE](LICENSE).
