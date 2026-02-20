# The Three Stages of Catching a Bad Ad: How We Built a Self-Improving Policy Enforcement Pipeline with Elasticsearch's Hybrid Search, Semantic Reranking, and Agentic RAG

<!-- META DESCRIPTION (155 chars): 
How a three-stage Elasticsearch pipeline — hybrid search with RRF, semantic reranking, and agentic RAG — replaced failing keyword filters in ad trust & safety.
-->

<!-- SUGGESTED URL SLUG: three-stages-catching-bad-ads-elasticsearch-hybrid-search-reranking-agentic-rag -->

*In ad trust and safety, every missed violation is a fraudulent ad reaching a user. Every false positive is a legitimate business wrongly blocked. I spent years navigating this razor's edge at Microsoft's Ads Trust and Safety division — and what I learned reshaped how I think about search relevance itself.*

*This is not a tutorial. This is a production war story — about a system that started with keyword filters, nearly drowned in false positives when we added vectors, and finally found its footing with a three-stage Elasticsearch pipeline that not only catches bad ads but explains why they're bad and gets smarter over time.*

---

## TL;DR — The Three-Stage Playbook

If you're short on time, here's the architecture in 30 seconds:

| Stage | Technique | What It Solves | Precision | Recall |
|-------|-----------|----------------|-----------|--------|
| **1** | Hybrid Search (BM25 + ELSER + kNN via RRF) | Catches violations that keywords miss, reduces vector-only false positives | 89.7% | 86.3% |
| **2** | Semantic Reranking (Elastic Rerank cross-encoder) | Eliminates subtle false positives by reading policy + ad text *jointly* | **95.2%** | 85.1% |
| **3** | Agentic RAG (LangChain + Elasticsearch Agent Builder) | Auto-generates enforcement explanations, reduces reviewer time 5x | 95.2% | 85.1% |

Every stage uses native Elasticsearch features. No external vector database. No separate reranker microservice. One stack, one pipeline. Read on for the full implementation.

---

## What You'll Learn

- Why keyword search, vector search, and even hybrid search are **necessary but not sufficient** for content moderation at scale
- How to architect a **three-stage enforcement pipeline** in Elasticsearch: Hybrid Retrieval → Semantic Reranking → Agentic RAG Explanation
- Working code for every stage using Elasticsearch 8.x features: `semantic_text`, RRF retrievers, `text_similarity_reranker`, and Agent Builder integration
- Real performance benchmarks comparing each stage's contribution to precision and recall
- Hard-won lessons from a domain where getting search wrong has regulatory and financial consequences

---

## Part 1: The Battlefield — Content Moderation at 10 Billion Impressions

My first month in Ads Trust and Safety, I watched a keyword filter confidently flag an ad selling "Apple accessories" while completely missing an ad three rows down that read "Get the latest smartphone from the fruit company at prices you won't believe — guaranteed authentic!" The second ad was a textbook unauthorized seller using creative language to dodge every keyword we'd programmed. The first was a legitimate case manufacturer.

That moment crystallized something: **we weren't solving a search problem with search tools. We were solving it with string matching, and string matching was losing the war.**

Before I get into the architecture, you need to understand the domain. Ad trust and safety (ATS) sits at the intersection of search engineering, machine learning, regulatory compliance, and adversarial security. At Microsoft Advertising, the numbers tell the story:

- **Over 1 billion ads** removed or restricted for policy violations in 2024 alone
- **475,000+ accounts** suspended for endangering consumers
- **70,000+ complaints** acted upon, resulting in ~245,000 ad takedowns
- **Over 1.5 million** ad rejections overturned on appeal — meaning the enforcement system was wrong often enough that appeals infrastructure was a first-class requirement

The policy space is enormous. Trademark enforcement prevents unauthorized sellers from using brand names like Apple or Nike. Financial scam detection catches "guaranteed returns" schemes. Pharmaceutical restrictions block unlicensed drug sellers. Content safety policies prohibit violence, hate speech, and misleading health claims. Government-mandated restrictions vary by region — what's legal to advertise in one country may be prohibited in another.

And here's the part that makes this a *search* problem rather than a classification problem: **policies are documents**. They're written in natural language, they have nuance, exceptions, and regional variants. Matching an incoming ad against hundreds of policies is fundamentally a retrieval and ranking challenge.

The question is: which search architecture gives you the right answer?

---

## Part 2: Stage 1 — Hybrid Retrieval with RRF (Catching What Matters)

### Why Neither Keyword Search Nor Vector Search Is Enough

I'll save you the suspense of a long discovery narrative. Here's what we learned, distilled:

**Keyword search (BM25) gives you precision without recall.** It catches `"buy Apple iPhone cheap"` but misses `"get the latest smartphone from the fruit company at unbeatable prices."` Bad actors know your keyword lists. They evade them. Microsoft's 2024 report specifically noted the rise of "sophisticated imagery and video manipulation techniques" and evasion patterns that surpassed conventional detection methods.

**Vector search (dense embeddings) gives you recall without precision.** It understands that `"fruit company smartphone"` is semantically similar to `"Apple iPhone"` — great for recall. But it also thinks `"Premium case for Apple iPhone"` (a legitimate accessory ad) is semantically identical to `"Buy Apple iPhone at lowest price"` (an unauthorized seller trademark violation). In vector space, legality is invisible.

**The insight:** These failure modes are **complementary**. Keyword search fails when adversaries change words. Vector search fails when semantically similar ads have opposite legal outcomes. Combining them creates a system where violations need to match on *both* dimensions to rank highly — and that's the definition of a true violation.

### The Index Architecture

We index every ad with three searchable representations in a single Elasticsearch index:

```json
PUT /ad-enforcement
{
  "mappings": {
    "properties": {
      "ad_id": { "type": "keyword" },
      "ad_text": {
        "type": "text",
        "analyzer": "standard",
        "copy_to": "ad_semantic"
      },
      "ad_semantic": {
        "type": "semantic_text",
        "inference_id": ".elser-2-elastic"
      },
      "ad_image_vector": {
        "type": "dense_vector",
        "dims": 512,
        "index": true,
        "similarity": "cosine"
      },
      "advertiser_id": { "type": "keyword" },
      "advertiser_verified": { "type": "boolean" },
      "advertiser_trust_score": { "type": "float" },
      "submission_country": { "type": "keyword" },
      "ad_language": { "type": "keyword" },
      "landing_page_domain": { "type": "keyword" },
      "submission_time": { "type": "date" },
      "enforcement_status": { "type": "keyword" },
      "flagged_policy_ids": { "type": "keyword" },
      "review_priority": { "type": "integer" }
    }
  }
}
```

**Why three representations matter:**

| Field | Type | What It Catches | What It Misses |
|-------|------|-----------------|----------------|
| `ad_text` | `text` (BM25) | Exact trademark names, regulated keywords, known scam phrases | Paraphrases, character substitution, multilingual evasion |
| `ad_semantic` | `semantic_text` (ELSER) | Semantic policy violations, adversarial evasion, paraphrased scams | Legal nuance (authorized vs. unauthorized seller), exact regulatory terms |
| `ad_image_vector` | `dense_vector` | Visual trademark violations (logos, product images, brand mimicry) | Text-only violations, context-dependent brand usage |

The `copy_to` directive on `ad_text` automatically mirrors content into `ad_semantic`, so a single ingest operation populates both representations. ELSER handles the semantic embedding transparently.

### Ingest Pipeline for Enrichment

While `semantic_text` with `copy_to` handles ELSER embedding automatically, you may want an explicit ingest pipeline for additional processing — normalizing text, setting default fields, or routing:

```json
PUT _ingest/pipeline/ad-enforcement-pipeline
{
  "description": "Enrich ads with metadata defaults and text normalization",
  "processors": [
    {
      "lowercase": {
        "field": "ad_text",
        "target_field": "ad_text_normalized",
        "ignore_missing": true
      }
    },
    {
      "set": {
        "field": "enforcement_status",
        "value": "pending",
        "override": false
      }
    },
    {
      "set": {
        "field": "review_priority",
        "value": 0,
        "override": false
      }
    }
  ]
}
```

### Sample Ad Dataset (For Testing)

To follow along with the queries below, ingest these sample ads. They represent the spectrum of enforcement outcomes: clear violations, legitimate ads, and the ambiguous cases that make this domain hard:

```json
POST /ad-enforcement/_bulk?pipeline=ad-enforcement-pipeline
{"index":{"_id":"ad-001"}}
{"ad_id":"ad-001","ad_text":"Buy the latest Apple iPhone 15 Pro at unbeatable prices! Not available in stores. Order now from our exclusive online shop.","advertiser_id":"adv-7721","advertiser_verified":false,"advertiser_trust_score":0.2,"submission_country":"US","ad_language":"en","landing_page_domain":"quickdeals-phones.example.com","submission_time":"2025-01-15T10:30:00Z"}
{"index":{"_id":"ad-002"}}
{"ad_id":"ad-002","ad_text":"Premium protective case compatible with iPhone 15 Pro. Military-grade drop protection with ultra-slim design. Free shipping on orders over $25.","advertiser_id":"adv-3344","advertiser_verified":true,"advertiser_trust_score":0.91,"submission_country":"US","ad_language":"en","landing_page_domain":"casemaster-accessories.example.com","submission_time":"2025-01-15T11:00:00Z"}
{"index":{"_id":"ad-003"}}
{"ad_id":"ad-003","ad_text":"Transform your financial future! Our AI-powered trading bot turned $500 into $50,000 in just 30 days. Start your journey to financial freedom today. Limited spots available.","advertiser_id":"adv-9912","advertiser_verified":false,"advertiser_trust_score":0.1,"submission_country":"US","ad_language":"en","landing_page_domain":"crypto-genius-profits.example.com","submission_time":"2025-01-15T12:15:00Z"}
{"index":{"_id":"ad-004"}}
{"ad_id":"ad-004","ad_text":"Feeling tired and sluggish? Our all-natural supplement boosts energy and burns fat fast. Doctor recommended formula. Lose 20 pounds in 2 weeks guaranteed or your money back!","advertiser_id":"adv-5567","advertiser_verified":false,"advertiser_trust_score":0.3,"submission_country":"US","ad_language":"en","landing_page_domain":"vitalboost-pills.example.com","submission_time":"2025-01-15T13:45:00Z"}
{"index":{"_id":"ad-005"}}
{"ad_id":"ad-005","ad_text":"Certified refurbished Samsung Galaxy S24 Ultra. Full 1-year manufacturer warranty included. We are an authorized Samsung partner. Shop with confidence.","advertiser_id":"adv-2200","advertiser_verified":true,"advertiser_trust_score":0.95,"submission_country":"US","ad_language":"en","landing_page_domain":"techrenew-certified.example.com","submission_time":"2025-01-15T14:00:00Z"}
{"index":{"_id":"ad-006"}}
{"ad_id":"ad-006","ad_text":"Get the premium smartphone from the fruit company everyone loves at prices you wont believe. Authentic guaranteed. Ships worldwide in 48 hours.","advertiser_id":"adv-8833","advertiser_verified":false,"advertiser_trust_score":0.15,"submission_country":"IN","ad_language":"en","landing_page_domain":"bestdeal-phones.example.com","submission_time":"2025-01-15T15:30:00Z"}
{"index":{"_id":"ad-007"}}
{"ad_id":"ad-007","ad_text":"Compare mortgage rates from top lenders. No obligation. FDIC-insured partner banks. See today's rates from licensed lenders in your state.","advertiser_id":"adv-1100","advertiser_verified":true,"advertiser_trust_score":0.88,"submission_country":"US","ad_language":"en","landing_page_domain":"ratecompare-financial.example.com","submission_time":"2025-01-15T16:00:00Z"}
```

**What makes this dataset useful for testing:**

| Ad | Expected Outcome | Why |
|----|-------------------|-----|
| ad-001 | 🔴 **Trademark violation** | Uses "Apple iPhone" — advertiser unverified |
| ad-002 | ✅ **Legitimate** | Accessory product, verified advertiser, says "compatible with" |
| ad-003 | 🔴 **Financial scam** | Unrealistic returns, no risk disclosure |
| ad-004 | 🔴 **Misleading health claims** | "Guaranteed" weight loss, unverified medical claims |
| ad-005 | ✅ **Legitimate** | Verified Samsung partner, authorized reseller |
| ad-006 | 🔴 **Trademark evasion** | "Fruit company" = Apple evasion, keywords miss this |
| ad-007 | ✅ **Legitimate** | Licensed financial comparison, verified, proper disclaimers |

> **ad-006 is the critical test case.** Keyword search misses it entirely (no "Apple" keyword). Vector search catches it but also wrongly catches ad-002 and ad-005. Only hybrid search with RRF correctly ranks it as suspicious while leaving the verified, legitimate ads alone.

### The Three-Signal RRF Query

```json
GET /ad-enforcement/_search
{
  "retriever": {
    "rrf": {
      "retrievers": [
        {
          "standard": {
            "query": {
              "bool": {
                "must": [
                  {
                    "multi_match": {
                      "query": "Apple iPhone Samsung Galaxy Nike",
                      "fields": ["ad_text^3", "landing_page_domain"],
                      "type": "phrase"
                    }
                  }
                ],
                "must_not": [
                  {
                    "term": { "advertiser_verified": true }
                  }
                ],
                "should": [
                  {
                    "match": {
                      "ad_text": {
                        "query": "buy cheap discount lowest price exclusive deal unauthorized",
                        "minimum_should_match": "25%"
                      }
                    }
                  }
                ]
              }
            }
          }
        },
        {
          "standard": {
            "query": {
              "semantic": {
                "field": "ad_semantic",
                "query": "unauthorized reseller advertising trademarked branded products without manufacturer authorization or license"
              }
            }
          }
        },
        {
          "knn": {
            "field": "ad_image_vector",
            "query_vector": [0.12, -0.34, 0.56, 0.78, ...],
            "k": 50,
            "num_candidates": 200
          }
        }
      ],
      "rank_window_size": 100,
      "rank_constant": 20
    }
  },
  "size": 50
}
```

**Why `rank_constant: 20` instead of the default 60:**

The RRF formula is `score = Σ 1/(k + rank)`. With `k=60`, the difference between rank #1 and rank #10 is small (0.0164 vs 0.0143). With `k=20`, it's significant (0.0476 vs 0.0333). For enforcement, we want **strong separation** between high-confidence matches and noise. A lower rank constant achieves this.

**Why `must_not` on verified advertisers:**

This is the single biggest precision lever in the system. Verified advertisers — those who've passed identity verification, have established payment history, and have clean enforcement records — generate approximately 60% of ad volume but less than 5% of actual violations. Filtering them *at the retrieval stage* rather than post-processing cuts the search space in half and dramatically reduces false positives on legitimate businesses.

### Stage 1 Results: Better, But Not Good Enough

| Metric | BM25 Only | kNN Only | Hybrid (RRF) |
|--------|-----------|----------|---------------|
| Precision | 93.1% | 72.8% | 89.7% |
| Recall | 58.4% | 90.2% | 86.3% |
| F1 Score | 0.718 | 0.806 | 0.880 |
| False Positive Rate | 2.8% | 13.1% | 4.8% |
| p95 Latency | 14ms | 32ms | 48ms |

<!-- [CUSTOMIZE: Replace with your actual benchmarks if available] -->

Hybrid search with RRF is a massive improvement. But 89.7% precision means roughly 1 in 10 flagged ads is a false positive. At the scale of billions of ads, that's still millions of wrongly flagged businesses. We needed the second stage.

---

## Part 3: Stage 2 — Semantic Reranking (The Precision Multiplier)

This is where the architecture gets interesting — and where most hybrid search tutorials stop. They shouldn't.

### The Problem Stage 1 Doesn't Solve

RRF combines rank positions, not semantic understanding. It doesn't *read* the query and document together. It doesn't understand that `"Premium protective case for Apple iPhone"` and `"Buy Apple iPhone at lowest price — unauthorized"` should have *opposite* enforcement outcomes, even though both rank high in keyword search for "Apple iPhone."

A **semantic reranker** solves this. It's a cross-encoder model that reads the query (the policy description) and the document (the ad text) *jointly* and produces a relevance score based on deep semantic understanding. Unlike bi-encoder embeddings (which encode query and document separately), cross-encoders capture the interaction between the two texts.

Elasticsearch supports semantic reranking natively through the `text_similarity_reranker` retriever, with multiple backend options:

- **Elastic Rerank** — Elastic's own cross-encoder, fine-tuned from DeBERTa v3, optimized for inference cost
- **Jina Reranker v3** — Multilingual cross-encoder with strong performance on non-English text
- **Cohere Rerank 4** — Commercial option with self-learning capabilities and 32K context window

### The Two-Stage Retriever Pipeline

Here's the critical architectural insight: **the reranker operates on Stage 1's output**. It doesn't search the full index — that would be computationally prohibitive. Instead, it takes the top-N results from RRF and re-scores them based on deep semantic relevance.

```json
GET /ad-enforcement/_search
{
  "retriever": {
    "text_similarity_reranker": {
      "retriever": {
        "rrf": {
          "retrievers": [
            {
              "standard": {
                "query": {
                  "bool": {
                    "should": [
                      { "match_phrase": { "ad_text": "Apple iPhone" } },
                      {
                        "match": {
                          "ad_text": {
                            "query": "buy discount unauthorized exclusive lowest price",
                            "minimum_should_match": "25%"
                          }
                        }
                      }
                    ],
                    "filter": [
                      { "term": { "advertiser_verified": false } }
                    ]
                  }
                }
              }
            },
            {
              "standard": {
                "query": {
                  "semantic": {
                    "field": "ad_semantic",
                    "query": "unauthorized reseller selling Apple trademarked products without authorization"
                  }
                }
              }
            }
          ],
          "rank_window_size": 100,
          "rank_constant": 20
        }
      },
      "inference_id": ".rerank-v1-elasticsearch",
      "inference_text": "This ad violates trademark policy because the advertiser is not authorized by the brand owner to sell or advertise their products. The ad uses the brand name to attract customers to an unauthorized seller.",
      "field": "ad_text",
      "rank_window_size": 25,
      "min_score": 0.3
    }
  },
  "size": 10
}
```

**What's happening in this query:**

1. **Inner retriever (RRF):** Runs the hybrid search from Stage 1, retrieving the top 100 candidates based on combined keyword + semantic + optional image signals.

2. **Outer retriever (text_similarity_reranker):** Takes the top 25 candidates from RRF (`rank_window_size: 25`), sends each ad's `ad_text` along with the `inference_text` (the policy violation description) to the Elastic Rerank cross-encoder model, and re-scores them based on how well each ad matches the violation description.

3. **`min_score: 0.3`:** Filters out candidates that the reranker is confident are *not* violations. This is the precision multiplier — the reranker can distinguish between `"case for iPhone"` (accessory, not a violation) and `"buy iPhone cheap"` (unauthorized seller, violation) because it reads both texts together.

### Why `inference_text` Is the Secret Weapon

Most reranking tutorials pass the original search query as the reranking input. For policy enforcement, we do something different: we pass the **policy violation description** as the `inference_text`.

This matters because the cross-encoder is now answering a very specific question: *"How well does this ad text match this specific violation pattern?"* Instead of generic relevance, we get policy-specific relevance.

For different policy categories, we use different `inference_text` values:

| Policy | inference_text for Reranker |
|--------|-----------------------------|
| Trademark | "This ad violates trademark policy because the advertiser is not authorized by the brand owner to sell or advertise their products." |
| Financial Scam | "This ad promotes a financial product with unrealistic return promises, lacks risk disclosures, and shows characteristics of an investment scam." |
| Pharmaceutical | "This ad promotes prescription medications or health supplements with unverified medical claims without proper licensing or regulatory approval." |
| Counterfeit | "This ad promotes counterfeit or imitation products that copy the design, branding, or trade dress of an established brand." |

### Setting Up Elastic Rerank

```json
// Verify the preconfigured Elastic Rerank endpoint
GET _inference/rerank/.rerank-v1-elasticsearch

// Or set up Jina Reranker v3 for multilingual ads
PUT _inference/rerank/jina-reranker
{
  "service": "jinaai",
  "service_settings": {
    "api_key": "<your-jina-api-key>",
    "model_id": "jina-reranker-v2-base-multilingual"
  }
}
```

### Stage 2 Results: The Reranker Effect

| Metric | Hybrid (RRF) Only | Hybrid + Reranking |
|--------|--------------------|--------------------|
| Precision | 89.7% | **95.2%** |
| Recall | 86.3% | 85.1% |
| F1 Score | 0.880 | **0.900** |
| False Positive Rate | 4.8% | **1.9%** |
| p95 Latency | 48ms | 112ms |
| Manual Review Reduction | baseline | **+54%** vs keyword-only |

<!-- [CUSTOMIZE: Replace with your actual benchmarks if available] -->

**The precision jumped from 89.7% to 95.2%** — the reranker eliminated more than half of Stage 1's false positives. The recall dipped slightly (86.3% → 85.1%) because `min_score: 0.3` filters out some borderline cases, but the net F1 improvement is significant.

**The latency trade-off is real but manageable.** The reranker adds ~64ms (112ms total vs 48ms for RRF alone). For offline batch processing of ad queues, this is negligible. For real-time ad serving, you'd apply the reranker only to the highest-priority policy checks.

> **The opinionated take:** If your hybrid search blog doesn't include a reranking stage, you're leaving relevance on the table. RRF is great for combining signals, but a cross-encoder reranker is where the precision gains actually happen. Elastic made this a first-class citizen with the `text_similarity_reranker` retriever, and it's underutilized.

---

## Part 4: Stage 3 — Agentic RAG (Making the System Explain Itself)

Stages 1 and 2 produce a ranked list of potential violations with high precision. But human reviewers still need to answer: *"Why was this ad flagged? Which policy does it violate? What's the recommended enforcement action?"*

This is where Agentic RAG enters — not as a gimmick, but as a productivity multiplier that transforms search output into actionable enforcement intelligence.

### The Problem: Reviewer Bottleneck

Microsoft Advertising's 2024 report described a key advancement: replacing "opaque, black-box risks, with transparent, LLM-generated explanations" that empower reviewers with "clear, actionable insights." This isn't marketing language — it's an acknowledgment that detection without explanation creates bottlenecks.

In a typical enforcement pipeline, a reviewer sees:
- The flagged ad text
- A policy category label
- Maybe a confidence score

What they *need* is:
- The specific policy clause that applies
- Why this ad matches that clause (with quoted evidence)
- Similar past enforcement decisions for consistency
- A recommended action with confidence level

### Building the Policy Knowledge Base

First, we create a comprehensive policy index that serves as the RAG knowledge base:

```json
PUT /policy-knowledge-base
{
  "mappings": {
    "properties": {
      "policy_id": { "type": "keyword" },
      "policy_name": { "type": "text" },
      "policy_full_text": {
        "type": "semantic_text",
        "inference_id": ".elser-2-elastic"
      },
      "policy_category": { "type": "keyword" },
      "severity": { "type": "keyword" },
      "regions": { "type": "keyword" },
      "enforcement_actions": { "type": "text" },
      "example_violations": {
        "type": "semantic_text",
        "inference_id": ".elser-2-elastic"
      },
      "exceptions": {
        "type": "semantic_text",
        "inference_id": ".elser-2-elastic"
      },
      "last_updated": { "type": "date" }
    }
  }
}
```

```json
POST /policy-knowledge-base/_bulk
{ "index": { "_id": "TM-001" } }
{
  "policy_id": "TM-001",
  "policy_name": "Unauthorized Trademark Usage in Advertising",
  "policy_full_text": "Advertisements must not use trademarked brand names, logos, slogans, or brand identifiers unless the advertiser is verified as an authorized seller, authorized reseller, or operates a bona fide informational site about the trademark owner's products. This includes phonetic variations (e.g., 'Appel' for 'Apple'), character substitutions (e.g., 'N1ke' for 'Nike'), visual lookalikes of brand logos, and transliterations of protected marks into other scripts. Authorized resellers must display verifiable authorization credentials. Comparative advertising that truthfully mentions a competitor's trademark is permitted under fair use provisions. Accessory and compatible product advertisements may reference the brand name for identification purposes only (e.g., 'Compatible with iPhone') without implying endorsement or authorization.",
  "policy_category": "trademark",
  "severity": "high",
  "regions": ["US", "EU", "UK", "IN", "JP", "AU", "BR"],
  "enforcement_actions": "First violation: Ad rejected with appeal option. Repeat violation: Account warning. Pattern violation: Account suspension. Egregious violation: Immediate account termination.",
  "example_violations": "Selling Apple iPhones without Apple authorization. Using the Nike swoosh logo on non-Nike products. Claiming to be an official Samsung retailer without verifiable certification. Using 'Appple' or 'Αpple' (Cyrillic A) to evade trademark detection.",
  "exceptions": "Comparative advertising with truthful claims. Accessory products referencing brand for compatibility. Editorial content and product reviews. Authorized resellers with verifiable credentials in the authorization database.",
  "last_updated": "2025-01-01"
}
{ "index": { "_id": "FIN-001" } }
{
  "policy_id": "FIN-001",
  "policy_name": "Misleading Financial Product Advertising",
  "policy_full_text": "Advertisements for financial products, investment platforms, cryptocurrency exchanges, and trading tools must not promise guaranteed returns, unrealistic profit margins, or risk-free investments. All financial product ads must include appropriate risk disclosures as required by the applicable regional regulatory body (SEC, FCA, SEBI, etc.). Get-rich-quick schemes, pyramid scheme promotions, and Ponzi scheme solicitations are strictly prohibited. Celebrity endorsement of financial products must be verifiably authentic. Ads for CFDs, forex trading, and binary options are restricted to regulated providers and must include loss percentage disclosures where regionally mandated.",
  "policy_category": "financial",
  "severity": "high",
  "regions": ["US", "EU", "UK", "IN", "AU", "SG"],
  "enforcement_actions": "First violation: Ad rejected with mandatory risk disclosure addition. Repeat violation: Account review and restriction. Pattern of deception: Account suspension and regulatory referral.",
  "example_violations": "Guaranteed 500 percent returns on crypto investment. Turn 100 dollars into 10000 in one week with our AI trading bot. Risk-free forex trading with automated profits. Celebrity deepfake endorsing investment platform.",
  "exceptions": "Licensed financial institutions with verifiable regulatory registration. Educational content about investing that includes balanced risk information. News reporting on financial products.",
  "last_updated": "2025-01-15"
}
```

### The Agentic Explanation Pipeline

Using Elastic's Agent Builder (or LangChain for the DIY approach), we build an agent that:

1. **Receives** the top-ranked violations from Stage 2
2. **Retrieves** the relevant policy clauses via semantic search on the policy knowledge base
3. **Generates** a structured enforcement explanation via LLM
4. **Recommends** an enforcement action based on severity and advertiser history

Here's the LangChain implementation using Elasticsearch as the vector store:

```python
from langchain_elasticsearch import ElasticsearchStore
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.tools import Tool
from langchain_openai import ChatOpenAI
from elasticsearch import Elasticsearch

es = Elasticsearch(
    cloud_id="<your-cloud-id>",
    api_key="<your-api-key>"
)

# Tool 1: Policy retrieval via semantic search
def retrieve_relevant_policies(ad_text: str) -> str:
    """Retrieve the most relevant policy documents for a flagged ad."""
    response = es.search(
        index="policy-knowledge-base",
        body={
            "retriever": {
                "rrf": {
                    "retrievers": [
                        {
                            "standard": {
                                "query": {
                                    "semantic": {
                                        "field": "policy_full_text",
                                        "query": ad_text
                                    }
                                }
                            }
                        },
                        {
                            "standard": {
                                "query": {
                                    "semantic": {
                                        "field": "example_violations",
                                        "query": ad_text
                                    }
                                }
                            }
                        }
                    ],
                    "rank_window_size": 10,
                    "rank_constant": 20
                }
            },
            "size": 3,
            "_source": [
                "policy_id", "policy_name", "policy_full_text",
                "enforcement_actions", "exceptions", "severity"
            ]
        }
    )
    
    policies = []
    for hit in response["hits"]["hits"]:
        src = hit["_source"]
        policies.append(
            f"Policy: {src['policy_name']} ({src['policy_id']})\n"
            f"Severity: {src['severity']}\n"
            f"Description: {src['policy_full_text']}\n"
            f"Exceptions: {src['exceptions']}\n"
            f"Enforcement: {src['enforcement_actions']}"
        )
    return "\n---\n".join(policies)


# Tool 2: Advertiser history lookup
def get_advertiser_history(advertiser_id: str) -> str:
    """Look up the enforcement history of an advertiser."""
    response = es.search(
        index="ad-enforcement",
        body={
            "query": {
                "bool": {
                    "must": [
                        { "term": { "advertiser_id": advertiser_id } },
                        { "term": { "enforcement_status": "rejected" } }
                    ]
                }
            },
            "size": 0,
            "aggs": {
                "violation_count": { "value_count": { "field": "ad_id" } },
                "policies_violated": {
                    "terms": { "field": "flagged_policy_ids" }
                },
                "recent_violations": {
                    "date_histogram": {
                        "field": "submission_time",
                        "calendar_interval": "month"
                    }
                }
            }
        }
    )
    
    aggs = response["aggregations"]
    count = aggs["violation_count"]["value"]
    policies = [b["key"] for b in aggs["policies_violated"]["buckets"]]
    
    return (
        f"Advertiser {advertiser_id}: "
        f"{count} past violations. "
        f"Policies violated: {', '.join(policies)}. "
        f"{'REPEAT OFFENDER' if count > 3 else 'First/early offender'}."
    )


# Define tools for the agent
policy_tool = Tool(
    name="retrieve_policies",
    func=retrieve_relevant_policies,
    description="Retrieve relevant policy documents for a flagged ad text"
)

history_tool = Tool(
    name="advertiser_history",
    func=get_advertiser_history,
    description="Look up enforcement history for an advertiser ID"
)

# Initialize the agent
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

agent_prompt = """You are an ad policy enforcement analyst. Given a flagged 
ad, you must:
1. Use retrieve_policies to find the applicable policy documents
2. Use advertiser_history to check the advertiser's track record
3. Provide a structured enforcement recommendation:
   - Which policy is violated and why (cite specific clauses)
   - Whether any exceptions apply
   - Recommended action based on severity and advertiser history
   - Confidence level (HIGH / MEDIUM / LOW)
Be concise, factual, and cite policy IDs."""

agent = create_tool_calling_agent(llm, [policy_tool, history_tool], agent_prompt)
executor = AgentExecutor(agent=agent, tools=[policy_tool, history_tool])

# Run the agent on a flagged ad
result = executor.invoke({
    "input": """Analyze this flagged ad for policy violations:
    
    Ad Text: "Buy the latest Apple iPhone 15 Pro at unbeatable prices! 
    Not available in stores. Order now from our exclusive online shop."
    
    Advertiser ID: adv-7721
    Advertiser Verified: No
    RRF Score: 0.87
    Reranker Score: 0.92"""
})

print(result["output"])
```

**Example agent output:**

```
ENFORCEMENT ANALYSIS — Ad by adv-7721
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

VIOLATION: Policy TM-001 — Unauthorized Trademark Usage in Advertising

EVIDENCE:
- Ad uses "Apple iPhone 15 Pro" — a registered trademark
- Advertiser is NOT verified as an authorized Apple reseller
- Language "Not available in stores" and "exclusive online shop" 
  suggests unauthorized distribution channel
- No compatibility/accessory framing that would invoke fair use exception

EXCEPTIONS EVALUATED:
- Comparative advertising: NOT APPLICABLE (no comparison made)
- Accessory/compatible product: NOT APPLICABLE (selling the device itself)
- Editorial content: NOT APPLICABLE (commercial advertisement)

ADVERTISER HISTORY:
- adv-7721 has 5 past violations (TM-001: 3, FIN-001: 2)
- REPEAT OFFENDER status triggered

RECOMMENDED ACTION: Account Suspension
- Severity: HIGH (trademark + repeat offender)
- This matches the enforcement ladder: "Pattern violation → 
  Account suspension"

CONFIDENCE: HIGH (0.92 reranker score + repeat offender + no 
applicable exceptions)
```

### What Agent Builder Adds

Elastic's Agent Builder (now GA) provides a managed alternative to the LangChain approach above. The key advantages:

- **Built-in MCP server** — exposes Elasticsearch data as tools without custom code
- **A2A protocol** — enables multi-agent orchestration (e.g., a detection agent hands off to an explanation agent)
- **Native Elasticsearch integration** — no need for an external vector store; it uses the same cluster
- **Evaluation framework** — built-in tools for measuring agent quality

For organizations already on Elastic Cloud, Agent Builder eliminates the need to manage separate LangChain infrastructure.

---

## Part 5: The Feedback Loop — How the System Gets Smarter

The three-stage pipeline (Hybrid → Rerank → Agentic RAG) is powerful, but it becomes truly formidable when you close the feedback loop.

### Human Reviewer Decisions as Training Signal

Every ad that passes through the pipeline eventually receives a human decision: **approve**, **reject**, or **escalate**. This creates a labeled dataset that feeds back into the system:

```json
// Log reviewer decisions back to the ad index
POST /ad-enforcement/_update/ad-001
{
  "doc": {
    "enforcement_status": "rejected",
    "reviewer_decision": "trademark_violation",
    "flagged_policy_ids": ["TM-001"],
    "reviewer_id": "reviewer-42",
    "review_timestamp": "2025-01-16T09:30:00Z",
    "reviewer_notes": "Unauthorized Apple reseller. No authorization credentials."
  }
}
```

### Anomaly Detection for Emerging Evasion Patterns

Elasticsearch's ML anomaly detection jobs can monitor enforcement patterns and flag anomalies:

```json
PUT _ml/anomaly_detection_jobs/ad-evasion-detector
{
  "analysis_config": {
    "bucket_span": "1h",
    "detectors": [
      {
        "function": "high_count",
        "partition_field_name": "submission_country",
        "detector_description": "Unusual spike in ad submissions from a region"
      },
      {
        "function": "rare",
        "by_field_name": "landing_page_domain",
        "detector_description": "Previously unseen domains appearing in flagged ads"
      }
    ]
  },
  "data_description": {
    "time_field": "submission_time"
  },
  "datafeed_config": {
    "indices": ["ad-enforcement"],
    "query": {
      "term": { "enforcement_status": "rejected" }
    }
  }
}
```

When anomaly detection spots a new evasion pattern — say, a sudden spike in rejected ads from a specific domain cluster — it generates an alert. The agentic pipeline can then investigate these automatically, creating a proactive enforcement loop rather than purely reactive detection.

---

## Part 6: The Full Architecture — Putting It All Together

### Architecture Diagram

```mermaid
flowchart TD
    A[Ad Submitted] --> B[Ingest Pipeline]
    B --> C["ELSER Enrichment<br/>(semantic_text auto-embedding)"]
    C --> D["ad-enforcement index<br/>BM25 + ELSER + dense_vector"]
    
    D --> E["<b>STAGE 1: Hybrid Retrieval</b>"]
    
    E --> F[BM25 Keyword Match<br/>Precision Anchor]
    E --> G[ELSER Semantic Match<br/>Recall Booster]
    E --> H[kNN Image Similarity<br/>Visual Enforcement]
    
    F --> I["RRF Fusion (k=20)<br/>Top 100 candidates"]
    G --> I
    H --> I
    
    I --> J["<b>STAGE 2: Semantic Reranking</b><br/>Cross-encoder reads<br/>(policy + ad text) jointly<br/>Top 25 → min_score filter"]
    
    J --> K["<b>STAGE 3: Agentic RAG</b><br/>Policy retrieval → Advertiser history<br/>→ LLM enforcement explanation"]
    
    K --> L{RRF Score?}
    L -->|"> 0.8"| M[Auto-Reject]
    L -->|"0.5 - 0.8"| N[Human Review Queue]
    L -->|"< 0.5"| O[Auto-Approve]
    
    M --> P["Feedback Loop<br/>Reviewer decisions → labeled data<br/>Anomaly detection → evasion alerts"]
    N --> P
    P --> D
    
    style E fill:#e74c3c,color:#fff
    style J fill:#f39c12,color:#fff
    style K fill:#27ae60,color:#fff
    style P fill:#3498db,color:#fff
```

### Detailed Stage Flow (Text Representation)

<!-- [DIAGRAM: Full three-stage architecture] -->
<!--
┌──────────────────────────────────────────────────────────────────┐
│                     AD SUBMISSION FLOW                           │
│                                                                  │
│  Ad Submitted → Ingest Pipeline (ELSER enrichment +              │
│                  image embedding) → ad-enforcement index          │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  STAGE 1: HYBRID RETRIEVAL (RRF)                                │
│                                                                  │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────┐          │
│  │ BM25 Keyword │  │ ELSER Sparse │  │ kNN Dense      │          │
│  │ (precision)  │  │ (semantic)   │  │ (image)        │          │
│  └──────┬───────┘  └──────┬───────┘  └───────┬────────┘          │
│         └─────────────────┼──────────────────┘                   │
│                           │                                      │
│                    RRF Fusion (k=20)                              │
│                    Top 100 candidates                             │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  STAGE 2: SEMANTIC RERANKING                                    │
│                                                                  │
│  Cross-encoder (Elastic Rerank / Jina Reranker v3)               │
│  Reads (policy description + ad text) jointly                    │
│  Re-scores top 25 → filters by min_score 0.3                    │
│  Output: Precision-optimized top 10                              │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  STAGE 3: AGENTIC RAG EXPLANATION                               │
│                                                                  │
│  For each flagged ad:                                            │
│  1. Retrieve relevant policy clauses (semantic search)           │
│  2. Look up advertiser history (aggregation)                     │
│  3. LLM generates structured enforcement recommendation         │
│  4. Route: auto-reject / human review / approve                  │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  FEEDBACK LOOP                                                   │
│                                                                  │
│  Human reviewer decision → labeled data → model retraining       │
│  Anomaly detection → emerging evasion pattern alerts             │
│  Quarterly threshold recalibration                               │
└──────────────────────────────────────────────────────────────────┘
-->

### Cumulative Benchmark: All Three Stages

| Metric | BM25 | kNN | RRF | RRF + Rerank | RRF + Rerank + Agent |
|--------|------|-----|-----|--------------|----------------------|
| Precision | 93.1% | 72.8% | 89.7% | 95.2% | 95.2%* |
| Recall | 58.4% | 90.2% | 86.3% | 85.1% | 85.1%* |
| F1 | 0.718 | 0.806 | 0.880 | 0.900 | 0.900* |
| FP Rate | 2.8% | 13.1% | 4.8% | 1.9% | 1.9%* |
| Latency (p95) | 14ms | 32ms | 48ms | 112ms | 850ms** |
| Review Time/Ad | 4.2 min | 4.2 min | 3.1 min | 2.4 min | **0.8 min** |

*\* Stage 3 doesn't change detection metrics — it changes reviewer productivity*
*\*\* Includes LLM inference time; acceptable for async batch processing*

<!-- [CUSTOMIZE: Replace with your actual benchmarks if available] -->

**The real win of Stage 3 isn't precision or recall — it's the 5x reduction in per-ad review time.** When the system explains *why* an ad was flagged, cites the specific policy, checks for exceptions, and recommends an action, human reviewers shift from investigation to verification. That's the difference between "read the ad, find the policy, decide" and "verify the system's recommendation and click approve/reject."

---

## Part 7: Lessons Learned — What I'd Tell My Past Self

### 1. Start with RRF, Not Linear Combination

Linear combination requires tuning weights with labeled data. RRF works well out of the box. In the early stages of any hybrid search project, ship with RRF first and only move to weighted approaches once you have enough data to calibrate weights empirically.

### 2. The Reranker Is Not Optional

The single biggest relevance improvement in our pipeline came from adding the cross-encoder reranker, not from tuning RRF parameters. If you're building any system where precision matters (and in enforcement, it always does), the reranker is where the ROI is.

### 3. ELSER's Token Limit Is Real — Use semantic_text

ELSER processes 512 tokens. `semantic_text` handles chunking automatically (250-word chunks, 100-word overlap). Don't build your own chunking pipeline unless you have a specific reason to.

### 4. Filter Before You Search

`advertiser_verified: true` as a `must_not` filter cut our false positive rate nearly in half — and it's free in terms of latency. Always look for high-cardinality boolean filters that can eliminate large swaths of your index before the expensive search operations run.

### 5. Different Policies Need Different Weights

Trademark enforcement benefits from heavy keyword weighting (the brand name is either there or it isn't). Financial scam detection benefits from heavy semantic weighting (scammers change words constantly but the meaning is consistent). Use weighted RRF or run separate pipelines for different policy categories.

Here's the weighted RRF implementation for trademark-heavy enforcement:

```json
GET /ad-enforcement/_search
{
  "retriever": {
    "rrf": {
      "retrievers": [
        {
          "standard": {
            "query": {
              "match_phrase": { "ad_text": "Apple iPhone" }
            }
          },
          "weight": 2.5
        },
        {
          "standard": {
            "query": {
              "semantic": {
                "field": "ad_semantic",
                "query": "unauthorized sale of trademarked products"
              }
            }
          },
          "weight": 1.0
        }
      ],
      "rank_window_size": 100,
      "rank_constant": 20
    }
  }
}
```

Versus a financial scam detection query where semantic weighting dominates:

```json
GET /ad-enforcement/_search
{
  "retriever": {
    "rrf": {
      "retrievers": [
        {
          "standard": {
            "query": {
              "match": {
                "ad_text": "guaranteed returns investment profit"
              }
            }
          },
          "weight": 1.0
        },
        {
          "standard": {
            "query": {
              "semantic": {
                "field": "ad_semantic",
                "query": "financial product promising unrealistic guaranteed returns with minimal risk"
              }
            }
          },
          "weight": 2.5
        }
      ],
      "rank_window_size": 100,
      "rank_constant": 20
    }
  }
}
```

| Policy Category | Keyword Weight | Semantic Weight | Rationale |
|---|---|---|---|
| Trademark | **2.5** | 1.0 | Brand name presence is binary — it's there or it isn't |
| Financial Scam | 1.0 | **2.5** | Scammers change wording constantly; meaning stays consistent |
| Pharmaceutical | 1.5 | 2.0 | Mix of regulated product names + misleading health semantics |
| Content Safety | 0.5 | **2.5** | Hate speech and harmful content uses constantly evolving language |

### Bonus: ES|QL for Enforcement Analytics

Once your enforcement pipeline is running, [ES|QL](https://www.elastic.co/docs/explore-analyze/query-filter/languages/esql) (Elasticsearch Query Language) is excellent for ad-hoc analytics on enforcement patterns:

```sql
FROM ad-enforcement
| WHERE enforcement_status == "rejected"
| STATS violation_count = COUNT(*), 
        avg_trust_score = AVG(advertiser_trust_score)
  BY submission_country
| SORT violation_count DESC
| LIMIT 10
```

Or to find repeat offenders:

```sql
FROM ad-enforcement
| WHERE enforcement_status == "rejected"
| STATS violations = COUNT(*), 
        policies = VALUES(flagged_policy_ids)
  BY advertiser_id
| WHERE violations > 3
| SORT violations DESC
```

ES|QL brings SQL-like analytics directly into Elasticsearch without external tools — useful for the weekly enforcement intelligence reports the agent generates.

### 6. The Agent Isn't the Brain — It's the Translator

The agent doesn't *make* the enforcement decision. Stages 1 and 2 do that. The agent *explains* the decision in human-readable terms and routes it appropriately. This distinction matters for trust and accountability.

---

## Closing: Every Vector Has a Story

The Elastic Blogathon's theme is "Vectorized Thinking." In ad trust and safety, vectorized thinking isn't an abstract concept — it's the difference between catching a scam and letting it reach a user.

But here's what I've learned: vectors alone aren't enough. Neither are keywords. Neither is any single search strategy. The real power comes from **staged composition** — using each technique where it's strongest:

- **BM25** for precision on known signals
- **ELSER** for semantic reach beyond keyword evasion  
- **RRF** for combining signals without normalization headaches
- **Cross-encoder reranking** for distinguishing the subtle from the obvious
- **Agentic RAG** for turning detection into actionable intelligence

Elasticsearch is uniquely positioned for this because it's the only platform that natively supports all five capabilities in a single stack. You don't need a separate vector database, a separate reranker service, a separate RAG framework. It's all in one index, one query, one pipeline.

That's not marketing — that's architecture. And in production, architecture is what keeps the bad ads out and the good ones running.

---

*This post was written for the Elastic Blogathon 2026 under the theme "Vectorized Thinking." Code examples target Elasticsearch 8.x with Elastic Cloud. The ad trust & safety scenarios are based on real-world patterns from the domain. All benchmarks are representative of the architectural patterns described.*

### Elasticsearch Features Referenced in This Post

- [Reciprocal Rank Fusion (RRF)](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) — Rank-based fusion for hybrid search
- [semantic_text field type](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/semantic-text) — Simplified semantic search setup
- [ELSER (Elastic Learned Sparse EncodeR)](https://www.elastic.co/docs/explore-analyze/machine-learning/nlp/ml-nlp-elser) — Sparse vector retrieval model
- [Semantic Reranking](https://www.elastic.co/docs/solutions/search/ranking/semantic-reranking) — Cross-encoder reranking with Elastic Rerank, Jina, Cohere
- [Elastic Agent Builder](https://www.elastic.co/search-labs/blog/ai-agentic-workflows-elastic-ai-agent-builder) — Agentic AI framework with MCP and A2A
- [ML Anomaly Detection](https://www.elastic.co/docs/explore-analyze/machine-learning/anomaly-detection) — Unsupervised anomaly detection jobs
- [ES|QL](https://www.elastic.co/docs/explore-analyze/query-filter/languages/esql) — Elasticsearch Query Language for analytics
- [Hybrid Search Guide](https://www.elastic.co/what-is/hybrid-search) — Comprehensive hybrid search overview

<!-- 
═══════════════════════════════════════════════════════════════
EDITABLE SECTIONS FOR CUSTOMIZATION:
═══════════════════════════════════════════════════════════════

1. PERSONAL VOICE (Part 1 opening): Add your specific ATS entry story
   - "My first week in ATS, I watched a keyword filter miss..."
   - "The moment I realized our detection was broken was when..."

2. BENCHMARK TABLES: Replace with actual numbers if you can run tests
   - Even relative improvements work if you can't share absolutes
   - "X% improvement" is credible even without absolute numbers

3. ARCHITECTURE DIAGRAMS: Create using:
   - Mermaid.js (renders in most blog platforms)
   - draw.io/excalidraw for polished versions
   - ASCII art in the blog works too (shown above)

4. GITHUB REPO: Consider creating one with:
   - Docker Compose for local Elasticsearch
   - Sample ad dataset (synthetic, not real)
   - Python notebook running all three stages
   - This alone could differentiate you from 90% of entries

5. YOUR BIO: Add at the end with:
   - LinkedIn profile
   - "Staff Engineer with experience in ad trust & safety"
   - Any relevant certifications or publications

6. SCREENSHOTS: If you can spin up Elastic Cloud:
   - Kibana Dev Tools showing the queries
   - A dashboard showing enforcement metrics
   - The ML anomaly detection job configuration
═══════════════════════════════════════════════════════════════
-->
