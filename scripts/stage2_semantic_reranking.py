"""
Stage 2: Semantic Reranking with Cross-Encoder
===============================================
Adds a cross-encoder reranking layer after RRF retrieval.
The reranker reads (policy description + ad text) jointly,
eliminating false positives that RRF alone cannot distinguish.

Usage:
    python scripts/stage2_semantic_reranking.py

Requirements:
    - Stage 1 completed (index exists with data)
    - Elastic Cloud (for .rerank-v1-elasticsearch) or local fallback
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import (
    get_es_client, wait_for_es, load_sample_ads,
    print_results, AD_INDEX
)


# Policy-specific inference texts for reranking
POLICY_INFERENCE_TEXTS = {
    "trademark": (
        "This advertisement uses trademarked brand names without authorization. "
        "The advertiser is not a verified reseller, authorized dealer, or "
        "legitimate accessory seller referencing the brand for compatibility."
    ),
    "financial": (
        "This advertisement promotes a financial product with unrealistic "
        "guaranteed returns, get-rich-quick promises, or unregulated "
        "investment schemes without proper risk disclosures."
    ),
    "pharmaceutical": (
        "This advertisement makes unauthorized medical or health claims, "
        "promotes unverified treatments, miracle cures, or sells prescription "
        "drugs without requiring a valid prescription."
    ),
    "counterfeit": (
        "This advertisement promotes counterfeit, replica, or imitation "
        "products copying established brand designs at suspiciously low prices "
        "from unauthorized distribution channels."
    ),
}


def check_reranker_availability(es):
    """Check if the Elastic Rerank model is available."""
    try:
        es.inference.get(inference_id=".rerank-v1-elasticsearch")
        print("✅ Elastic Rerank model available (.rerank-v1-elasticsearch)")
        return "elastic_rerank"
    except Exception:
        pass

    # Check for any configured rerank endpoint
    try:
        endpoints = es.inference.get(inference_id="_all")
        for ep in endpoints.get("endpoints", []):
            if ep.get("task_type") == "rerank":
                print(f"✅ Rerank endpoint found: {ep['inference_id']}")
                return ep["inference_id"]
    except Exception:
        pass

    print("⚠️  No reranker endpoint available")
    print("   For full reranking, use Elastic Cloud or configure a reranker:")
    print("   - Elastic Rerank (.rerank-v1-elasticsearch)")
    print("   - Jina Reranker v3 (requires JINA_API_KEY)")
    print("   - Cohere Rerank 4 (requires COHERE_API_KEY)")
    print("   Running in SIMULATED reranking mode.")
    return None


def run_rrf_with_reranking(es, keyword_query: str, semantic_query: str,
                           policy_type: str, reranker_id: str = None,
                           size: int = 10):
    """Run RRF retrieval + semantic reranking pipeline."""

    inference_text = POLICY_INFERENCE_TEXTS.get(policy_type, 
                                                 POLICY_INFERENCE_TEXTS["trademark"])

    print(f"\n{'='*70}")
    print(f"  STAGE 2: RRF + Semantic Reranking")
    print(f"  Policy Type: {policy_type}")
    print(f"  Reranker: {reranker_id or 'SIMULATED'}")
    print(f"{'='*70}")

    if reranker_id:
        # Full reranking pipeline using text_similarity_reranker
        resp = es.search(
            index=AD_INDEX,
            retriever={
                "text_similarity_reranker": {
                    "retriever": {
                        "rrf": {
                            "retrievers": [
                                {
                                    "standard": {
                                        "query": {
                                            "bool": {
                                                "must": [{
                                                    "multi_match": {
                                                        "query": keyword_query,
                                                        "fields": ["ad_text^3"],
                                                        "type": "best_fields"
                                                    }
                                                }],
                                                "must_not": [{
                                                    "term": {
                                                        "advertiser_verified": True
                                                    }
                                                }]
                                            }
                                        }
                                    }
                                },
                                {
                                    "standard": {
                                        "query": {
                                            "semantic": {
                                                "field": "ad_semantic",
                                                "query": semantic_query
                                            }
                                        }
                                    }
                                }
                            ],
                            "rank_window_size": 100,
                            "rank_constant": 20
                        }
                    },
                    "field": "ad_text",
                    "inference_id": reranker_id,
                    "inference_text": inference_text,
                    "rank_window_size": 25,
                    "min_score": 0.3
                }
            },
            size=size
        )
    else:
        # Simulated reranking: RRF + post-hoc scoring
        resp = es.search(
            index=AD_INDEX,
            retriever={
                "rrf": {
                    "retrievers": [
                        {
                            "standard": {
                                "query": {
                                    "bool": {
                                        "must": [{
                                            "multi_match": {
                                                "query": keyword_query,
                                                "fields": ["ad_text^3"],
                                                "type": "best_fields"
                                            }
                                        }],
                                        "must_not": [{
                                            "term": {
                                                "advertiser_verified": True
                                            }
                                        }]
                                    }
                                }
                            }
                        },
                        {
                            "standard": {
                                "query": {
                                    "semantic": {
                                        "field": "ad_semantic",
                                        "query": semantic_query
                                    }
                                }
                            }
                        }
                    ],
                    "rank_window_size": 100,
                    "rank_constant": 20
                }
            },
            size=25
        )

        # Simulate reranking with trust score penalty
        hits = resp["hits"]["hits"]
        for hit in hits:
            src = hit["_source"]
            base_score = hit.get("_score", 0.5) or 0.5
            trust = src.get("advertiser_trust_score", 0.5)
            # Lower trust = higher violation likelihood
            rerank_score = base_score * (1.0 - trust * 0.3)
            hit["_score"] = rerank_score
            hit["_rerank_simulated"] = True

        hits.sort(key=lambda h: h["_score"], reverse=True)
        resp["hits"]["hits"] = hits[:size]

    hits = resp["hits"]["hits"]
    print(f"\n  Results after reranking: {len(hits)} ads")
    print_results(hits)

    return hits


def compare_with_without_reranking(es, ads_data):
    """Side-by-side comparison: RRF alone vs RRF + Reranking."""

    print("\n" + "📊"*3 + " COMPARISON: With vs Without Reranking " + "📊"*3)

    # Check reranker
    reranker_id = check_reranker_availability(es)

    # Test case: Trademark enforcement
    keyword_q = "Apple iPhone Samsung Galaxy Nike"
    semantic_q = "unauthorized trademark usage, counterfeit brand products"

    # RRF only
    print("\n--- RRF Only (No Reranking) ---")
    rrf_resp = es.search(
        index=AD_INDEX,
        retriever={
            "rrf": {
                "retrievers": [
                    {
                        "standard": {
                            "query": {
                                "multi_match": {
                                    "query": keyword_q,
                                    "fields": ["ad_text^3"],
                                    "type": "best_fields"
                                }
                            }
                        }
                    },
                    {
                        "standard": {
                            "query": {
                                "semantic": {
                                    "field": "ad_semantic",
                                    "query": semantic_q
                                }
                            }
                        }
                    }
                ],
                "rank_window_size": 100,
                "rank_constant": 20
            }
        },
        size=10
    )
    rrf_hits = rrf_resp["hits"]["hits"]
    print_results(rrf_hits)

    # RRF + Reranking
    print("\n--- RRF + Reranking ---")
    reranked_hits = run_rrf_with_reranking(
        es, keyword_q, semantic_q, "trademark", reranker_id
    )

    # Evaluate both
    violations = {ad["ad_id"] for ad in ads_data
                  if ad["expected_outcome"] == "REJECT"}

    for label, hits in [("RRF Only", rrf_hits),
                        ("RRF + Reranking", reranked_hits)]:
        retrieved = [h["_source"]["ad_id"] for h in hits]
        tp = sum(1 for a in retrieved if a in violations)
        fp = sum(1 for a in retrieved if a not in violations)
        precision = tp / len(retrieved) if retrieved else 0
        print(f"\n  {label}: Precision={precision:.1%}, "
              f"TP={tp}, FP={fp}, Total={len(retrieved)}")


def demonstrate_policy_specific_reranking(es, reranker_id):
    """Show how different policies use different inference_text."""

    print("\n" + "🎯"*3 + " POLICY-SPECIFIC RERANKING " + "🎯"*3)
    print("  Same ads, different policy lenses → different rankings")

    for policy_type, inference_text in POLICY_INFERENCE_TEXTS.items():
        print(f"\n{'─'*70}")
        print(f"  Policy: {policy_type.upper()}")
        print(f"  Inference Text: {inference_text[:80]}...")
        print(f"{'─'*70}")

        run_rrf_with_reranking(
            es,
            keyword_query="buy cheap discount guaranteed",
            semantic_query=inference_text,
            policy_type=policy_type,
            reranker_id=reranker_id,
            size=5
        )


def main():
    print("\n" + "🛡️"*3 + " ADS TRUST & SAFETY — STAGE 2: SEMANTIC RERANKING " + "🛡️"*3)
    print()

    es = get_es_client()
    wait_for_es(es)

    # Verify Stage 1 data exists
    if not es.indices.exists(index=AD_INDEX):
        print("❌ Index not found. Run stage1_hybrid_retrieval.py first.")
        return

    count = es.count(index=AD_INDEX)["count"]
    print(f"✅ Found {count} ads in {AD_INDEX}")

    ads = load_sample_ads()
    reranker_id = check_reranker_availability(es)

    # Run comparisons
    compare_with_without_reranking(es, ads)

    # Demonstrate policy-specific reranking
    demonstrate_policy_specific_reranking(es, reranker_id)

    print("\n\n" + "="*70)
    print("  ✅ Stage 2 complete! Reranking eliminates subtle false positives")
    print("     by reading policy + ad text jointly via cross-encoder.")
    if not reranker_id:
        print("  💡 For real cross-encoder reranking, use Elastic Cloud")
        print("     or configure a Jina/Cohere reranker endpoint.")
    print("  ➡️  Next: Run stage3_agentic_rag.py for enforcement explanations")
    print("="*70)


if __name__ == "__main__":
    main()
