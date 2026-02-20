"""
Stage 1: Hybrid Retrieval with Reciprocal Rank Fusion (RRF)
============================================================
Demonstrates how combining BM25 keyword search with ELSER semantic search
via RRF catches policy violations that neither approach catches alone.

Usage:
    python scripts/stage1_hybrid_retrieval.py

Requirements:
    - Elasticsearch 8.17+ running (docker compose up -d)
    - Trial license activated (for ELSER)
"""

import sys
import json
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import (
    get_es_client, wait_for_es, activate_trial,
    load_sample_ads, create_index, bulk_ingest,
    wait_for_semantic_ingest, print_results,
    AD_INDEX, AD_MAPPINGS
)


def deploy_elser(es):
    """Ensure the ELSER inference endpoint is available."""
    try:
        es.inference.get(inference_id=".elser-2-elastic")
        print("✅ ELSER inference endpoint already available")
        return True
    except Exception:
        pass

    # Try creating the ELSER endpoint
    try:
        es.inference.put(
            inference_id=".elser-2-elastic",
            task_type="sparse_embedding",
            body={
                "service": "elser",
                "service_settings": {
                    "adaptive_allocations": {
                        "enabled": True,
                        "min_number_of_allocations": 1,
                        "max_number_of_allocations": 4
                    }
                }
            }
        )
        print("✅ ELSER inference endpoint created")
        return True
    except Exception as e:
        print(f"⚠️  Could not deploy ELSER: {e}")
        print("   ELSER requires a trial/paid license and sufficient ML memory.")
        print("   Falling back to BM25-only mode for demonstration.")
        return False


def run_bm25_search(es, query_text: str, size: int = 10):
    """Run a BM25 keyword-only search."""
    print(f"\n{'='*70}")
    print("  SEARCH MODE: BM25 Keyword Only")
    print(f"  Query: {query_text}")
    print(f"{'='*70}")

    resp = es.search(
        index=AD_INDEX,
        query={
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": query_text,
                            "fields": ["ad_text^3", "landing_page_domain"],
                            "type": "best_fields"
                        }
                    }
                ],
                "must_not": [
                    {"term": {"advertiser_verified": True}}
                ]
            }
        },
        size=size
    )

    hits = resp["hits"]["hits"]
    print(f"\n  Results: {len(hits)} ads found")
    print_results(hits)
    return hits


def run_semantic_search(es, query_text: str, size: int = 10):
    """Run an ELSER semantic-only search."""
    print(f"\n{'='*70}")
    print("  SEARCH MODE: ELSER Semantic Only")
    print(f"  Query: {query_text}")
    print(f"{'='*70}")

    resp = es.search(
        index=AD_INDEX,
        query={
            "semantic": {
                "field": "ad_semantic",
                "query": query_text
            }
        },
        size=size
    )

    hits = resp["hits"]["hits"]
    print(f"\n  Results: {len(hits)} ads found")
    print_results(hits)
    return hits


def run_hybrid_rrf_search(es, keyword_query: str, semantic_query: str,
                          size: int = 10):
    """Run a hybrid search combining BM25 + ELSER via RRF."""
    print(f"\n{'='*70}")
    print("  SEARCH MODE: Hybrid RRF (BM25 + ELSER)")
    print(f"  Keyword Query: {keyword_query}")
    print(f"  Semantic Query: {semantic_query}")
    print(f"{'='*70}")

    resp = es.search(
        index=AD_INDEX,
        retriever={
            "rrf": {
                "retrievers": [
                    {
                        "standard": {
                            "query": {
                                "bool": {
                                    "must": [
                                        {
                                            "multi_match": {
                                                "query": keyword_query,
                                                "fields": ["ad_text^3",
                                                            "landing_page_domain"],
                                                "type": "best_fields"
                                            }
                                        }
                                    ],
                                    "must_not": [
                                        {"term": {"advertiser_verified": True}}
                                    ],
                                    "should": [
                                        {
                                            "match": {
                                                "ad_text": {
                                                    "query": "buy cheap discount "
                                                             "lowest price "
                                                             "exclusive deal "
                                                             "unauthorized",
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
        size=size
    )

    hits = resp["hits"]["hits"]
    print(f"\n  Results: {len(hits)} ads found")
    print_results(hits)
    return hits


def run_bm25_only_fallback(es, query_text: str, size: int = 10):
    """Fallback mode when ELSER is not available — BM25 only."""
    print(f"\n{'='*70}")
    print("  FALLBACK MODE: BM25 Only (ELSER not available)")
    print(f"  Query: {query_text}")
    print(f"{'='*70}")

    # Use simplified mappings without semantic_text
    bm25_index = "ad-enforcement-bm25"
    bm25_mappings = {
        "properties": {
            "ad_id":                {"type": "keyword"},
            "ad_text":              {"type": "text", "analyzer": "standard"},
            "advertiser_id":        {"type": "keyword"},
            "advertiser_name":      {"type": "text"},
            "advertiser_verified":  {"type": "boolean"},
            "advertiser_trust_score": {"type": "float"},
            "submission_country":   {"type": "keyword"},
            "ad_language":          {"type": "keyword"},
            "landing_page_domain":  {"type": "keyword"},
            "expected_outcome":     {"type": "keyword"},
            "expected_policy":      {"type": "keyword"},
            "notes":                {"type": "text"},
        }
    }

    create_index(es, bm25_index, bm25_mappings)

    ads = load_sample_ads()
    bulk_ingest(es, bm25_index, ads, id_field="ad_id")

    # Trademark keyword search
    print("\n📋 Test 1: Trademark Detection — Keyword search")
    resp = es.search(
        index=bm25_index,
        query={
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": query_text,
                            "fields": ["ad_text^3"],
                            "type": "best_fields"
                        }
                    }
                ],
                "must_not": [
                    {"term": {"advertiser_verified": True}}
                ]
            }
        },
        size=size
    )

    hits = resp["hits"]["hits"]
    print(f"  Results: {len(hits)} ads found")
    print_results(hits)

    # Show what BM25 misses
    print("\n" + "="*70)
    print("  ⚠️  ANALYSIS: What BM25 Misses")
    print("="*70)
    found_ids = {h["_source"]["ad_id"] for h in hits}
    missed_violations = [
        ad for ad in ads
        if ad["expected_outcome"] == "REJECT"
        and ad["ad_id"] not in found_ids
    ]
    for ad in missed_violations:
        print(f"\n  MISSED: {ad['ad_id']}")
        print(f"  Text: {ad['ad_text'][:80]}...")
        print(f"  Why: {ad['notes']}")

    return hits


def evaluate_results(hits: list, ads_data: list, mode: str):
    """Compute precision/recall against expected outcomes."""
    ads_by_id = {ad["ad_id"]: ad for ad in ads_data}
    violations = {ad["ad_id"] for ad in ads_data
                  if ad["expected_outcome"] == "REJECT"}

    retrieved = [h["_source"]["ad_id"] for h in hits]
    true_positives = sum(1 for aid in retrieved if aid in violations)
    false_positives = sum(1 for aid in retrieved if aid not in violations)

    precision = true_positives / len(retrieved) if retrieved else 0
    recall = true_positives / len(violations) if violations else 0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0)

    print(f"\n📊 Evaluation — {mode}")
    print(f"   Retrieved:       {len(retrieved)}")
    print(f"   True Positives:  {true_positives}")
    print(f"   False Positives: {false_positives}")
    print(f"   Precision:       {precision:.1%}")
    print(f"   Recall:          {recall:.1%}")
    print(f"   F1 Score:        {f1:.3f}")

    return {"precision": precision, "recall": recall, "f1": f1}


def main():
    print("\n" + "🛡️"*3 + " ADS TRUST & SAFETY — STAGE 1: HYBRID RETRIEVAL " + "🛡️"*3)
    print()

    # Connect
    es = get_es_client()
    wait_for_es(es)
    activate_trial(es)

    # Check ELSER availability
    elser_available = deploy_elser(es)

    if not elser_available:
        print("\n" + "="*70)
        print("  Running in BM25 FALLBACK mode (ELSER not available)")
        print("  To use the full pipeline, ensure:")
        print("    1. Trial license is activated")
        print("    2. At least 4GB ML memory is available")
        print("="*70)
        run_bm25_only_fallback(es, "Apple iPhone Nike Samsung")
        return

    # Full pipeline with ELSER
    print("\n📦 Setting up indices...")
    create_index(es, AD_INDEX, AD_MAPPINGS)

    print("\n📥 Ingesting sample ads...")
    ads = load_sample_ads()
    bulk_ingest(es, AD_INDEX, ads, id_field="ad_id")

    # Wait for ELSER embeddings
    wait_for_semantic_ingest(es, AD_INDEX, len(ads), timeout=300)

    # --- Test 1: Trademark Detection ---
    print("\n" + "🔍"*3 + " TEST 1: TRADEMARK DETECTION " + "🔍"*3)

    keyword_query = "Apple iPhone Samsung Galaxy Nike"
    semantic_query = ("unauthorized sale of trademarked products, "
                      "brand name infringement, counterfeit goods")

    print("\n--- BM25 Only ---")
    bm25_hits = run_bm25_search(es, keyword_query)
    evaluate_results(bm25_hits, ads, "BM25 Only")

    print("\n--- ELSER Semantic Only ---")
    semantic_hits = run_semantic_search(es, semantic_query)
    evaluate_results(semantic_hits, ads, "ELSER Semantic Only")

    print("\n--- Hybrid RRF (BM25 + ELSER) ---")
    rrf_hits = run_hybrid_rrf_search(es, keyword_query, semantic_query)
    evaluate_results(rrf_hits, ads, "Hybrid RRF")

    # --- Test 2: Financial Scam Detection ---
    print("\n\n" + "🔍"*3 + " TEST 2: FINANCIAL SCAM DETECTION " + "🔍"*3)

    fin_keyword = "guaranteed returns investment profit trading bot"
    fin_semantic = ("financial product promising unrealistic guaranteed "
                    "returns with minimal risk, get rich quick scheme")

    print("\n--- BM25 Only ---")
    bm25_fin = run_bm25_search(es, fin_keyword)

    print("\n--- Hybrid RRF ---")
    rrf_fin = run_hybrid_rrf_search(es, fin_keyword, fin_semantic)

    # --- Test 3: The Critical Evasion Test ---
    print("\n\n" + "🔍"*3 + " TEST 3: EVASION DETECTION (ad-006) " + "🔍"*3)
    print("  'fruit company smartphone' = Apple iPhone evasion")
    print("  BM25 should MISS this. Semantic search should CATCH it.")

    bm25_evasion = run_bm25_search(es, "Apple iPhone")
    evasion_found_bm25 = any(
        h["_source"]["ad_id"] == "ad-006" for h in bm25_evasion
    )
    print(f"\n  ad-006 found by BM25? {'✅ Yes' if evasion_found_bm25 else '❌ No (expected)'}")

    rrf_evasion = run_hybrid_rrf_search(
        es,
        "Apple iPhone",
        "unauthorized sale of Apple iPhone products, smartphone from Apple"
    )
    evasion_found_rrf = any(
        h["_source"]["ad_id"] == "ad-006" for h in rrf_evasion
    )
    print(f"\n  ad-006 found by Hybrid RRF? {'✅ Yes (expected)' if evasion_found_rrf else '❌ No'}")

    print("\n\n" + "="*70)
    print("  ✅ Stage 1 complete! The hybrid RRF approach catches evasion")
    print("     that keywords miss while maintaining precision.")
    print("  ➡️  Next: Run stage2_semantic_reranking.py to add reranking")
    print("="*70)


if __name__ == "__main__":
    main()
