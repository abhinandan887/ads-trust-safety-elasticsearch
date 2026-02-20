"""
Shared utilities for the Ads Trust & Safety Elasticsearch pipeline.
"""

import os
import json
import time
from pathlib import Path
from elasticsearch import Elasticsearch
from dotenv import load_dotenv

load_dotenv()

# -------------------------------------------------------------------
# Connection
# -------------------------------------------------------------------

def get_es_client() -> Elasticsearch:
    """Create an Elasticsearch client from environment variables."""
    cloud_id = os.getenv("ELASTIC_CLOUD_ID")
    api_key = os.getenv("ELASTIC_API_KEY")

    if cloud_id and api_key:
        return Elasticsearch(cloud_id=cloud_id, api_key=api_key)

    es_url = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    return Elasticsearch(es_url)


def wait_for_es(es: Elasticsearch, timeout: int = 120) -> bool:
    """Wait for Elasticsearch to become available."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            info = es.info()
            print(f"✅ Connected to Elasticsearch {info['version']['number']}")
            return True
        except Exception:
            print("⏳ Waiting for Elasticsearch...")
            time.sleep(5)
    raise TimeoutError("Elasticsearch did not become available")


def activate_trial(es: Elasticsearch):
    """Activate the 30-day trial license (needed for ML features)."""
    try:
        resp = es.license.post_start_trial(acknowledge=True)
        if resp.get("trial_was_started"):
            print("✅ Trial license activated (30 days)")
        else:
            print("ℹ️  Trial already active or license already applied")
    except Exception as e:
        print(f"ℹ️  License note: {e}")

# -------------------------------------------------------------------
# Data loading
# -------------------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_sample_ads() -> list[dict]:
    """Load the synthetic ad dataset."""
    with open(DATA_DIR / "sample_ads.json") as f:
        return json.load(f)


def load_policies() -> list[dict]:
    """Load the policy documents."""
    with open(DATA_DIR / "policies.json") as f:
        return json.load(f)

# -------------------------------------------------------------------
# Index management
# -------------------------------------------------------------------

AD_INDEX = "ad-enforcement"
POLICY_INDEX = "policy-knowledge-base"

AD_MAPPINGS = {
    "properties": {
        "ad_id":                {"type": "keyword"},
        "ad_text":              {"type": "text", "analyzer": "standard",
                                 "copy_to": "ad_semantic"},
        "ad_semantic":          {"type": "semantic_text",
                                 "inference_id": ".elser-2-elastic"},
        "advertiser_id":        {"type": "keyword"},
        "advertiser_name":      {"type": "text"},
        "advertiser_verified":  {"type": "boolean"},
        "advertiser_trust_score": {"type": "float"},
        "submission_country":   {"type": "keyword"},
        "ad_language":          {"type": "keyword"},
        "landing_page_domain":  {"type": "keyword"},
        "enforcement_status":   {"type": "keyword"},
        "flagged_policy_ids":   {"type": "keyword"},
        "review_priority":      {"type": "integer"},
        "expected_outcome":     {"type": "keyword"},
        "expected_policy":      {"type": "keyword"},
        "notes":                {"type": "text"},
    }
}

POLICY_MAPPINGS = {
    "properties": {
        "policy_id":            {"type": "keyword"},
        "policy_name":          {"type": "text"},
        "policy_full_text":     {"type": "semantic_text",
                                 "inference_id": ".elser-2-elastic"},
        "policy_category":      {"type": "keyword"},
        "severity":             {"type": "keyword"},
        "regions":              {"type": "keyword"},
        "enforcement_actions":  {"type": "text"},
        "example_violations":   {"type": "semantic_text",
                                 "inference_id": ".elser-2-elastic"},
        "exceptions":           {"type": "semantic_text",
                                 "inference_id": ".elser-2-elastic"},
    }
}


def create_index(es: Elasticsearch, index: str, mappings: dict):
    """Create an index, deleting the old one if it exists."""
    if es.indices.exists(index=index):
        es.indices.delete(index=index)
        print(f"🗑️  Deleted existing index: {index}")
    es.indices.create(index=index, mappings=mappings)
    print(f"✅ Created index: {index}")


def bulk_ingest(es: Elasticsearch, index: str, docs: list[dict],
                id_field: str = None):
    """Bulk-ingest documents into an index."""
    operations = []
    for doc in docs:
        meta = {"index": {"_index": index}}
        if id_field and id_field in doc:
            meta["index"]["_id"] = doc[id_field]
        operations.append(meta)
        operations.append(doc)

    resp = es.bulk(operations=operations, refresh="wait_for")

    errors = [item for item in resp["items"] if item["index"].get("error")]
    if errors:
        print(f"⚠️  {len(errors)} ingestion errors:")
        for err in errors[:3]:
            print(f"   {err['index']['error']['reason']}")
    else:
        print(f"✅ Ingested {len(docs)} documents into {index}")


def wait_for_semantic_ingest(es: Elasticsearch, index: str,
                             expected: int, timeout: int = 300):
    """Wait for semantic_text fields to finish generating embeddings."""
    print(f"⏳ Waiting for ELSER to process embeddings (up to {timeout}s)...")
    start = time.time()
    while time.time() - start < timeout:
        count = es.count(index=index)["count"]
        if count >= expected:
            time.sleep(10)  # extra buffer for embedding generation
            print(f"✅ {count} documents indexed and embeddings generated")
            return
        time.sleep(5)
    print(f"⚠️  Timeout — {es.count(index=index)['count']}/{expected} indexed")

# -------------------------------------------------------------------
# Pretty printing
# -------------------------------------------------------------------

def print_results(hits: list, fields: list = None):
    """Pretty-print search results."""
    if not fields:
        fields = ["ad_id", "ad_text", "advertiser_verified", "expected_outcome"]

    for i, hit in enumerate(hits, 1):
        src = hit["_source"]
        score = hit.get("_score", "N/A")
        print(f"\n{'='*70}")
        print(f"  Rank #{i}  |  Score: {score}")
        print(f"{'='*70}")
        for field in fields:
            val = src.get(field, "—")
            if field == "ad_text" and isinstance(val, str) and len(val) > 100:
                val = val[:100] + "..."
            print(f"  {field}: {val}")
