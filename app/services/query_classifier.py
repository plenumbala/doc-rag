"""Query classifier.

Lightweight heuristic router that labels a query as one of:
  paragraph | table_lookup | row_grounding | comparison | summarization | lookup
"""
from __future__ import annotations

from app.utils.entity_extraction import extract_keys
from app.utils.text_normalization import normalize_text

_TABLE_HINTS = ["how much", "how many", "what is the", "frequency", "rate", "credit",
                "percent", "threshold", "limit", "uptime", "response time"]
_COMPARE_HINTS = ["compare", "vs", "versus", "difference between", "across"]
_SUMMARY_HINTS = ["summarize", "summary of", "overview", "brief"]


class QueryClassifier:
    def classify(self, query: str) -> dict:
        norm = normalize_text(query)
        keys = extract_keys(query)

        query_type = "paragraph"
        if any(h in norm for h in _COMPARE_HINTS):
            query_type = "comparison"
        elif any(h in norm for h in _SUMMARY_HINTS):
            query_type = "summarization"
        elif keys:
            query_type = "row_grounding"
        elif any(h in norm for h in _TABLE_HINTS):
            query_type = "table_lookup"

        return {
            "query_type": query_type,
            "entity_keys": keys,
            "table_bias": query_type in ("table_lookup", "row_grounding"),
            "row_bias": query_type == "row_grounding",
        }


query_classifier = QueryClassifier()
