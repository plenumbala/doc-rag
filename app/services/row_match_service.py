"""Row-level database mapping service.

Attempts to link retrieved chunks back to enterprise rows stored in
the `row_semantic_index` table. Uses exact key match, normalized key
match, and semantic similarity per section 7 of the spec.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy.orm import Session

from app.core.logger import logger
from app.db.models import DocumentChunk, RowSemanticIndex
from app.services.embedding_service import embedding_service
from app.utils.entity_extraction import extract_keys
from app.utils.text_normalization import normalize_key, token_overlap


@dataclass
class RowMatch:
    source_table: str
    row_pk: str
    confidence: float
    match_method: str
    matched_fields: dict  # All metadata from database
    evidence: str
    matched_metadata_fields: list[str]  # NEW: Which metadata fields matched
    match_details: dict  # NEW: Breakdown of scores


class RowMatchService:
    def match_chunk(self, db: Session, chunk: DocumentChunk) -> list[RowMatch]:
        """Return row matches for a single chunk using hybrid semantic + BM25 search."""
        rows = db.query(RowSemanticIndex).all()
        if not rows:
            return []

        chunk_keys = extract_keys(chunk.text_content)
        chunk_keys_norm = [normalize_key(k) for k in chunk_keys]

        matches: list[RowMatch] = []
        for r in rows:
            row_keys = extract_keys(r.semantic_text)
            row_keys_norm = [normalize_key(k) for k in row_keys]

            # Exact key match (optional boost, not required)
            exact = bool(set(chunk_keys) & set(row_keys))
            normalized = bool(set(chunk_keys_norm) & set(row_keys_norm)) and not exact
            
            # BM25-style token overlap (core matching signal)
            overlap = token_overlap(chunk.text_content, r.semantic_text)
            
            # Metadata field matching - track WHICH fields matched
            meta_overlap = 0.0
            matched_meta_fields = []
            if r.meta:
                chunk_text_lower = chunk.text_content.lower()
                meta_values_checked = []
                
                for key, val in r.meta.items():
                    if val and isinstance(val, str) and len(str(val)) > 2:
                        val_lower = str(val).lower()
                        meta_values_checked.append(val_lower)
                        
                        # Check if this metadata value appears in chunk
                        if val_lower in chunk_text_lower:
                            matched_meta_fields.append(f"{key}={val}")
                
                if meta_values_checked:
                    meta_overlap = min(1.0, len(matched_meta_fields) / max(1, len(meta_values_checked)))

            # Semantic similarity (core matching signal)
            semantic = 0.0
            if chunk.embedding is not None and r.embedding is not None:
                a = np.asarray(chunk.embedding, dtype=np.float32)
                b = np.asarray(r.embedding, dtype=np.float32)
                denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
                semantic = max(0.0, float(np.dot(a, b) / denom))

            # HYBRID SEARCH: Semantic (40%) + BM25/Token overlap (30%) + Metadata (30%)
            # Exact key is now just a small boost, not required
            exact_boost = 0.1 if exact else (0.05 if normalized else 0.0)
            
            confidence = (
                0.40 * semantic          # Semantic similarity (main signal)
                + 0.30 * overlap         # BM25-style token overlap (main signal)
                + 0.30 * meta_overlap    # Metadata field matches (main signal)
                + exact_boost            # Optional boost for exact codes
            )

            # Lower threshold - allow semantic/BM25 matches without exact keys
            if confidence >= 0.15:  # Lowered from 0.25
                # Determine match method
                if exact:
                    method = "exact_key"
                elif normalized:
                    method = "normalized_key"
                elif semantic > 0.5:
                    method = "semantic"
                elif meta_overlap > 0.3:
                    method = "metadata_match"
                elif overlap > 0.2:
                    method = "bm25"
                else:
                    method = "hybrid"
                
                matches.append(RowMatch(
                    source_table=r.source_table,
                    row_pk=r.row_pk,
                    confidence=round(confidence, 4),
                    match_method=method,
                    matched_fields=r.meta or {},
                    evidence=r.semantic_text[:200],
                    matched_metadata_fields=matched_meta_fields,
                    match_details={
                        "semantic_score": round(semantic, 4),
                        "bm25_overlap": round(overlap, 4),
                        "metadata_overlap": round(meta_overlap, 4),
                        "exact_key_match": exact,
                        "normalized_key_match": normalized,
                    }
                ))

        matches.sort(key=lambda m: m.confidence, reverse=True)
        if matches:
            logger.debug("Row matches for chunk {}: {} (top confidence: {})", 
                        chunk.id, len(matches), matches[0].confidence if matches else 0)
        return matches[:10]  # Increased from 5 to 10


row_match_service = RowMatchService()
