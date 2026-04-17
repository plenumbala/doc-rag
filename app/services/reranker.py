"""Hybrid fusion + reranker.

Stage A: merge BM25 and vector hits with weighted score fusion.
Stage B: rerank by combining fused score with section fit, entity
          overlap, and block-type preference from the query classifier.
"""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logger import logger
from app.db.models import DocumentChunk
from app.services.bm25_service import BM25Hit
from app.services.vector_service import VectorHit
from app.utils.text_normalization import token_overlap


@dataclass
class RankedChunk:
    chunk: DocumentChunk
    score: float
    vector_score: float
    bm25_score: float
    reasons: dict


class Reranker:
    def fuse_and_rerank(
        self,
        db: Session,
        query: str,
        vector_hits: list[VectorHit],
        bm25_hits: list[BM25Hit],
        query_info: dict,
        top_k: int,
    ) -> list[RankedChunk]:
        # ---- Stage A: weighted fusion ----
        v_map = {h.chunk_id: h.score for h in vector_hits}
        b_map = {h.chunk_id: h.score for h in bm25_hits}
        all_ids = set(v_map) | set(b_map)
        if not all_ids:
            return []

        w_v = settings.hybrid_vector_weight
        w_b = settings.hybrid_bm25_weight
        fused = {
            cid: w_v * v_map.get(cid, 0.0) + w_b * b_map.get(cid, 0.0)
            for cid in all_ids
        }

        # Load chunks in one query
        chunks = db.query(DocumentChunk).filter(DocumentChunk.id.in_(all_ids)).all()
        chunk_by_id = {c.id: c for c in chunks}

        # ---- Stage B: rerank with extra features ----
        ranked: list[RankedChunk] = []
        for cid, base_score in fused.items():
            c = chunk_by_id.get(cid)
            if not c:
                continue

            entity_overlap = token_overlap(query, c.text_content)
            block_bonus = 0.0
            if query_info.get("table_bias"):
                # Strongly prefer row-level hits for table/row-grounding
                # queries; summaries are useful but shouldn't outrank rows.
                if c.block_type == "table_row":
                    block_bonus = 0.20
                elif c.block_type == "table_summary":
                    block_bonus = 0.05
                elif c.block_type == "image":
                    block_bonus = 0.10
            elif c.block_type == "paragraph":
                block_bonus = 0.05

            # Exact key bonus
            key_bonus = 0.0
            for key in query_info.get("entity_keys", []):
                if key.lower() in (c.text_content or "").lower():
                    key_bonus += 0.25
            key_bonus = min(key_bonus, 0.5)

            final = base_score + 0.15 * entity_overlap + block_bonus + key_bonus

            ranked.append(RankedChunk(
                chunk=c,
                score=final,
                vector_score=v_map.get(cid, 0.0),
                bm25_score=b_map.get(cid, 0.0),
                reasons={
                    "fused": round(base_score, 4),
                    "entity_overlap": round(entity_overlap, 4),
                    "block_bonus": block_bonus,
                    "key_bonus": round(key_bonus, 4),
                },
            ))

        ranked.sort(key=lambda r: r.score, reverse=True)
        top = ranked[:top_k]
        logger.debug("Reranked | fused={} | top={}", len(ranked), len(top))
        return top


reranker = Reranker()
