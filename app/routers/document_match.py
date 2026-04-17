"""Document-to-rows mapping endpoint.

POST /documents/{document_id}/match-rows
Automatically finds all enterprise database rows (equipment, assets, etc.)
that are mentioned anywhere in the document. Returns a structured list
of matched rows grouped by table, sorted by confidence.

Use case: after uploading a maintenance report, inspection document, or
contract, immediately see which equipment/assets/locations are referenced
without writing any queries.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.logger import logger
from app.db.models import Document, DocumentChunk
from app.db.session import get_db
from app.schemas import MatchedRow
from app.services.row_match_service import row_match_service

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/{document_id}/match-rows")
def match_document_to_rows(
    document_id: str,
    confidence_threshold: float = 0.3,
    group_by_table: bool = True,
    db: Session = Depends(get_db),
):
    """Analyze a document and return ALL database rows it references.

    This runs row-level grounding across every chunk in the document and
    returns a deduplicated list of matched equipment/asset/elevator rows.

    Args:
        document_id: The document to analyze
        confidence_threshold: Minimum match confidence (0.0-1.0, default 0.3)
        group_by_table: If true, group results by source_table

    Returns:
        {
          "document_id": "...",
          "file_name": "maintenance_report.pdf",
          "total_chunks_analyzed": 247,
          "unique_rows_matched": 18,
          "matched_rows": [
            {
              "source_table": "equipment",
              "row_pk": "AHU-017",
              "confidence": 0.92,
              "match_method": "exact_key",
              "row_data": {...all columns...},
              "evidence": "chunk text that triggered the match",
              "chunk_ids": ["chunk-1", "chunk-5"]  # all chunks that matched this row
            },
            ...
          ],
          "by_table": {
            "equipment": 12,
            "elevators": 5,
            "assets": 1
          }
        }
    """
    start = time.time()

    # 1. Verify document exists
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    logger.info(
        "Document-to-rows mapping | doc_id={} | file={} | threshold={}",
        document_id, doc.file_name, confidence_threshold,
    )

    # 2. Load all chunks for this document
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )

    if not chunks:
        return {
            "document_id": document_id,
            "file_name": doc.file_name,
            "total_chunks_analyzed": 0,
            "unique_rows_matched": 0,
            "matched_rows": [],
            "by_table": {},
            "latency_ms": int((time.time() - start) * 1000),
        }

    # 3. Match each chunk against the row index
    # Track which chunks matched each row so we can show evidence breadth
    row_matches: dict[tuple[str, str], dict] = {}  # (table, pk) -> match_info

    for chunk in chunks:
        matches = row_match_service.match_chunk(db, chunk)
        for m in matches:
            if m.confidence < confidence_threshold:
                continue

            key = (m.source_table, m.row_pk)
            if key not in row_matches:
                row_matches[key] = {
                    "source_table": m.source_table,
                    "row_pk": m.row_pk,
                    "confidence": m.confidence,
                    "match_method": m.match_method,
                    "row_data": m.matched_fields,
                    "evidence": m.evidence,
                    "chunk_ids": [chunk.id],
                    "matched_metadata_fields": m.matched_metadata_fields,
                    "match_details": m.match_details,
                    "chunk_matches": [{
                        "chunk_id": chunk.id,
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_start,
                        "confidence": m.confidence,
                        "matched_fields": m.matched_metadata_fields,
                        "chunk_text_preview": chunk.text_content[:150] + "..." if len(chunk.text_content) > 150 else chunk.text_content,
                    }]
                }
            else:
                # Row already matched by another chunk
                existing = row_matches[key]
                
                # Add this chunk's match details
                existing["chunk_matches"].append({
                    "chunk_id": chunk.id,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_start,
                    "confidence": m.confidence,
                    "matched_fields": m.matched_metadata_fields,
                    "chunk_text_preview": chunk.text_content[:150] + "..." if len(chunk.text_content) > 150 else chunk.text_content,
                })
                
                # Update top-level confidence and metadata if this match is better
                if m.confidence > existing["confidence"]:
                    existing["confidence"] = m.confidence
                    existing["match_method"] = m.match_method
                    existing["evidence"] = m.evidence
                    existing["matched_metadata_fields"] = m.matched_metadata_fields
                    existing["match_details"] = m.match_details
                
                existing["chunk_ids"].append(chunk.id)

    # 4. Build the response
    matched_rows_list = list(row_matches.values())
    matched_rows_list.sort(key=lambda x: x["confidence"], reverse=True)

    # Convert to MatchedRow schema with all new fields
    structured_rows = [
        {
            **MatchedRow(
                source_table=r["source_table"],
                row_pk=r["row_pk"],
                confidence=r["confidence"],
                match_method=r["match_method"],
                row_data=r["row_data"],
                evidence=r["evidence"],
                matched_metadata_fields=r.get("matched_metadata_fields", []),
                match_details=r.get("match_details", {}),
                chunk_matches=r.get("chunk_matches", []),
            ).model_dump(),
            "chunk_ids": r["chunk_ids"],
            "chunk_count": len(r["chunk_ids"]),
        }
        for r in matched_rows_list
    ]

    # Group by table
    by_table: dict[str, int] = {}
    for r in structured_rows:
        table = r["source_table"]
        by_table[table] = by_table.get(table, 0) + 1

    latency_ms = int((time.time() - start) * 1000)

    logger.info(
        "Document-to-rows complete | doc_id={} | chunks={} | "
        "unique_rows={} | {}ms",
        document_id, len(chunks), len(structured_rows), latency_ms,
    )

    result = {
        "document_id": document_id,
        "file_name": doc.file_name,
        "total_chunks_analyzed": len(chunks),
        "unique_rows_matched": len(structured_rows),
        "matched_rows": structured_rows,
        "by_table": by_table,
        "latency_ms": latency_ms,
    }

    if group_by_table:
        # Reorganize matched_rows into a nested dict by table
        grouped: dict[str, list] = {}
        for r in structured_rows:
            table = r["source_table"]
            if table not in grouped:
                grouped[table] = []
            grouped[table].append(r)
        result["matched_rows_by_table"] = grouped

    return result


@router.get("/{document_id}/match-rows/debug")
def debug_chunk_to_row_matching(
    document_id: str,
    show_all_chunks: bool = False,
    confidence_threshold: float = 0.0,
    db: Session = Depends(get_db),
):
    """TESTING/DEBUG endpoint: show EVERY chunk and what rows it matched.

    This is for evaluating match quality. Unlike /match-rows which returns
    deduplicated rows, this returns chunk-by-chunk results so you can see:
      - Which chunks matched nothing (false negatives?)
      - Which chunks matched the wrong row (false positives?)
      - What the confidence scores look like across all chunks

    Use this to tune confidence_threshold and validate your row index.

    Args:
        document_id: The document to analyze
        show_all_chunks: If true, include chunks that matched nothing
        confidence_threshold: Only show matches above this score

    Returns:
        {
          "document_id": "...",
          "file_name": "...",
          "total_chunks": 247,
          "chunks_with_matches": 89,
          "chunks_without_matches": 158,
          "chunk_details": [
            {
              "chunk_id": "...",
              "chunk_index": 5,
              "page": 3,
              "block_type": "table_row",
              "text": "Equipment AHU-017. Building A, Floor 5...",
              "matched_rows": [
                {
                  "source_table": "equipment",
                  "row_pk": "AHU-017",
                  "confidence": 0.94,
                  "match_method": "exact_key",
                  "row_data": {...}
                }
              ]
            },
            ...
          ]
        }
    """
    from app.db.models import RowSemanticIndex

    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Check if row index is populated
    row_count = db.query(RowSemanticIndex).count()
    if row_count == 0:
        return {
            "error": "row_semantic_index is empty",
            "message": (
                "No database rows have been seeded yet. Run "
                "`python -m scripts.seed_row_index` to populate the "
                "index before testing matches."
            ),
            "document_id": document_id,
        }

    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )

    chunk_details = []
    chunks_with_matches = 0

    for chunk in chunks:
        matches = row_match_service.match_chunk(db, chunk)
        # Filter by threshold
        matches = [m for m in matches if m.confidence >= confidence_threshold]

        if matches:
            chunks_with_matches += 1

        # Skip chunks with no matches unless show_all_chunks=true
        if not matches and not show_all_chunks:
            continue

        chunk_details.append({
            "chunk_id": chunk.id,
            "chunk_index": chunk.chunk_index,
            "page": chunk.page_start,
            "block_type": chunk.block_type,
            "section_label": chunk.section_label,
            "text": chunk.text_content[:300] + (
                "..." if len(chunk.text_content) > 300 else ""
            ),
            "text_length": len(chunk.text_content),
            "matched_rows": [
                {
                    "source_table": m.source_table,
                    "row_pk": m.row_pk,
                    "confidence": round(m.confidence, 4),
                    "match_method": m.match_method,
                    "row_data": m.matched_fields,
                    "evidence": m.evidence[:200],
                }
                for m in matches
            ],
            "match_count": len(matches),
        })

    return {
        "document_id": document_id,
        "file_name": doc.file_name,
        "row_index_size": row_count,
        "total_chunks": len(chunks),
        "chunks_with_matches": chunks_with_matches,
        "chunks_without_matches": len(chunks) - chunks_with_matches,
        "chunk_details": chunk_details,
        "showing_chunks": len(chunk_details),
        "note": (
            "Set show_all_chunks=true to include chunks with no matches. "
            "Adjust confidence_threshold to filter weak matches."
        ),
    }
