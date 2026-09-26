"""Candidate union, deduplication, and score fusion algorithms."""

from __future__ import annotations

from collections.abc import Sequence

from clinsearch.data.indexing.models import DenseCandidate, LexicalCandidate
from clinsearch.retrieval.models import FusedCandidate, FusionStrategy, UnifiedCandidate
from clinsearch.retrieval.protocols import ChunkResolverProtocol


def unify_candidates(
    dense_candidates: Sequence[DenseCandidate],
    lexical_candidates: Sequence[LexicalCandidate],
    resolver: ChunkResolverProtocol,
) -> tuple[UnifiedCandidate, ...]:
    """Unify and deduplicate dense and lexical candidate lists.

    Resolves document_id for each unique chunk_id via the resolver.
    Preserves original ranks, scores, and modality presence flags.
    The resulting candidates are ordered deterministically by chunk_id ASC.

    Args:
        dense_candidates: Ranked candidates from dense retrieval.
        lexical_candidates: Ranked candidates from lexical retrieval.
        resolver: ChunkResolverProtocol instance to resolve document_id.

    Returns:
        Deterministic tuple of UnifiedCandidate instances.
    """
    # Collect all unique chunk IDs
    unique_chunk_ids: list[str] = []
    seen: set[str] = set()

    for dc_item in dense_candidates:
        if dc_item.chunk_id not in seen:
            seen.add(dc_item.chunk_id)
            unique_chunk_ids.append(dc_item.chunk_id)

    for lc_item in lexical_candidates:
        if lc_item.chunk_id not in seen:
            seen.add(lc_item.chunk_id)
            unique_chunk_ids.append(lc_item.chunk_id)

    if not unique_chunk_ids:
        return ()

    # Resolve document_id for all chunk IDs
    records = resolver.resolve(unique_chunk_ids)

    # Build unified mapping
    candidate_map: dict[str, UnifiedCandidate] = {}

    for dc in dense_candidates:
        cid = dc.chunk_id
        candidate_map[cid] = UnifiedCandidate(
            chunk_id=cid,
            document_id=records[cid].document_id,
            dense_score=dc.score,
            dense_rank=dc.rank,
            in_dense=True,
            in_lexical=False,
        )

    for lc in lexical_candidates:
        cid = lc.chunk_id
        if cid in candidate_map:
            existing = candidate_map[cid]
            candidate_map[cid] = existing.model_copy(
                update={
                    "lexical_score": lc.score,
                    "lexical_rank": lc.rank,
                    "in_lexical": True,
                }
            )
        else:
            candidate_map[cid] = UnifiedCandidate(
                chunk_id=cid,
                document_id=records[cid].document_id,
                lexical_score=lc.score,
                lexical_rank=lc.rank,
                in_dense=False,
                in_lexical=True,
            )

    # Sort deterministically by chunk_id ascending prior to fusion
    ordered_cids = sorted(candidate_map.keys())
    return tuple(candidate_map[cid] for cid in ordered_cids)


def fuse_candidates(
    unified_candidates: Sequence[UnifiedCandidate],
    strategy: FusionStrategy,
    rrf_k: int = 60,
    top_k: int = 50,
) -> tuple[FusedCandidate, ...]:
    """Fuse unified candidates according to the specified strategy.

    Supported strategies:
        - HYBRID_RRF: Standard Reciprocal Rank Fusion combining dense and lexical ranks.
          Score = sum(1.0 / (k + rank_m)). Sorted by (fusion_score DESC, chunk_id ASC).
        - DENSE_ONLY: Filters strictly to in_dense == True.
          Sorted by (dense_rank ASC, chunk_id ASC). fusion_score = 1.0 / dense_rank.
        - LEXICAL_ONLY: Filters strictly to in_lexical == True.
          Sorted by (lexical_rank ASC, chunk_id ASC). fusion_score = 1.0 / lexical_rank.

    Args:
        unified_candidates: Unified candidate pool.
        strategy: Fusion algorithm to apply.
        rrf_k: Smoothing constant for RRF (default 60).
        top_k: Cutoff limit for retained fused candidates.

    Returns:
        Ordered tuple of FusedCandidate instances with 1-based ranks.
    """
    if not unified_candidates or top_k <= 0:
        return ()

    if strategy == FusionStrategy.DENSE_ONLY:
        dense_filtered = [c for c in unified_candidates if c.in_dense and c.dense_rank is not None]
        # Sort by dense_rank ASC, tie-breaker chunk_id ASC
        dense_filtered.sort(key=lambda c: (c.dense_rank, c.chunk_id))
        truncated = dense_filtered[:top_k]
        return tuple(
            FusedCandidate(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                fusion_score=1.0 / c.dense_rank,  # type: ignore[operator]
                fusion_rank=rank + 1,
                in_dense=c.in_dense,
                in_lexical=c.in_lexical,
                dense_score=c.dense_score,
                dense_rank=c.dense_rank,
                lexical_score=c.lexical_score,
                lexical_rank=c.lexical_rank,
            )
            for rank, c in enumerate(truncated)
        )

    if strategy == FusionStrategy.LEXICAL_ONLY:
        lexical_filtered = [
            c for c in unified_candidates if c.in_lexical and c.lexical_rank is not None
        ]
        # Sort by lexical_rank ASC, tie-breaker chunk_id ASC
        lexical_filtered.sort(key=lambda c: (c.lexical_rank, c.chunk_id))
        truncated = lexical_filtered[:top_k]
        return tuple(
            FusedCandidate(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                fusion_score=1.0 / c.lexical_rank,  # type: ignore[operator]
                fusion_rank=rank + 1,
                in_dense=c.in_dense,
                in_lexical=c.in_lexical,
                dense_score=c.dense_score,
                dense_rank=c.dense_rank,
                lexical_score=c.lexical_score,
                lexical_rank=c.lexical_rank,
            )
            for rank, c in enumerate(truncated)
        )

    # HYBRID_RRF strategy
    scored_candidates: list[tuple[float, UnifiedCandidate]] = []
    for c in unified_candidates:
        rrf_score = 0.0
        if c.in_dense and c.dense_rank is not None:
            rrf_score += 1.0 / (rrf_k + c.dense_rank)
        if c.in_lexical and c.lexical_rank is not None:
            rrf_score += 1.0 / (rrf_k + c.lexical_rank)
        scored_candidates.append((rrf_score, c))

    # Sort by rrf_score DESC, tie-breaker chunk_id ASC
    scored_candidates.sort(key=lambda x: (-x[0], x[1].chunk_id))
    truncated_scored = scored_candidates[:top_k]

    return tuple(
        FusedCandidate(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            fusion_score=score,
            fusion_rank=rank + 1,
            in_dense=c.in_dense,
            in_lexical=c.in_lexical,
            dense_score=c.dense_score,
            dense_rank=c.dense_rank,
            lexical_score=c.lexical_score,
            lexical_rank=c.lexical_rank,
        )
        for rank, (score, c) in enumerate(truncated_scored)
    )
