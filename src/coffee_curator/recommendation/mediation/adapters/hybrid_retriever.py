"""Hybrid retriever combining Weaviate semantic search with PostgreSQL structured/lexical search."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from ....ingestion import documents
from ....ingestion.adapters import postgres
from ....ingestion.models import CoffeeProduct
from ...models import RecommendationError
from ...ports import BeanRetriever
from ..catalog import (
    find_reference_products,
    match_lexical,
    matches_hard_constraints,
    product_id,
    score_soft_preferences,
)
from ..models import (
    MediationError,
    PathHit,
    RetrievalOutcome,
    RetrievalPath,
    RetrievalPlan,
    RetrievedCandidate,
    TrackRole,
)
from ..ports import BatchQueryEmbedder

_RRF_K = 60.0
_PATH_WEIGHT: dict[RetrievalPath, float] = {
    "structured": 1.35,
    "lexical": 1.25,
    "semantic": 1.0,
    "reference": 0.5,
}


@dataclass
class _TrackCandidateScore:
    product_id: str
    role: TrackRole
    score: float = 0.0
    paths: list[RetrievalPath] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    semantic_distance: float | None = None

    def add_hit(
        self,
        path: RetrievalPath,
        rank: int,
        *,
        note: str,
        distance: float | None = None,
    ) -> None:
        self.score += _PATH_WEIGHT[path] / (_RRF_K + rank)
        if path not in self.paths:
            self.paths.append(path)
        self.notes.append(note)
        if distance is not None and (
            self.semantic_distance is None or distance < self.semantic_distance
        ):
            self.semantic_distance = distance


class PostgresWeaviateHybridRetriever:
    """Reuses existing BeanRetriever (Weaviate) alongside PostgreSQL structured & lexical search."""

    def __init__(
        self,
        embedder: BatchQueryEmbedder,
        vector_retriever: BeanRetriever,
        *,
        products: Sequence[CoffeeProduct] | None = None,
        per_path_limit: int = 12,
    ) -> None:
        self._embedder = embedder
        self._vector_retriever = vector_retriever
        self._products = tuple(products) if products is not None else None
        self._per_path_limit = max(per_path_limit, 1)

    def _load_catalog(self) -> tuple[CoffeeProduct, ...]:
        if self._products is not None:
            return self._products
        try:
            loaded = postgres.read_products()
        except postgres.StorageError as exc:
            raise MediationError(
                "retrieve_catalog",
                exc.code,
                kind="external_dependency",
                detail=exc.stage,
            ) from exc
        return tuple(loaded)

    def retrieve(self, plan: RetrievalPlan, *, top_k: int) -> RetrievalOutcome:
        if top_k < 1:
            raise MediationError("retrieve", "invalid_top_k", kind="input")

        catalog = self._load_catalog()
        if not catalog:
            raise MediationError("retrieve", "empty_catalog", kind="data")

        snapshot_id = catalog[0].source.snapshot_id
        by_id = {product_id(p): p for p in catalog}

        reference_products = find_reference_products(
            catalog, plan.reference_product_names
        )
        path_hits: list[PathHit] = []
        for rank, ref_prod in enumerate(reference_products, start=1):
            path_hits.append(
                PathHit(
                    path="reference",
                    track_role="reference_lookup",
                    product_id=product_id(ref_prod),
                    rank=rank,
                    detail=f"name={ref_prod.name}",
                )
            )

        if plan.mediation_strategy == "clarify_only" or not plan.tracks:
            return RetrievalOutcome(
                skipped=True,
                skip_reason=plan.strategy_reason or plan.mediation_strategy,
                top_k=top_k,
                snapshot_id=snapshot_id,
                catalog_size=len(catalog),
                path_hits=tuple(path_hits),
                hard_filter_excluded_ids=(),
                candidates=(),
                reference_products=tuple(reference_products),
            )

        eligible: list[CoffeeProduct] = []
        eligible_ids: set[str] = set()
        hard_excluded: list[str] = []
        hard_excluded_set: set[str] = set()

        for prod in catalog:
            pid = product_id(prod)
            ok, _violations = matches_hard_constraints(prod, plan.hard_constraints)
            if ok:
                eligible.append(prod)
                eligible_ids.add(pid)
            else:
                hard_excluded.append(pid)
                hard_excluded_set.add(pid)

        # Batch-embed all non-empty semantic queries in ONE call
        query_indices: list[int] = [
            idx for idx, track in enumerate(plan.tracks) if track.semantic_query.strip()
        ]
        vectors_by_track: dict[int, list[float]] = {}
        if query_indices:
            queries = [plan.tracks[idx].semantic_query for idx in query_indices]
            vectors = self._embedder.embed_queries(queries)
            if len(vectors) != len(queries):
                raise MediationError(
                    "embed",
                    "unexpected_embedding_count",
                    kind="external_dependency",
                )
            for idx, vector in zip(query_indices, vectors, strict=True):
                vectors_by_track[idx] = vector

        semantic_limit = max(top_k * 2, self._per_path_limit)
        per_track_scores: list[dict[str, _TrackCandidateScore]] = []
        filtered_semantic_ids: list[str] = []
        filtered_semantic_seen: set[str] = set()

        for track_idx, track in enumerate(plan.tracks):
            track_scores: dict[str, _TrackCandidateScore] = {}

            def _entry(
                pid: str,
                *,
                scores: dict[str, _TrackCandidateScore] = track_scores,
                role: TrackRole = track.role,
            ) -> _TrackCandidateScore:
                existing = scores.get(pid)
                if existing is None:
                    existing = _TrackCandidateScore(product_id=pid, role=role)
                    scores[pid] = existing
                return existing

            # Path A: Semantic vector search via existing Weaviate BeanRetriever
            if track_idx in vectors_by_track:
                try:
                    beans = self._vector_retriever.search(
                        vectors_by_track[track_idx], limit=semantic_limit
                    )
                except RecommendationError as exc:
                    raise MediationError(
                        f"retrieve_{exc.stage}",
                        exc.reason,
                        kind=exc.kind,
                        status=exc.status,
                    ) from exc

                kept_rank = 0
                for raw_rank, bean in enumerate(beans, start=1):
                    pid = f"{bean.product_no}:{bean.code}"
                    if pid not in by_id:
                        continue
                    path_hits.append(
                        PathHit(
                            path="semantic",
                            track_role=track.role,
                            product_id=pid,
                            rank=raw_rank,
                            distance=bean.distance,
                            detail=f"query={track.semantic_query}",
                        )
                    )
                    if pid not in eligible_ids:
                        if pid not in filtered_semantic_seen:
                            filtered_semantic_seen.add(pid)
                            filtered_semantic_ids.append(pid)
                        continue
                    kept_rank += 1
                    dist_text = (
                        f"{bean.distance:.4f}" if bean.distance is not None else "n/a"
                    )
                    _entry(pid).add_hit(
                        "semantic",
                        kept_rank,
                        note=f"semantic(rank={kept_rank}, dist={dist_text})",
                        distance=bean.distance,
                    )

            # Path B: Structured attribute search on PostgreSQL catalog
            if not track.soft_preferences.is_empty():
                scored_struct: list[tuple[int, str, tuple[str, ...]]] = []
                for prod in eligible:
                    score, matched = score_soft_preferences(
                        prod, track.soft_preferences
                    )
                    if score > 0:
                        scored_struct.append((score, product_id(prod), matched))
                scored_struct.sort(key=lambda item: (-item[0], item[1]))
                for rank, (_score, pid, matched) in enumerate(
                    scored_struct[: self._per_path_limit], start=1
                ):
                    detail = ", ".join(matched)
                    path_hits.append(
                        PathHit(
                            path="structured",
                            track_role=track.role,
                            product_id=pid,
                            rank=rank,
                            detail=detail,
                        )
                    )
                    _entry(pid).add_hit(
                        "structured",
                        rank,
                        note=f"structured(rank={rank}, {detail})",
                    )
            elif not plan.hard_constraints.is_empty():
                # Hard constraints exist without extra soft prefs: include all eligible products
                for rank, prod in enumerate(eligible[: self._per_path_limit], start=1):
                    pid = product_id(prod)
                    detail = "hard_constraints_match"
                    path_hits.append(
                        PathHit(
                            path="structured",
                            track_role=track.role,
                            product_id=pid,
                            rank=rank,
                            detail=detail,
                        )
                    )
                    _entry(pid).add_hit(
                        "structured",
                        rank,
                        note=f"structured(rank={rank}, {detail})",
                    )

            # Path C: Lexical keyword search across metadata + source curation
            if track.lexical_keywords:
                scored_lex: list[tuple[int, str, tuple[str, ...], tuple[str, ...]]] = []
                for prod in eligible:
                    score, matched_kws, matched_fields = match_lexical(
                        prod, track.lexical_keywords
                    )
                    if score > 0:
                        scored_lex.append(
                            (score, product_id(prod), matched_kws, matched_fields)
                        )
                scored_lex.sort(key=lambda item: (-item[0], item[1]))
                for rank, (_score, pid, matched_kws, matched_fields) in enumerate(
                    scored_lex[: self._per_path_limit], start=1
                ):
                    detail = f"kw={','.join(matched_kws)} in {','.join(matched_fields)}"
                    path_hits.append(
                        PathHit(
                            path="lexical",
                            track_role=track.role,
                            product_id=pid,
                            rank=rank,
                            detail=detail,
                        )
                    )
                    _entry(pid).add_hit(
                        "lexical",
                        rank,
                        note=f"lexical(rank={rank}, {detail})",
                    )

            per_track_scores.append(track_scores)

        # Round-robin merge across tracks so multi-track plans keep both constraint and alternative candidates
        ranked_per_track: list[list[_TrackCandidateScore]] = [
            sorted(
                track_map.values(),
                key=lambda item: (-item.score, item.product_id),
            )
            for track_map in per_track_scores
        ]
        selected_entries: list[_TrackCandidateScore] = []
        picked_ids: set[str] = set()
        cursors = [0] * len(ranked_per_track)

        while len(selected_entries) < top_k:
            progressed = False
            for t_idx, ranked_list in enumerate(ranked_per_track):
                while (
                    cursors[t_idx] < len(ranked_list)
                    and ranked_list[cursors[t_idx]].product_id in picked_ids
                ):
                    cursors[t_idx] += 1
                if cursors[t_idx] < len(ranked_list):
                    entry = ranked_list[cursors[t_idx]]
                    cursors[t_idx] += 1
                    picked_ids.add(entry.product_id)
                    selected_entries.append(entry)
                    progressed = True
                    if len(selected_entries) >= top_k:
                        break
            if not progressed:
                break

        candidates: list[RetrievedCandidate] = []
        for rank, entry in enumerate(selected_entries, start=1):
            prod = by_id[entry.product_id]
            rationale = (
                f"track={entry.role}; {'+'.join(entry.notes)}; rrf={entry.score:.4f}"
            )
            candidates.append(
                RetrievedCandidate(
                    rank=rank,
                    product_id=entry.product_id,
                    product=prod,
                    document=documents.build(prod),
                    role=entry.role,
                    matched_paths=tuple(entry.paths),
                    selection_rationale=rationale,
                    semantic_distance=entry.semantic_distance,
                )
            )

        # Report hard-filter exclusions (semantic hits blocked first, or all catalog exclusions if hard constraints active)
        reported_excluded = (
            tuple(filtered_semantic_ids)
            if filtered_semantic_ids
            else tuple(hard_excluded)
        )

        return RetrievalOutcome(
            skipped=False,
            skip_reason=None,
            top_k=top_k,
            snapshot_id=snapshot_id,
            catalog_size=len(catalog),
            path_hits=tuple(path_hits),
            hard_filter_excluded_ids=reported_excluded,
            candidates=tuple(candidates),
            reference_products=tuple(reference_products),
        )
