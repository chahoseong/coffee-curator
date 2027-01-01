"""Collapse hits to products, preserving route, goal and original evidence."""

from dataclasses import asdict, dataclass, replace

from ...catalog.repository import Bean, Catalog, compact
from ...ingestion.documents import build
from ...tracing import Trace
from ..mediation.models import MediationError
from ..mediation.ports import BatchQueryEmbedder
from ..models import RecommendationError
from ..ports import BeanRetriever
from .eligibility import Scope, eligible, violations
from .planning import Query, SearchRequest


@dataclass(frozen=True)
class SearchConfig:
    limit: int = 8
    max_chars: int = 18000
    semantic: bool = True


@dataclass(frozen=True)
class SearchResult:
    scope: Scope
    selected: list[str]
    degraded: bool = False


def direct(q: Query, b: Bean, ref: Bean | None) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    p = b.product
    fields = {
        "name": b.sale_name,
        "roastery": p.roastery.name,
        **b.facts,
        **b.paragraphs,
    }
    for word in q.keywords:
        locations = [key for key, v in fields.items() if compact(word) in compact(v)]
        if locations:
            hits[word] = locations
    for axis in ("acidity", "body", "fermentation"):
        val = getattr(p.sensory, axis, None)
        base = getattr(ref.product.sensory, axis, None) if ref else None
        pref = getattr(q.signals, axis)
        if val and (
            (pref == "low" and val <= 2)
            or (pref == "high" and val >= 4)
            or (
                base
                and (
                    (pref == "lower" and val < base)
                    or (pref == "higher" and val > base)
                )
            )
        ):
            hits[axis] = [axis]
    fields = q.conditions.model_dump(exclude_defaults=True)
    if fields and not violations(b, q.conditions):
        for key in fields:
            hits[key] = [
                "offers" if key in ("grams", "max_price", "per_grams") else key
            ]
    return hits


def semantic_ranks(
    texts: list[str],
    catalog: Catalog,
    scope: Scope,
    embedder: BatchQueryEmbedder,
    vector: BeanRetriever,
    trace: Trace,
) -> list[dict[str, tuple[int, float | None]]]:
    with trace.span("embedding", texts, "embedding", embedder.embedding_model) as data:
        before = getattr(embedder, "call_count", 0)
        try:
            vectors = embedder.embed_queries(texts)
        finally:
            data["calls"] = getattr(embedder, "call_count", before + 1) - before
        if len(vectors) != len(texts):
            raise RecommendationError("embed", "wrong_count")
    ranks = []
    with trace.span(
        "semantic",
        {"distance": "cosine", "index": "Flat", "unit": "product-v1"},
        "retriever",
    ) as data:
        for v in vectors:
            rows = vector.search(v, limit=len(catalog))
            seen = set()
            ranking: dict[str, tuple[int, float | None]] = {}
            for row in rows:
                pid = f"{row.product_no}:{row.code}"
                if (
                    pid not in catalog
                    or pid in seen
                    or row.snapshot_id != catalog[pid].product.source.snapshot_id
                    or row.text != build(catalog[pid].product).text
                ):
                    raise RecommendationError("retrieve", "index_mismatch")
                seen.add(pid)
                if pid in scope.options:
                    ranking[pid] = (len(ranking) + 1, row.distance)
            if len(seen) != len(catalog):
                raise RecommendationError("retrieve", "incomplete_index")
            ranks.append(ranking)
        data.update(rank_distance=ranks, build=getattr(vector, "build_id", None))
    return ranks


def select(
    rankings: list[list[str]], lengths: dict[str, int], config: SearchConfig
) -> list[str]:
    selected = []
    used = 0
    for i in range(max(map(len, rankings), default=0)):
        for ranking in rankings:
            if i >= len(ranking):
                continue
            pid = ranking[i]
            if pid in selected or used + lengths[pid] > config.max_chars:
                continue
            selected.append(pid)
            used += lengths[pid]
            if len(selected) == config.limit:
                return selected
    return selected


def search(
    request: SearchRequest,
    config: SearchConfig,
    catalog: Catalog,
    embedder: BatchQueryEmbedder,
    vector: BeanRetriever,
    trace: Trace,
) -> SearchResult:
    if config.limit < 1:
        raise ValueError("invalid_candidate_limit")
    scope = eligible(request, catalog)
    ids = sorted(scope.options)
    units = {pid: build(catalog[pid].product) for pid in ids}
    lengths = {pid: len(doc.text) for pid, doc in units.items()}
    report = trace.data["search"] = {
        "config": asdict(config),
        "eligible": ids,
        "units": {pid: doc.unit_id for pid, doc in units.items()},
        "excluded": scope.excluded,
        "queries": [q.describe() for q in request.queries],
    }
    if len(ids) <= config.limit and sum(lengths.values()) <= config.max_chars:
        report.update(mode="all" if ids else "none", selected=ids)
        return SearchResult(scope, ids)
    texts = list(
        dict.fromkeys(q.text for q in request.queries if q.text and config.semantic)
    )
    dense = {}
    degraded = False
    if texts:
        try:
            dense = dict(
                zip(
                    texts,
                    semantic_ranks(texts, catalog, scope, embedder, vector, trace),
                    strict=True,
                )
            )
        except (RecommendationError, MediationError) as e:
            report["vector_failure"] = e.reason
            degraded = True
    # A soft price/weight match must be on an option the user can actually get.
    candidates = {pid: replace(catalog[pid], offers=scope.options[pid]) for pid in ids}
    matches = {
        q.claim_id: {
            pid: hit
            for pid in ids
            if (hit := direct(q, candidates[pid], request.reference))
        }
        for q in request.queries
    }
    avoid = [matches[q.claim_id] for q in request.queries if q.source == "avoidance"]
    penalties = {pid: sum(len(group.get(pid, {})) for group in avoid) for pid in ids}
    positive = [
        q
        for kind in ("direct", "hypothesis")
        for q in request.queries
        if q.source == kind
    ]
    orders = []
    for q in positive:
        ranks = dense.get(q.text, {})
        hits = matches[q.claim_id]
        order = sorted(
            (pid for pid in ids if not (q.text and degraded) or pid in hits),
            key=lambda pid: (
                -len(hits.get(pid, {})),
                penalties[pid],
                -sum(
                    any(loc.startswith(("F", "H", "S", "D")) for loc in locations)
                    for locations in hits.get(pid, {}).values()
                ),
                ranks.get(pid, (len(ids) + 1, None))[0],
                min(o.price for o in scope.options[pid]),
                pid,
            ),
        )
        orders.append(order)
    if not positive:
        orders.append(
            sorted(
                ids,
                key=lambda pid: (
                    penalties[pid],
                    min(o.price for o in scope.options[pid]),
                    pid,
                ),
            )
        )
    # Reserve space within the same limits, without changing the rankings.
    required = request.requested_reference_id
    selection_orders = orders
    if required is not None and required in scope.options:
        if lengths[required] > config.max_chars:
            raise RecommendationError(
                "retrieve", "requested_reference_too_large", kind="data"
            )
        selection_orders = [[required], *orders]
    selected = select(selection_orders, lengths, config)
    report.update(
        mode="hybrid" if dense else "direct",
        matches=matches,
        ranking_claims=[q.claim_id for q in positive],
        semantic_claims=[q.claim_id for q in positive if q.text in dense],
        avoidance_claims=[
            q.claim_id for q in request.queries if q.source == "avoidance"
        ],
        avoidance_hits=penalties,
        rankings=orders,
        selected=selected,
    )
    if not selected:
        raise RecommendationError("retrieve", "no_verified_evidence")
    return SearchResult(scope, selected, degraded)
