from dataclasses import dataclass, field

from ..catalog.repository import Catalog
from ..knowledge import KnowledgeRepository
from ..tracing import Trace
from ..understanding.ports import RequestUnderstandingModel
from ..understanding.service import understand_request
from .mediation.ports import BatchQueryEmbedder, MediationChatModel
from .mediation.service import mediate
from .ports import BeanRetriever
from .result import Result
from .search.eligibility import no_match
from .search.planning import plan
from .search.service import SearchConfig, search


@dataclass
class Pipeline:
    catalog: Catalog
    knowledge: KnowledgeRepository
    interpreter: RequestUnderstandingModel
    writer: MediationChatModel
    embedder: BatchQueryEmbedder
    vector: BeanRetriever
    config: SearchConfig = field(default_factory=SearchConfig)

    @property
    def snapshot(self) -> str:
        return next(iter(self.catalog.values())).product.source.snapshot_id

    def recommend(self, query: str, trace: Trace) -> Result:
        if not query.strip() or len(query) > 1600:
            raise ValueError("invalid_query")
        with trace.run(
            "recommend",
            query=query,
            snapshot=self.snapshot,
            knowledge=self.knowledge.content_sha256,
        ):
            result = self._recommend(query.strip(), trace)
            trace.data["result"] = {
                "mode": result.mode,
                "ids": [c.product.id for c in result.cards],
                "summary": result.summary,
            }
            return result

    def _recommend(self, query: str, trace: Trace) -> Result:
        with trace.span(
            "understanding",
            {"query": query, "knowledge_sha256": self.knowledge.content_sha256},
            "generation",
            self.interpreter.model_name,
        ) as record:
            understanding = understand_request(
                query, self.interpreter, self.knowledge, record=record
            )
        with trace.span(
            "planning", {"claims": [c.id for c in understanding.claims]}
        ) as planning:
            request = plan(understanding, self.catalog)
            planning.update(request.describe())
        if request.clarification:
            return Result(
                run_id=trace.id, mode="clarify", summary=request.clarification
            )
        with trace.span("retrieval", request.describe(), "retriever") as record:
            found = search(
                request, self.config, self.catalog, self.embedder, self.vector, trace
            )
            record.update(trace.data.get("search", {}))
        if not found.selected:
            return Result(
                run_id=trace.id,
                mode="none",
                summary=no_match(request, found.scope, self.catalog),
            )
        return mediate(request, found, self.catalog, self.knowledge, self.writer, trace)
