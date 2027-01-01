"""One loopback server. Only files under frontend/ are public."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..bootstrap import Runtime, runtime
from ..commentary.service import Reading, explain
from ..paths import ROOT
from ..recommendation.result import Result


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(min_length=1, max_length=1600)


class Detail(BaseModel):
    snapshot: str
    recommendation_id: str = Field(pattern="^[a-f0-9]{32}$")


def create_app(
    service: Runtime | None = None, frontend: Path = ROOT / "frontend"
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with nullcontext(service) if service else runtime() as active:
            app.state.service = active
            yield

    app = FastAPI(lifespan=lifespan, title="Coffee Curator")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    lock = Lock()

    def failure(run_id: str, detail: bool = False) -> HTTPException:
        return HTTPException(
            503,
            detail={
                "run_id": run_id,
                "message": "해설을 완성하지 못했어요. 원문을 읽거나 해설을 다시 요청해 주세요."
                if detail
                else "추천을 완료하지 못했어요. 잠시 후 다시 시도해 주세요.",
            },
        )

    @app.post("/api/recommendations")
    def recommend(body: Query, request: Request) -> Result:
        active: Runtime = request.app.state.service
        trace = active.trace()
        try:
            with lock:
                return active.pipeline.recommend(body.query, trace)
        except Exception as exc:
            raise failure(trace.id) from exc

    @app.post("/api/products/{pid}/commentary")
    def commentary(pid: str, body: Detail, request: Request) -> Reading:
        active: Runtime = request.app.state.service
        pipeline = active.pipeline
        bean = pipeline.catalog.get(pid)
        if not bean or not bean.offers or not bean.paragraphs:
            raise HTTPException(404, "상품을 확인할 수 없어요.")
        if body.snapshot != pipeline.snapshot:
            raise HTTPException(409, "상품 정보가 바뀌었어요. 다시 추천받아 주세요.")
        trace = active.trace()
        trace.data["recommendation_id"] = body.recommendation_id
        try:
            with lock:
                return explain(
                    bean, pipeline.knowledge, pipeline.writer, trace, active.readings
                )
        except Exception as exc:
            raise failure(trace.id, True) from exc

    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app
